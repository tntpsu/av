"""Audit complete, paired static Unity camera trials. No player or driving inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import struct
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[1] / "tracks/exits/o4_heavy_exit.yml"
SEQUENCE = (0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0)
NAMES = ("baseline", "right", "flanks", "staggered", "together", "large")
# Auxiliary bits per six ticks. Check the scheduler independently of the Unity loop.
PHASES = ((0, 0, 0, 0, 0, 0), (4, 0, 0, 0, 0, 0), (4, 0, 0, 8, 0, 0),
          (4, 0, 8, 0, 16, 0), (28, 0, 0, 0, 0, 0), (4, 0, 8, 0, 16, 0))
FRAME = 1000 / 60
SOURCES = ("SurroundBudgetCLI.cs", "surround_host.c", "CameraWorker.cs")
# Exact pre-worker acquisition source, retained to replay its static reference images.
LEGACY_PROBE = "2d9760d7dd7ab17f4b92dba54e9235644dcc9e9e207d3fb11ddc0426f0792c9a"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    # Avoid retaining an entire packet journal alongside both live processes.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(256 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantile(values, fraction):
    """Nearest rank. Small samples retain observed spikes."""
    return sorted(values)[math.ceil(len(values) * fraction) - 1]


def timings(values):
    return dict(mean=fmean(values), p95=quantile(values, .95), p99=quantile(values, .99),
                maximum=max(values), over_half=sum(v > FRAME / 2 for v in values),
                over_frame=sum(v > FRAME for v in values))


def check_ticks(rows, seconds, jpeg, native=False):
    require(1 <= seconds <= 10 and len(rows) == 60 * seconds * len(SEQUENCE),
            "incomplete or extra ticks")
    prev = None
    trials = [[] for _ in SEQUENCE]
    for i, row in enumerate(rows):
        block, tick = divmod(i, 60)
        trial, second = divmod(block, seconds)
        mode = SEQUENCE[trial]
        mask = (3 if tick % 5 in (0, 2) else 1) | PHASES[mode][tick % 6]
        keys = ("trial", "mode", "second", "tick", "mask")
        require(tuple(int(row[k]) for k in keys) == (trial, mode, second, tick, mask),
                f"wrong trial, tick or view at {i}")
        utc = int(row["utc_ms"])
        if tick == 0:
            require(utc > 0 and (prev is None or utc - prev >= 980), "invalid block clock")
            prev = utc
        require(utc == prev, "inconsistent block clock")
        late, submit, wait, work, codec = (
            float(row[k]) for k in ("start_late_ms", "submit_ms", "wait_ms", "work_ms", "encode_ms"))
        require(all(math.isfinite(v) and v >= 0 for v in (late, submit, wait, work, codec))
                and work > 0 and abs(submit + wait - work) <= 2e-6, f"invalid duration at {i}")
        size = int(row["jpeg_bytes"])
        if native and mask != 1:
            require(size == 0 and codec > 0, "missing native handoff")
        elif jpeg and mask != 1:
            require(size > 0 and codec > 0, "missing JPEG work")
        else:
            require(size == 0 and codec == 0, "unexpected JPEG work")
        trials[trial].append(dict(utc=utc, mask=mask, submit=submit, wait=wait, work=work,
                                  codec=codec, total=work+codec, due=late+work+codec, size=size))
    return trials


def host_samples(rows, ticks, ns_per_tick):
    # Match samples inside timed windows, excluding editor launch and warmup.
    intervals = sorted({t["utc"] for t in ticks})
    active = [r for r in rows if any(t <= r["utc_ms"] < t + 1000 for t in intervals)]
    require(all(sum(t <= r["utc_ms"] < t + 1000 for r in active) >= 2 for t in intervals),
            "missing host samples")
    busy = total = cpu_ticks = wall_ms = 0
    for a, b in zip(active, active[1:]):
        if b["utc_ms"] - a["utc_ms"] > 500:
            continue  # exclude gaps between repetitions
        diff = b["editor_cpu_ticks"] - a["editor_cpu_ticks"]
        require(diff >= 0, "invalid editor CPU counter")
        cpu_ticks += diff
        wall_ms += b["utc_ms"] - a["utc_ms"]
        delta = [b[k] - a[k] for k in ("user", "system", "nice", "idle")]
        require(min(delta) >= 0, "invalid CPU counter")
        busy += sum(delta[:3])
        total += sum(delta)
    require(total > 0 and wall_ms > 0, "no CPU interval")
    return dict(samples=len(active), host_busy_pct=100 * busy / total,
                editor_core_equivalents=cpu_ticks * ns_per_tick / (1e6 * wall_ms),
                gpu_peak_pct=max(r["gpu_pct"] for r in active),
                gpu_zero_samples=sum(r["gpu_pct"] == 0 for r in active),
                pressure_max=max(r["pressure"] for r in active),
                peak_editor_mib=max(r["editor_bytes"] for r in active) / 2**20)


def summarize(ticks, host, ns_per_tick):
    summary = {key: timings([t[key] for t in ticks])
               for key in ("submit", "wait", "work", "codec", "total", "due")}
    summary["views"] = [sum(bool(t["mask"] & (1 << bit)) for t in ticks) for bit in range(5)]
    summary["jpeg_bytes_per_s"] = sum(t["size"] for t in ticks) * 60 / len(ticks)
    summary["host"] = host_samples(host, ticks, ns_per_tick)
    summary["codec_ms_by_mask"] = {
        str(mask): fmean(t["codec"] for t in ticks if t["mask"] == mask)
        for mask in sorted({t["mask"] for t in ticks})}
    summary["within_screen"] = (summary["total"]["p99"] <= FRAME / 2
                                 and summary["total"]["maximum"] <= FRAME)
    return summary

def verify_native(render, trials, seconds):
    """Cross-check every delivery including warmup. Only timed rows enter costs."""
    expected = {}
    for i, mode in enumerate(SEQUENCE):
        for tick in range((seconds+1)*60):
            bits = PHASES[mode][tick % 6] | (2 if tick % 5 in (0, 2) else 0)
            for v in range(4):
                if bits & (2 << v):
                    expected[(v, i*(seconds+1)*60+tick)] = (i, tick-60)
    counts = list(map(int, (render/"worker-counts.csv").read_text().split(",")))
    require(counts == [len(expected), 0, 0, 0, 0, len(expected)], "lost native work")
    ages = []
    with (render/"packets.bin").open("rb") as f:
        while header := f.read(4):
            length, = struct.unpack("!I", header)
            require(76 <= length <= 640*480*4+72, "bad packet size")
            frame = f.read(length)
            require(len(frame) == length and frame[72:74] == b"\xff\xd8" and frame[-2:] == b"\xff\xd9",
                    "invalid JPEG")
            v, seq, origin, queued, start, end, w, h, taken = struct.unpack_from("<9q", frame)
            require((v, seq) in expected, "unexpected or duplicated delivery")
            trial, tick = expected.pop((v, seq))
            width = 640 if v == 0 or SEQUENCE[trial] == 5 else 320
            require((w, h) == (width, width*3//4) and
                    0 < origin <= queued <= start <= end <= taken < origin + 100_000_000,
                    "invalid native packet clock or shape")
            if tick >= 0:
                trials[trial][tick]["size"] += length - 72
                ages.append((taken-origin)/1e6)
    require(not expected, "missing native packets")
    return dict(counts=counts, through_pickup_ms=timings(ages))


def audit(run: Path, seconds: int):
    render = run / "render"
    command = json.loads((run / "invocation.json").read_text())
    observed = "-budgetObserver" in command
    codes = {"editor": 0, "monitor": 0}
    if observed:
        require(json.loads((run/"import-exit.json").read_text()) == codes, "failed project import")
        codes.update(observer=0, observer_monitor=0)
    require(json.loads((run / "exit.json").read_text()) == codes, "failed editor or monitor")
    probe = sha(run / SOURCES[0])
    previous = probe == "0dd748c1e49d60ce30bf0b05a5b4ff6759e2e7313a1adfb24eaafed9fbd98ef5"
    # First gated run, before the pooled readback comparison.
    initial_gate = probe == "90e9ee50f511745ce241c402f9cb5e676f0d5a4c41be2c2a440921c4697a0f73"
    legacy = probe == LEGACY_PROBE
    sources = SOURCES[:2] if legacy else SOURCES
    for name in sources:
        if name == SOURCES[0] and (previous or legacy or initial_gate):
            continue  # Exact historical source, matched above.
        expected = sha(HERE / name)
        require(sha(run / name) == expected, f"changed source {name}")
    label = (render / "finished.txt").read_text().strip()
    native = label in ("native-sync", "native-worker")
    require(label in ("render-only", "jpeg-85") or (native and not legacy), "invalid receipt")
    require(not observed or (native and not legacy and not previous),
            "observer requested without a readiness barrier")
    require("SurroundBudgetCLI.Measure" in command and "-batchmode" in command
            and ("-budgetNative" in command) == native
            and (not native or command[command.index("-budgetNative")+1] == label)
            and ("-budgetEncode" in command) == (label == "jpeg-85")
            and command[command.index("-budgetSeconds") + 1] == str(seconds),
            "inconsistent capture settings")
    rig = (render / "rig.txt").read_text().splitlines()
    require(len(rig) == 6 and rig[2] == "Metal" and rig[4] == sha(TRACK)
            and 0 < float(rig[5]) < 180, "invalid rig or track")
    clock = json.loads((run / "timebase.json").read_text())
    require(all(type(clock[k]) is int and clock[k] > 0 for k in ("numer", "denom")),
            "invalid host timebase")
    scale = clock["numer"] / clock["denom"]
    inputs = [run / n for n in (*sources, "exit.json", "host.csv", "timebase.json", "invocation.json")]
    inputs += [render / n for n in ("ticks.csv", "finished.txt", "rig.txt")]
    if observed:
        inputs += [run / n for n in ("import-exit.json", "import-invocation.json", "import-host.csv",
                                     "observer-host.csv", "observer.json", "observations.json",
                                     "observation-summary.json")]
        inputs += [render / n for n in ("prime-request.txt", "prime-ready.txt", "prime.json")]
    frames = set()
    for width, height in ((320, 240), (640, 480)):
        for name in ("front", "left", "right", "rear"):
            if name == "front" and width == 320:
                continue
            image = render / f"{name}-{width}.rgba"
            data = image.read_bytes()
            require(len(data) == width * height * 4 and len(set(data[::4])) > 1,
                    f"empty or incomplete {image.name}")
            frames.add(sha(image))
            inputs.append(image)
    require(len(frames) == 7, "duplicated view")
    with (render / "ticks.csv").open() as f:
        trials = check_ticks(list(csv.DictReader(f)), seconds, label == "jpeg-85", native)
    native_timing = None
    if native:
        require(sha(run/"camera_worker.cpp") == sha(HERE/"camera_worker.cpp"), "changed native source")
        inputs += [run/"camera_worker.cpp", run/"project/Assets/Plugins/libCameraWorker.dylib",
                   render/"packets.bin", render/"worker-counts.csv"]
        native_timing = verify_native(render, trials, seconds)
    with (run / "host.csv").open() as f:
        host = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    require(all(-1 <= r["gpu_pct"] <= 100 and r["pressure"] > 0 and r["editor_bytes"] >= 0
                for r in host), "invalid host counters")
    require(len(host) > 1 and all(a["utc_ms"] < b["utc_ms"] and
                                  a["swapout_pages"] <= b["swapout_pages"]
                                  for a, b in zip(host, host[1:])), "invalid host timeline")
    arms = {}
    for mode, name in enumerate(NAMES):
        groups = [trial for i, trial in enumerate(trials) if SEQUENCE[i] == mode]
        repeats = [summarize(group, host, scale) for group in groups]
        pooled = summarize(groups[0] + groups[1], host, scale)
        pooled.pop("within_screen")  # never select on the pooled distribution
        arms[name] = dict(pooled=pooled, repeats=repeats,
                          worst_p99=max(r["total"]["p99"] for r in repeats),
                          both_pass=all(r["within_screen"] for r in repeats))
    eligible = [name for name in NAMES[3:] if arms["baseline"]["both_pass"]
                and arms[name]["both_pass"]]
    return dict(kind=label, rig=rig, seconds=seconds, arms=arms, native=native_timing,
                static_candidates=eligible, swapout_pages=host[-1]["swapout_pages"]-host[0]["swapout_pages"],
                sha256={str(p.relative_to(run)): sha(p) for p in inputs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seconds", required=True, type=int)
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.seconds), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
