"""Audit the paired standalone front-only / staggered-camera memory experiment."""
from __future__ import annotations

from bisect import bisect_left
import csv
import json
from statistics import median
import struct

from tools.benchmarks.camera_pipeline import META, MODEL_SHA, schedule, verify_journal
from tools.benchmarks.camera_readiness import AGE_NS, MAX_PROBES, memory_series, valid_calibration
from tools.benchmarks.surround_budget import quantile, require, sha


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open() as stream:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def paired_memory(player, observer, start, end):
    """Use the nearest simultaneous physical footprints. Don't add independent peaks."""
    times = [r["utc_ms"] for r in observer]
    paired = []
    for p in player:
        t = p["utc_ms"]
        if start <= t < end:
            index = bisect_left(times, t)
            nearest = min(observer[max(0, index-1):index+1], key=lambda v: abs(v["utc_ms"]-t))
            require(abs(nearest["utc_ms"]-t) <= 300 and start-300 <= nearest["utc_ms"] < end+300,
                    "unpaired memory sample")
            values = (p["editor_bytes"], nearest["editor_bytes"])
            require(min(values) > 0, "missing process footprint")
            paired.append((t, *values, sum(values)))
    require(len(paired) >= (end-start)/400 and paired[0][0]-start <= 400 and end-paired[-1][0] <= 400
            and all(b[0]-a[0] <= 550 for a, b in zip(paired, paired[1:])), "memory coverage gap")
    result = dict(samples=len(paired))
    for i, name in enumerate(("player", "observer", "combined"), 1):
        values = [p[i] for p in paired]
        result[name+"_peak"] = max(values)
        result[name+"_median"] = median(values)
        result[name+"_p95"] = quantile(values, .95)
        n = max(1, len(values)//5)
        result[name+"_end_minus_start"] = median(values[-n:])-median(values[:n])
    return result


def memory(run, start, end, page_size):
    files = (run/"host.csv", run/"observer-host.csv")
    phases = [memory_series(f) for f in files]
    p, o = phases
    require(0 < page_size and p["start_ms"] <= o["start_ms"] < start and
            min(p["end_ms"], o["end_ms"]) >= end-350 and
            p["first_swap_pages"] <= o["first_swap_pages"], "uncovered run")
    result = paired_memory(*(table(f) for f in files), start, end)
    result.update(phases=phases, pressure_max=max(r["pressure_max"] for r in phases),
                  swap_bytes=(max(r["last_swap_pages"] for r in phases)-p["first_swap_pages"])*page_size)
    return result


def check_schedule(ticks, arm, seconds):
    require(arm in ("front", "staggered") and len(ticks) == seconds*60, "wrong run length or arm")
    expected = {}
    previous = 0
    for i, row in enumerate(ticks):
        wanted = schedule(0 if arm == "front" else 3, i)
        require(row["tick"] == i and row["mask"] == 1 + sum(2 << view for view, _ in wanted)
                and row["origin_ns"] > previous and row["work_ns"] > 0, "incorrect render schedule")
        previous = row["origin_ns"]
        for view, width in wanted:
            expected[(view, i)] = (row["origin_ns"], width)
    return expected


def validate_packets(path, expected, rows):
    verify_journal(path, rows)
    remaining = dict(expected)
    with path.open("rb") as stream:
        for r in rows:
            length, = struct.unpack("!I", stream.read(4))
            payload = stream.read(length)
            v, tick, origin, queued, start, end, width, height, pickup = META.unpack_from(payload)
            require(remaining.pop((v, tick), None) == (origin, width) and height == width*3//4
                    and origin <= queued <= start <= end <= pickup < origin+AGE_NS
                    and payload[META.size:META.size+2] == b"\xff\xd8" and payload[-2:] == b"\xff\xd9",
                    "bad camera packet or time")
            require(r["ready_ms"] >= 0 and r["fresh"] == (r["ready_ms"] < AGE_NS/1e6),
                    "inconsistent age")
    require(not remaining, "missing sensor output")


def audit_arm(run, lab, plan, arm):
    from tools.benchmarks.run_camera_player import APP
    build = read(lab/"build.json")
    folder = run/"render"
    duration = plan["warmup"] + plan["seconds"]
    command = read(run/"invocation.json")
    n = 1 if arm == "front" else 4
    require(read(run/"exit.json") == dict(editor=0, monitor=0, observer=0, observer_monitor=0)
            and (folder/"finished.txt").read_text() == "standalone-lab", "incomplete measurement")
    require(plan["build"] == sha(lab/"build.json") and command[0] == str(lab/APP/build["exe"])
            and command[command.index("-labArm")+1] == arm
            and command[command.index("-labDuration")+1] == str(duration)
            and sha(run/"monitor") == build["monitor"], "different capture")
    rig = (folder/"rig.txt").read_text().splitlines()
    require(len(rig) == 10 and rig[2:5] == ["Metal", "0", build["track"]]
            and 0 < float(rig[5]) < 180 and int(rig[6]) >= 25
            and rig[7:] == [arm, str(n+1), str(duration)], "wrong rig")
    images = sorted(folder.glob("*.rgba"))
    require(len(images) == n and {f.stem for f in images} == set(
            ["front-640", "right-320", "left-320", "rear-320"][:n]), "wrong camera set")
    for f in images:
        w = int(f.stem.split("-")[1])
        require(f.stat().st_size == w*w*3 and len(set(f.read_bytes()[::4])) > 1,
                "incomplete or blank image")
    hashes = {f.name: sha(f) for f in images}
    require(len(set(hashes.values())) == n, "duplicated sensor view")
    observer = read(run/"observer.json")
    prime = read(folder/"prime.json")
    token = command[command.index("-budgetObserver")+1]
    attempts = prime["attempts"]
    require(observer["model"] == MODEL_SHA and observer["command_authority"] is False
            and observer["library"] == build["files"][build["plugin"]]
            and prime["frame"] == hashes["front-640.rgba"] and prime["authority"] is False
            and prime["ready"] is True and token == prime["token"] == (folder/"prime-ready.txt").read_text()
            == (folder/"prime-request.txt").read_text() and 2 <= len(attempts) <= MAX_PROBES
            and all(valid_calibration(r) and r["elapsed_ns"] > 0 for r in attempts)
            and max(r["elapsed_ns"] for r in attempts[-2:]) < AGE_NS
            and attempts[-2]["mask"] == attempts[-1]["mask"], "unverified observer")
    ticks = table(folder/"ticks.csv")
    expected = check_schedule(ticks, arm, duration)
    require(list(map(int, (folder/"worker-counts.csv").read_text().split(","))) ==
            [len(expected), 0, 0, 0, 0, len(expected)], "dropped or invalid submission")
    rows = read(run/"observations.json")
    validate_packets(folder/"packets.bin", expected, rows)
    front = [r for r in rows if r["view"] == 0]
    boundary = plan["warmup"]*60
    start = ticks[boundary]["utc_ms"]
    end = ticks[-1]["utc_ms"]+17
    timed = [r for r in front if r["tick"] >= boundary]
    mask = attempts[-1]["mask"]
    result = memory(run, start, end, plan["page_size"])
    result.update(arm=arm, build=plan["build"], rig=rig[:7], images=hashes, observer=observer,
                  elapsed_ms=end-start, token=token, frames=len(rows), front=len(front),
                  warmup_stale=sum(not r["fresh"] for r in rows if r["tick"] < boundary),
                  stale=sum(not r["fresh"] for r in rows),
                  decoded=sum("decode_ms" in r for r in rows), mask=mask,
                  valid_front=sum("mask" in r and r.get("lines") == 2 and 0 < r.get("confidence", 0) <= 1
                                  for r in front),
                  front_matched=sum(r.get("mask") == mask and r.get("lines") == 2
                                    and r["jpeg"] == prime["jpeg"] for r in front),
                  work_p99_ms=quantile([r["work_ns"]/1e6 for r in ticks[boundary:]], .99),
                  front_p99_ms=quantile([r["ready_ms"] for r in timed], .99),
                  worst_age_ms=max(r["ready_ms"] for r in rows),
                  output_hashes={str(f.relative_to(run)): sha(f) for f in sorted(run.rglob("*"))
                                 if f.is_file() and f.name != "result.json"})
    return result


def reference_differences(out, order):
    """Compare actual RGBA readbacks against the first capture of each view, channel by channel."""
    references = {}
    differences = []
    for i, arm in enumerate(order):
        diff = {}
        for frame in sorted((out/f"{i}-{arm}"/"render").glob("*.rgba")):
            data = frame.read_bytes()
            ref = references.setdefault(frame.name, data)
            require(len(data) == len(ref), "different geometry")
            # Separate channel means so a changed channel cannot hide in the average.
            diff[frame.name] = [sum(abs(a-b) for a, b in zip(data[j::4], ref[j::4]))/(len(data)//4)
                                for j in range(4)]
        differences.append(diff)
    return differences


def summarize(results, plan, differences=None):
    expected = ["front", "staggered"] if plan["smoke"] else ["front", "staggered", "staggered", "front"]
    require([r["arm"] for r in results] == list(plan["order"]) == expected, "incomplete arm order")
    first = results[0]
    require(len({r["token"] for r in results}) == len(results) and all(
            r["build"] == plan["build"] and r["rig"] == first["rig"] and r["observer"] == first["observer"]
            for r in results), "mismatched build, model, or scene")
    exact = all(r["images"]["front-640.rgba"] == first["images"]["front-640.rgba"]
                and r["mask"] == first["mask"] and r["images"] == results[expected.index(r["arm"])]["images"]
                for r in results)
    if not exact:
        # Standalone shaders can vary between exposures. Keep exact parity on hold.
        # A scene change invalidates even the descriptive memory comparison.
        require(differences is not None and len(differences) == len(results)
                and all(set(diff) == set(r["images"]) and
                        all(len(ch) == 4 and all(0 <= v < .25 for v in ch) for ch in diff.values())
                        for r, diff in zip(results, differences)), "different camera input")
    require(all(abs(r["elapsed_ms"]-plan["seconds"]*1000) < 500 for r in results), "unmatched duration")
    quiet = all(r["pressure_max"] == 1 and r["swap_bytes"] == 0 for r in results)
    timely = all(r["stale"] == 0 and r["decoded"] == r["frames"] and r["valid_front"] == r["front"]
                 for r in results)
    complete = exact and timely and all(r["front_matched"] == r["front"] for r in results)
    deltas = {}
    for name in ("player_median", "observer_median", "combined_median", "combined_peak", "combined_p95"):
        changes = [results[i][name]-results[j][name] for i, j in ([(1, 0)] if plan["smoke"] else [(1, 0), (2, 3)])]
        deltas[name] = dict(pairs=changes, mean=sum(changes)/len(changes))
    return dict(memory_clear=quiet and complete and not plan["smoke"], pressure_and_swap_clear=quiet,
                decoded_and_timely=timely, exact_references=exact, channel_mae=differences,
                frame_checks=complete, extra_bytes=deltas, command_authority=False,
                qualification_credit=False, runs=results)
