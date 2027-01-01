"""Read the private editor's bounded benchmark journal in real time, with no control channel."""
import argparse
import ctypes
import json
from pathlib import Path
import struct
import time

from tools.benchmarks.camera_pipeline import CHECKPOINT, META, new_model, receive, prime_model
from tools.benchmarks.surround_budget import SEQUENCE, require, sha, timings


class Journal:
    """Single run only. Never wait on a frame in the editor or use a stale result."""
    def __init__(self, folder, timeout=340):
        self.folder = folder
        self.end = time.monotonic() + timeout
        self.stream = None

    def __enter__(self):
        path = self.folder / "packets.bin"
        while not path.exists():
            self.pause()
        self.stream = path.open("rb", buffering=0)
        return self

    def __exit__(self, *args):
        self.stream.close()

    def pause(self):
        if time.monotonic() >= self.end:
            raise TimeoutError("incomplete camera journal")
        time.sleep(.0005)

    def read(self, n, header=False):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.stream.read(n-len(buf))
            if chunk:
                buf.extend(chunk)
            elif (self.folder/"finished.txt").exists():
                # Check again after the close marker to avoid a race with the last write.
                chunk = self.stream.read(n-len(buf))
                if not chunk:
                    if header and not buf:
                        raise EOFError
                    raise ValueError("truncated camera journal")
                buf.extend(chunk)
            else:
                self.pause()
        return bytes(buf)

    def recv_bytes(self):
        length, = struct.unpack("!I", self.read(4, header=True))
        require(META.size < length <= 640*480*4+META.size, "invalid packet")
        return self.read(length)


def report(rows, seconds):
    from tools.benchmarks.camera_pipeline import schedule
    expected = {}
    for i, mode in enumerate(SEQUENCE):
        for tick in range((seconds+1)*60):
            for v, _ in schedule(mode, tick):
                expected[(v, i*(seconds+1)*60+tick)] = i, tick-60
    groups = [[] for _ in SEQUENCE]
    warmup = []
    for row in rows:
        key = row["view"], row["tick"]
        require(key in expected, "duplicate or unexpected observed packet")
        i, tick = expected.pop(key)
        (groups[i] if tick >= 0 else warmup).append(row)
    require(not expected, "missing observed packets")
    metrics = []
    for i, group in enumerate(groups):
        front = [r for r in group if r["view"] == 0]
        stats = {k: timings([r[k] for r in front if k in r])
                 for k in ("handoff_ms", "queue_ms", "encode_ms", "pickup_ms", "pipe_ms",
                           "decode_ms", "mask_ms", "fit_and_checks_ms", "detect_ms", "ready_ms")
                 if any(k in r for r in front)}
        metrics.append(dict(trial=i, mode=SEQUENCE[i], count=len(group),
                            stale=sum(not r["fresh"] for r in group),
                            decoded=sum("decode_ms" in r for r in group),
                            front=len(front), inferred=sum("mask" in r for r in front),
                            both_lines=sum(r.get("lines") == 2 for r in front),
                            masks=sorted({r["mask"] for r in front if "mask" in r}), stats=stats))
    return dict(trials=metrics, warmup_count=len(warmup),
                warmup_stale=sum(not r["fresh"] for r in warmup),
                all_fresh=all(t["stale"] == 0 and t["decoded"] == t["count"]
                              and t["inferred"] == t["front"] for t in metrics))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("library", type=Path)
    benchmark = p.add_mutually_exclusive_group(required=True)
    benchmark.add_argument("--seconds", type=int, choices=range(1, 11))
    benchmark.add_argument("--standalone", action="store_true",
                           help="single layout, audited by the standalone parent after shutdown")
    p.add_argument("--token", required=True)
    args = p.parse_args()
    clock = ctypes.CDLL(str(args.library.resolve()))
    clock.now = clock.camera_now
    clock.now.restype = ctypes.c_int64
    model, options = new_model()
    import bridge.server  # prepare the existing JPEG decoder before reading
    with (args.run/"observer.json").open("x") as f:
        json.dump(dict(command_authority=False, transport="private file", device=str(model.device),
                       model=sha(CHECKPOINT), library=sha(args.library), options=options), f)
    from tools.benchmarks.camera_readiness import publish
    folder = args.run/"render"
    result = prime_model(args.library, model, folder/"front-640.rgba")
    publish(folder, args.token, result)
    rows = receive(clock, Journal(args.run/"render"), model, None)
    with (args.run/"observations.json").open("x") as stream:
        json.dump(rows, stream, allow_nan=False)
    if args.standalone:
        require((folder/"finished.txt").read_text() == "standalone-lab", "unexpected standalone stream")
        return
    result = report(rows, args.seconds)
    (args.run/"observation-summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("All fresh", result["all_fresh"])


if __name__ == "__main__":
    main()
