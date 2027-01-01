"""Paced observer-only memory control from immutable Unity packets. Never commands a vehicle."""
import argparse
import ctypes
import json
from pathlib import Path
import time

from tools.benchmarks.camera_pipeline import META, MODEL_SHA, new_model, prime_model, receive, verify_journal
from tools.benchmarks.observe_camera import Journal, report
from tools.benchmarks.surround_budget import require, sha


class RecordedPackets(Journal):
    """Keep original spacing, order, JPEG and worker timings. Shift the entire clock once."""

    def __init__(self, folder, now, sleep=time.sleep):
        super().__init__(folder)
        self.now, self.sleep = now, sleep
        self.shift = None

    def recv_bytes(self):
        message = super().recv_bytes()
        fields = list(META.unpack_from(message))
        if self.shift is None:
            self.shift = self.now() - fields[2]
        for i in (2, 3, 4, 5, 8):
            fields[i] += self.shift
        delay = (fields[8] - self.now()) / 1e9
        require(delay < 2, "unexpected gap in source")
        if delay > 0:
            self.sleep(delay)
        return META.pack(*fields) + message[META.size:]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("library", type=Path, help="trusted local codec build matching the source")
    p.add_argument("out", type=Path, help="new JSON file outside the source")
    args = p.parse_args()
    source = args.source.resolve()
    require(not args.out.resolve().is_relative_to(source) and not args.out.exists(), "use a new output")
    folder = source/"render"
    audit = json.loads((source/"audit.json").read_text())
    library = args.library.resolve()
    observer = json.loads((source/"observer.json").read_text())
    require(observer["model"] == MODEL_SHA and observer["library"] == sha(library)
            and observer["command_authority"] is False, "different observer")
    for key in ("render/packets.bin", "render/front-640.rgba", "observations.json", "observer.json"):
        require(sha(source/key) == audit["sha256"][key], "source evidence changed")
    require((folder/"finished.txt").is_file(), "incomplete source")
    clock = ctypes.CDLL(str(library))
    clock.now = clock.camera_now
    clock.now.restype = ctypes.c_int64
    model, options = new_model()
    require(str(model.device) == observer["device"] and json.loads(json.dumps(options)) == observer["options"],
            "different model settings")
    prime = prime_model(library, model, folder/"front-640.rgba")
    require(prime["ready"], "calibration failed")
    feed = RecordedPackets(folder, clock.now)
    rows = receive(clock, feed, model, None)
    # Verify every original time and payload after undoing the single clock offset.
    for row in rows:
        row["origin"] -= feed.shift
    verify_journal(folder/"packets.bin", rows)
    metrics = report(rows, audit["seconds"])
    matched = all(r.get("mask") == prime["attempts"][-1]["mask"] and r["lines"] == 2
                  for r in rows if r["view"] == 0)
    with args.out.open("x") as f:
        json.dump(dict(command_authority=False, observer_only=True, source=sha(source/"audit.json"),
                       calibration=prime, metrics=metrics, masks_match=matched,
                       count=len(rows), stale=sum(not r["fresh"] for r in rows),
                       clock_shift_ns=feed.shift, observations=rows), f, allow_nan=False)


if __name__ == "__main__":
    main()
