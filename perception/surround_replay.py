"""Replay one exposure stream per line. This module needs only radar packets."""
import argparse
from dataclasses import asdict
import gzip
import json
from pathlib import Path

from perception.surround_radar import Packet
from perception.surround_tracking import Tracker


def encode(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode()


def replay(scans):
    tracker = Tracker()
    for row in scans:
        packet = Packet.parse(row)
        yield tracker.step(packet.receipt_ms, packet)


def run(source, output):
    """Each line starts a new independent clock. No external scene inputs."""
    with gzip.open(source, "rb") as f, output.open("xb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=3) as out:
            for line in f:
                scans = json.loads(line)
                if type(scans) is not list or not scans:
                    raise ValueError("Expected a nonempty exposure sequence")
                out.write(encode([asdict(s) for s in replay(scans)]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurements", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.measurements, args.output)
