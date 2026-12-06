#!/usr/bin/env python3
"""Export one drive or a JSON playlist as an MP4 with optional speed/maneuver labels.

  python tools/analyze/export_video.py drive.h5 --start 20 --end 40 --output pass.mp4
  python tools/analyze/export_video.py --playlist clips.json --output montage.mp4

Playlist: {"clips": [{"recording": "drive.h5", "start": 10, "end": 25, "label": "Passing"}]}
Recording paths in a playlist are relative to the playlist file. Labels default on.
"""
import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "tools")]
from tools.drive_video import Clip, export_video  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", nargs="?", type=Path)
    parser.add_argument("--playlist", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float)
    parser.add_argument("--label", default="")
    parser.add_argument("--view", choices=["front", "topdown", "split"], default="front")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed, 0.25 to 4")
    parser.add_argument("--clean", action="store_true", help="Camera footage without labels")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if bool(args.recording) == bool(args.playlist):
        parser.error("Choose one recording or --playlist")
    try:
        if args.playlist:
            data = json.loads(args.playlist.read_text())
            clips = [Clip((args.playlist.parent / c["recording"]).resolve(), float(c.get("start", 0)),
                          None if c.get("end") is None else float(c["end"]), str(c.get("label", ""))) for c in data["clips"]]
        else:
            clips = [Clip(args.recording.resolve(), args.start, args.end, args.label)]
        result = export_video(clips, args.output, view=args.view, labels=not args.clean, fps=args.fps,
                              playback_rate=args.speed, overwrite=args.overwrite)
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"Export failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
