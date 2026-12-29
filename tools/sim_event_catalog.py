"""Index source-bound observations and replay them from immutable development drives."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from driver_response_contract import parse_observation
from physics_clock_contract import parse_physics_clock
from tools.drive_video import Clip, export_video, _clock
from tools.sim_event_sources import load_registry, open_episode


VERSION = "recorded_traffic_events_v1"
CONTEXT_S = 20.0
CONTROL_S = 8.0
MAX_GAP_S = 0.25
MAX_WINDOW_S = 60.0
BATCH = 128


@dataclass(frozen=True)
class Actor:
    actor_id: int
    phase: int
    role: int
    station_m: float
    speed_mps: float


@dataclass(frozen=True)
class Sample:
    row: int
    playback_s: float
    vehicle_frame: int
    physics_s: float
    camera_frame: int
    camera_physics_s: float
    camera_saved: bool
    speed_mps: float
    maneuver: str
    throttle: float
    brake: float
    steering: float
    signal_target_lane: int
    decision: dict
    actor_count: int
    actors: tuple[Actor, ...]


FIELDS = {
    "vehicle_clock": "vehicle/physics_clock_json", "frame": "vehicle/unity_frame_count",
    "camera_clock": "camera/physics_clock_json", "image_id": "camera/capture_source_frame_id",
    "camera_unity_frame": "camera/capture_unity_frame_count", "placeholder": "camera/image_is_placeholder",
    "actors": "vehicle/traffic_driver_response_observation_json", "count": "vehicle/traffic_actor_count",
    "station": "vehicle/traffic_actor_station_m", "actor_v": "vehicle/traffic_actor_speed_mps",
    "speed": "vehicle/speed", "state": "control/lane_change_state",
    "throttle": "control/throttle", "brake": "control/brake",
    "steering": "control/steering", "decision": "control/route_intent_json",
}


def decision_at_epoch(raw, physics_s):
    """Diagnostic reasons belong to the emitting decision epoch."""
    try:
        decision = json.loads(raw)
    except (TypeError, ValueError):
        return {"available": False}
    if not isinstance(decision, dict):
        return {"available": False}
    epoch = decision.get("time_s")
    if type(epoch) not in (int, float) or not math.isclose(epoch, physics_s, rel_tol=0, abs_tol=1e-6):
        return {"available": False}
    withdrawal = decision.get("return_experiment") or {}
    return {"available": True, "physics_s": epoch, "route_reason": decision.get("reason"),
            "maneuver_reason": decision.get("lane_change_reason"),
            "return_reason": withdrawal.get("reason") if isinstance(withdrawal, dict) else None,
            "assistance": decision.get("assistance")}


def read_sample(values, i, row, t):
    def clock(field, kind, frame, **kwargs):
        result = parse_physics_clock(values[field][i].decode(), expected_kind=kind,
                                     expected_unity_frame_count=int(values[frame][i]), **kwargs)
        if not result.clock or not result.clock.pose_clock_supported:
            raise ValueError(f"{kind}_clock")
        return result.clock

    vehicle = clock("vehicle_clock", "vehicle", "frame")
    camera = clock("camera_clock", "camera", "camera_unity_frame",
                   expected_frame_id=int(values["image_id"][i]))
    if abs(vehicle.physics_time_s - camera.physics_time_s) > MAX_GAP_S:
        raise ValueError("camera_vehicle_epoch_gap")
    count = int(values["count"][i])
    observation = parse_observation(values["actors"][i], expected_frame=vehicle.unity_frame_count,
                                    actor_count=count)
    v, s = values["actor_v"][i], values["station"][i]
    if count > min(len(v), len(s)) or not np.isfinite(v[:count]).all() or not np.isfinite(s[:count]).all():
        raise ValueError("invalid_actor_trace")
    actors = tuple(Actor(a["actorId"], a["phase"], a["role"], float(s[a["actorId"]]),
                         float(v[a["actorId"]])) for a in observation["actors"] if a["capable"])
    speed, throttle, brake, steering = (float(values[key][i]) for key in ("speed", "throttle", "brake", "steering"))
    if not all(math.isfinite(x) for x in (speed, throttle, brake, steering)):
        raise ValueError("invalid_ego_trace")
    return Sample(row, float(t), vehicle.unity_frame_count, vehicle.physics_time_s,
                  camera.source_frame_id, camera.physics_time_s, not bool(values["placeholder"][i]),
                  speed, values["state"][i].decode(), throttle, brake, steering, observation["targetLane"],
                  decision_at_epoch(values["decision"][i], vehicle.physics_time_s), count, actors)


def continuous(a, b):
    dt = b.physics_s - a.physics_s
    if not (b.row == a.row + 1 and 0 < b.playback_s - a.playback_s <= MAX_GAP_S
            and 0 <= dt <= MAX_GAP_S and a.vehicle_frame <= b.vehicle_frame
            and 0 <= b.camera_physics_s - a.camera_physics_s <= MAX_GAP_S
            and a.camera_frame <= b.camera_frame and a.actor_count == b.actor_count
            and len(a.actors) == len(b.actors)):
        return False
    for old, new in zip(a.actors, b.actors):
        if old.actor_id != new.actor_id or (dt == 0 and old != new):
            return False
        # Conservative review boundary for respawns, station wrap or large discontinuities.
        if abs(new.station_m - old.station_m) > 2 + dt * max(abs(old.speed_mps), abs(new.speed_mps)):
            return False
    return True


def read_segments(h):
    raw, t, basis = _clock(h)
    if len(raw) != len(h["vehicle/timestamps"]) or len(h["camera/images"]) != len(t):
        raise ValueError("Front recording and playback rows must align")
    if any(len(h[path]) != len(t) for path in FIELDS.values()):
        raise ValueError("Trace columns differ in length")
    segments, segment, rejected = [], [], Counter()
    for first in range(0, len(t), BATCH):
        data = {key: h[path][first:first + BATCH] for key, path in FIELDS.items()}
        for i in range(len(data["frame"])):
            row = first + i
            try:
                sample = read_sample(data, i, row, t[row] - t[0])
            except (ValueError, TypeError, KeyError) as exc:
                rejected[str(exc)] += 1
                if segment:
                    segments.append(segment)
                    segment = []
                continue
            if segment and not continuous(segment[-1], sample):
                segments.append(segment)
                segment = []
            segment.append(sample)
    if segment:
        segments.append(segment)
    return segments, {"playback_clock": basis, "source_rows": len(t),
                      "segments": len(segments), "rejected_rows": dict(rejected)}


def triggers(previous, current):
    found = []
    kind = {"changing": "lane_change_started", "abort": "lane_change_abort"}.get(current.maneuver)
    if kind and previous.maneuver and current.maneuver != previous.maneuver:
        found.append({"kind": kind, "row": current.row,
                      "from": previous.maneuver, "to": current.maneuver})
    for old, new in zip(previous.actors, current.actors):
        if old.phase == 0 and new.phase > 0:
            found.append({"kind": "actor_response_started", "row": current.row,
                          "actor_id": new.actor_id, "from": old.phase, "to": new.phase})
    return found


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def event(source, samples, reasons, probability):
    trace = [asdict(s) for s in samples]
    start, end = samples[0], samples[-1]
    for reason in reasons:
        sample = samples[reason["row"] - start.row]
        reason.update(physics_s=sample.physics_s, playback_s=sample.playback_s,
                      vehicle_frame=sample.vehicle_frame, camera_frame=sample.camera_frame)
    return {
        "id": digest([VERSION, source["recording_sha256"], start.row, end.row, reasons]),
        "case_id": source["case_id"], "first_row": start.row, "last_row": end.row,
        "start_s": start.playback_s, "end_s": end.playback_s, "triggers": reasons,
        "actor_ids": [a.actor_id for a in start.actors], "actor_count": start.actor_count,
        "selection_probability": probability, "trace_sha256": digest(trace),
        "review_status": "unreviewed",
    }


def catalog_events(source, segments):
    events, controls = [], []
    for segment in segments:
        times = np.array([s.playback_s for s in segment])
        windows = []
        for i in range(1, len(segment)):
            reasons = triggers(segment[i-1], segment[i])
            if not reasons:
                continue
            left = int(times.searchsorted(times[i] - CONTEXT_S))
            right = int(times.searchsorted(times[i] + CONTEXT_S, side="right")) - 1
            if windows and left <= windows[-1][1] and times[right] - times[windows[-1][0]] <= MAX_WINDOW_S:
                windows[-1][1] = right
                windows[-1][2].extend(reasons)
            else:
                windows.append([left, right, reasons])
        available = np.ones(len(segment), dtype=bool)
        for left, right, reasons in windows:
            available[left:right + 1] = False
            events.append(event(source, segment[left:right + 1], reasons, 1.0))
        # Disjoint comparison windows. Sample one per episode from a declared candidate pool.
        start = None
        for i, s in enumerate(segment):
            if not (available[i] and s.maneuver == "keep" and s.speed_mps >= 1 and
                    s.actor_count > 0 and s.signal_target_lane == -1 and all(a.phase == 0 for a in s.actors)):
                start = None
            elif start is None:
                start = i
            elif times[i] - times[start] >= CONTROL_S:
                controls.append(segment[start:i + 1])
                start = None
    if controls:
        winner = min(controls, key=lambda rows: digest([VERSION, source["recording_sha256"], rows[0].row]))
        events.append(event(source, winner, [{"kind": "lane_keeping_control", "row": winner[0].row}],
                            1.0 / len(controls)))
    return sorted(events, key=lambda e: e["first_row"]), len(controls)


def inspect_episode(h, source):
    segments, quality = read_segments(h)
    events, count = catalog_events(source, segments)
    return {"source": source, "quality": quality, "control_candidates": count, "events": events}, segments


def replay(h, source, saved, event_id):
    current, segments = inspect_episode(h, source)
    if current != saved:
        raise ValueError("Catalog no longer matches the recorded source and detector")
    entry = next(e for e in current["events"] if e["id"] == event_id)
    rows = next(segment for segment in segments
                if segment[0].row <= entry["first_row"] <= entry["last_row"] <= segment[-1].row)
    start = entry["first_row"] - rows[0].row
    trace = [asdict(s) for s in rows[start:start + entry["last_row"] - entry["first_row"] + 1]]
    if digest(trace) != entry["trace_sha256"]:
        raise ValueError("Recorded replay trace differs from event")
    return entry, trace


def publish_json(path, obj):
    data = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    # Exclusive creation also works on the capture SSD's exFAT filesystem.
    with path.open("x") as f:
        try:
            f.write(data)
            f.flush()
        except OSError:
            path.unlink(missing_ok=True)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, default=Path("/Volumes/KINGSTON/AV/captures"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inventory")
    mine = commands.add_parser("mine")
    mine.add_argument("--case", action="append", choices=load_registry()["episodes"])
    mine.add_argument("--output", type=Path, required=True)
    play = commands.add_parser("replay")
    play.add_argument("catalog", type=Path)
    play.add_argument("event_id")
    play.add_argument("--output", required=True, type=Path, help="New directory for this replay")
    play.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "inventory":
        print(json.dumps(load_registry(), indent=2))
        return
    if args.command == "mine":
        cases = args.case or load_registry()["episodes"]
        catalog = {"schema": VERSION, "episodes": {}}
        for case in dict.fromkeys(cases):
            with open_episode(args.captures, case) as (h, _, source):
                catalog["episodes"][case], _ = inspect_episode(h, source)
        publish_json(args.output, catalog)
        return
    catalog = json.loads(args.catalog.read_text())
    if catalog["schema"] != VERSION:
        raise ValueError("Unknown event catalog schema")
    matches = [case for case, ep in catalog["episodes"].items()
               if any(e["id"] == args.event_id for e in ep["events"])]
    if len(matches) != 1:
        raise ValueError("Choose one event ID from this catalog")
    case = matches[0]
    with open_episode(args.captures, case) as (h, path, source):
        entry, trace = replay(h, source, catalog["episodes"][case], args.event_id)
        args.output.mkdir()
        try:
            publish_json(args.output / "trace.json", {"schema": VERSION, "mode": "recorded_playback",
                         "source": source, "event": entry, "samples": trace})
            if args.video:
                observed = [s["playback_s"] for s in trace if s["camera_saved"]]
                if not observed or observed[0] != entry["start_s"] or entry["end_s"] - observed[-1] > MAX_GAP_S or any(
                        b - a > MAX_GAP_S for a, b in zip(observed, observed[1:])):
                    raise ValueError("Insufficient saved camera coverage to render this window")
                title = ", ".join(dict.fromkeys(r["kind"].replace("_", " ") for r in entry["triggers"]))
                if entry["actor_ids"]:
                    title += " | response actor " + ", ".join(map(str, entry["actor_ids"]))
                export_video([Clip(path, entry["start_s"], entry["end_s"], title)],
                             args.output / "review.mp4", labels=True)
            publish_json(args.output / "complete.json", {"event_id": entry["id"], "samples": len(trace),
                         "trace_sha256": entry["trace_sha256"], "video": args.video})
        except Exception:
            print(f"Incomplete replay retained in {args.output}", file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
