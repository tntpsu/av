"""Export recorded camera footage as a clock-correct MP4 or ordered montage.

The exporter only reads recordings. Strided images are held until the next real
capture; camera frame IDs are Unity counters and are never used as array indices.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Callable

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.drive_summary_core import select_time_base

CAMERAS = {"front": ("camera/images", "camera/image_is_placeholder", "camera/timestamps"),
           "topdown": ("camera/topdown_images", "camera/topdown_image_is_placeholder", "camera/topdown_timestamps")}


class ExportCancelled(Exception):
    pass


@dataclass(frozen=True)
class Clip:
    recording: Path
    start: float = 0.0
    end: float | None = None
    label: str = ""


def _clock(f):
    field = next((k for k in ("vehicle/timestamps", "vehicle_state/timestamp", "control/timestamps") if k in f), None)
    if field is None:
        raise ValueError("Recording has no playback timestamps")
    raw = np.asarray(f[field][:], dtype=float).reshape(-1)
    resolved = select_time_base(f, raw) if field == "vehicle/timestamps" else {"timestamps": raw, "mode": "recorded"}
    t = np.asarray(resolved["timestamps"], dtype=float).reshape(-1)
    n = min(raw.size, t.size)
    raw, t = raw[:n], t[:n]
    if n < 2 or not np.isfinite(t).all() or np.any(np.diff(t) < 0) or t[-1] <= t[0]:
        raise ValueError("Recording needs finite, increasing playback timestamps")
    return raw, t, str(resolved.get("mode", resolved.get("time_base", "recorded")))


def _camera_timeline(f, camera, raw, t):
    image_key, flag_key, stamp_key = CAMERAS[camera]
    if image_key not in f or not len(f[image_key]):
        return np.array([], dtype=int), np.array([], dtype=float)
    n = len(f[image_key])
    if camera == "front" and n == len(t):
        stamps = t.copy()  # recorder contract: front camera row == control row
    elif stamp_key in f and len(f[stamp_key]) >= n:
        camera_raw = np.asarray(f[stamp_key][:n], dtype=float)
        if not np.isfinite(raw).all() or np.any(np.diff(raw) < 0):
            raise ValueError("Cannot align camera timestamps to the playback clock")
        stamps = np.interp(camera_raw, raw, t, left=np.nan, right=np.nan)
    elif n == len(t):
        stamps = t.copy()
    else:
        return np.array([], dtype=int), np.array([], dtype=float)
    kept = np.isfinite(stamps)
    if flag_key in f:
        flags = np.ones(n, dtype=bool)
        m = min(n, len(f[flag_key]))
        flags[:m] = np.asarray(f[flag_key][:m], dtype=bool)
        kept &= ~flags
    indices = np.flatnonzero(kept)
    stamps = stamps[indices] - t[0]
    if stamps.size and np.any(np.diff(stamps) < 0):
        raise ValueError("Camera timestamps go backwards")
    return indices, stamps


def recording_info(recording: Path) -> dict:
    """Small metadata read; no image decode, scoring or model inference."""
    with h5py.File(recording, "r") as f:
        raw, t, basis = _clock(f)
        meta = json.loads(f.attrs.get("metadata", "{}"))
        track = (meta.get("recording_provenance") or {}).get("track_id") or recording.stem
        cameras = {}
        for name in CAMERAS:
            indices, stamps = _camera_timeline(f, name, raw, t)
            if not len(indices):
                continue
            gaps = np.diff(stamps)
            positive = gaps[gaps > 0]
            cameras[name] = {"real_frames": int(len(indices)),
                             "capture_fps": float(1 / np.median(positive)) if positive.size else None}
        maneuvers = []
    if "front" not in cameras and "topdown" not in cameras:
        raise ValueError("This drive has no saved camera images")
    from tools.lane_compliance import compute_lane_compliance
    lc = compute_lane_compliance(recording) or {}
    duration = float(t[-1] - t[0])
    for change in lc.get("lane_changes", []):
        start = float(change.get("t_s", 0))
        completion = change.get("completion_s")
        span = float(completion) if completion is not None and math.isfinite(float(completion)) else 8.0
        outcome = str(change.get("outcome", "lane change"))
        label = ("Aborted lane change" if "abort" in outcome else "Lane change")
        label += f" {change.get('from', '?')} to {change.get('to', '?')}"
        maneuvers.append({"start": max(0.0, start - 3.0), "end": min(duration, start + span + 3.0), "label": label})
    return {"duration": duration, "track": track, "time_base": basis, "cameras": cameras, "maneuvers": maneuvers}


def validate_clips(clips: list[Clip], view="front", fps=30, playback_rate=1.0) -> list[dict]:
    if view not in ("front", "topdown", "split"):
        raise ValueError("Choose front, topdown or split view")
    if isinstance(fps, bool) or not isinstance(fps, int) or not 10 <= fps <= 60:
        raise ValueError("Frame rate must be an integer from 10 to 60")
    if not math.isfinite(playback_rate) or not .25 <= playback_rate <= 4:
        raise ValueError("Playback speed must be between 0.25x and 4x")
    if not 1 <= len(clips) <= 30:
        raise ValueError("Add between 1 and 30 clips")
    infos = []
    total = 0
    required = ("front", "topdown") if view == "split" else (view,)
    for clip in clips:
        if not clip.recording.is_file():
            raise ValueError(f"Recording not found: {clip.recording.name}")
        info = recording_info(clip.recording)
        end = info["duration"] if clip.end is None else clip.end
        if not math.isfinite(clip.start) or not math.isfinite(end) or not 0 <= clip.start < end <= info["duration"] + 1e-6:
            raise ValueError(f"{clip.recording.name}: choose a valid start/end within {info['duration']:.2f} seconds")
        for camera in required:
            if camera not in info["cameras"]:
                raise ValueError(f"{clip.recording.name} has no saved {camera} camera images")
        frames = int(math.ceil((end - clip.start) / playback_rate * fps - 1e-9))
        if frames < 1:
            raise ValueError("Clip is too short")
        total += frames
        infos.append({**info, "start": clip.start, "end": end, "output_frames": frames, "label": str(clip.label)[:120]})
    if total > fps * 1800:
        raise ValueError("A video can be at most 30 minutes; shorten the clips or export separately")
    return infos


def _decode(dataset, index):
    frame = np.asarray(dataset[int(index)])
    if frame.ndim == 1:
        frame = cv2.imdecode(frame.astype(np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if frame is None or frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError(f"Cannot decode camera image at row {index}")
    return np.ascontiguousarray(frame[:, :, :3], dtype=np.uint8)


def _fit(frame, width, height):
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    out = np.zeros((height, width, 3), dtype=np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    out[y:y + nh, x:x + nw] = resized
    return out


def _font(size):
    for path in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _annotate(frame, title, seconds, speed, maneuver, font):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    height = frame.shape[0]
    bar = max(32, round(height * .085))
    draw.rectangle((0, 0, frame.shape[1], bar), fill=(0, 0, 0, 195))
    draw.rectangle((0, height - bar, frame.shape[1], height), fill=(0, 0, 0, 195))
    draw.text((12, 5), str(title)[:90], font=font, fill="white", stroke_width=1, stroke_fill="black")
    speed_text = f"{speed * 2.236936:.0f} mph" if speed is not None and math.isfinite(speed) else "Speed unavailable"
    detail = f"{speed_text}   |   {maneuver}   |   {int(seconds // 60):02d}:{seconds % 60:04.1f}"
    draw.text((12, height - bar + 5), detail, font=font, fill="white", stroke_width=1, stroke_fill="black")
    return np.asarray(image)


def export_video(clips: list[Clip], output: Path, *, view="front", labels=True, fps=30, playback_rate=1.0,
                 progress: Callable[[float], None] | None = None, cancelled: Callable[[], bool] | None = None,
                 overwrite=False) -> dict:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("MP4 export needs FFmpeg. Install ffmpeg and restart the viewer.")
    infos = validate_clips(clips, view, fps, playback_rate)
    output = Path(output)
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output filename must end in .mp4")
    if (output.exists() or output.with_suffix(".json").exists()) and not overwrite:
        raise ValueError("Output already exists; choose another filename or explicitly overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    camera_names = ("front", "topdown") if view == "split" else (view,)
    width, height = (1280, 480) if view == "split" else (640, 480)
    font = _font(19)
    total = sum(i["output_frames"] for i in infos)
    fd, name = tempfile.mkstemp(prefix=".drive-video-", suffix=".mp4", dir=output.parent)
    import os
    os.close(fd)
    temporary = Path(name)
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    done = 0
    proc = None
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for clip, info in zip(clips, infos):
            # The recorder compresses 30 full images per chunk (~27 MB). Keep
            # that chunk cached instead of decompressing it for every frame.
            with h5py.File(clip.recording, "r", rdcc_nbytes=64 * 1024 * 1024) as f:
                raw, t, _ = _clock(f)
                relative = t - t[0]
                timelines = {name: _camera_timeline(f, name, raw, t) for name in camera_names}
                cache = {}
                speeds = np.asarray(f["vehicle/speed"][:], dtype=float) if "vehicle/speed" in f else None
                states = f["control/lane_change_state"][:] if "control/lane_change_state" in f else None
                routes = f['control/route_intent_json'][:] if 'control/route_intent_json' in f else None
                from route_intent_contract import route_label
                for i in range(info["output_frames"]):
                    if cancelled and cancelled():
                        raise ExportCancelled("Export cancelled")
                    seconds = clip.start + i * playback_rate / fps
                    panels = []
                    for camera in camera_names:
                        indices, stamps = timelines[camera]
                        pos = min(len(indices) - 1, int(np.searchsorted(stamps, seconds, side="right") - 1))
                        if pos < 0:
                            # Do not show a future capture before this camera
                            # started recording on its independent clock.
                            panels.append(np.zeros((480, 640, 3), dtype=np.uint8))
                            continue
                        index = int(indices[pos])
                        if camera not in cache or cache[camera][0] != index:
                            cache[camera] = (index, _fit(_decode(f[CAMERAS[camera][0]], index), 640, 480))
                        panels.append(cache[camera][1])
                    frame = np.concatenate(panels, axis=1) if len(panels) == 2 else panels[0]
                    control_row = max(0, min(len(relative) - 1, int(np.searchsorted(relative, seconds, side="right") - 1)))
                    if labels:
                        speed = float(speeds[control_row]) if speeds is not None and control_row < len(speeds) else None
                        state = states[control_row] if states is not None and control_row < len(states) else ""
                        state = state.decode() if isinstance(state, bytes) else str(state)
                        maneuver = {"changing": "Changing lanes", "change": "Changing lanes", "abort": "Aborting lane change"}.get(state, "Lane keeping")
                        if routes is not None and control_row < len(routes):
                            label = route_label(routes[control_row])
                            if label:
                                maneuver += ' | ' + label
                        frame = _annotate(frame, clip.label or info["track"], seconds, speed, maneuver, font)
                    proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                    done += 1
                    if progress and (done % fps == 0 or done == total):
                        progress(done / total)
        proc.stdin.close()
        error = proc.stderr.read().decode("utf-8", "replace")
        rc = proc.wait(timeout=120)
        if rc:
            raise RuntimeError(f"FFmpeg could not encode the video: {error[-1200:]}")
        if output.exists() and not overwrite:
            raise ValueError("Output appeared during export; refusing to overwrite it")
        temporary.replace(output)
        result = {"schema_version": 1, "output": str(output), "fps": fps, "frames": done, "duration": done / fps,
                  "view": view, "labels": labels, "playback_rate": playback_rate, "width": width, "height": height,
                  "clips": [{"recording": str(c.recording), **i} for c, i in zip(clips, infos)]}
        output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    except BrokenPipeError as exc:
        error = proc.stderr.read().decode("utf-8", "replace") if proc else ""
        raise RuntimeError(f"FFmpeg stopped before the export finished: {error[-1200:]}") from exc
    finally:
        if proc:
            if proc.stdin and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait()
            if proc.stderr:
                proc.stderr.close()
        temporary.unlink(missing_ok=True)
