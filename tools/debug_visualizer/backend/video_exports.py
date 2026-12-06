"""Bounded background MP4 exports for PhilViz; the CLI shares the same renderer."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import shutil
import threading
import uuid

from flask import Blueprint, jsonify, request, send_file
from tools.drive_video import Clip, ExportCancelled, export_video, recording_info, validate_clips


class VideoExports:
    def __init__(self, recordings_dir, exports_dir):
        self.recordings = Path(recordings_dir).resolve()
        self.exports = Path(exports_dir)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drive-video")
        self.jobs = {}
        self.cancel_events = {}
        self.lock = threading.Lock()

    def recording(self, name):
        if not isinstance(name, str) or not name:
            raise ValueError("Choose a recording")
        path = (self.recordings / name).resolve()
        if not path.is_relative_to(self.recordings) or path.suffix.lower() != ".h5":
            raise ValueError("Choose a recording from the recording library")
        if not path.is_file():
            raise ValueError(f"Recording not found: {name}")
        return path

    def _state_path(self, job_id):
        if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("Invalid video export")
        return self.exports / f"{job_id}.job.json"

    def _update(self, job_id, **values):
        with self.lock:
            self.jobs[job_id].update(values)
            state = dict(self.jobs[job_id])
            temp = self._state_path(job_id).with_suffix(".tmp")
            temp.write_text(json.dumps(state))
            temp.replace(self._state_path(job_id))

    def status(self, job_id):
        path = self._state_path(job_id)
        with self.lock:
            if job_id in self.jobs:
                return dict(self.jobs[job_id])
        if not path.exists():
            raise FileNotFoundError("Video export not found")
        state = json.loads(path.read_text())
        if state["status"] in ("queued", "exporting"):
            state.update(status="error", error="The viewer restarted during export. Please export again.")
        return state

    def create(self, body):
        if not isinstance(body, dict) or not isinstance(body.get("clips"), list):
            raise ValueError("Add clips to the video first")
        if not 1 <= len(body["clips"]) <= 30:
            raise ValueError("Add between 1 and 30 clips")
        if not shutil.which("ffmpeg"):
            raise RuntimeError("Install FFmpeg and restart the viewer to export MP4 videos")
        clips = []
        for c in body["clips"]:
            if not isinstance(c, dict):
                raise ValueError("Each clip needs a recording and time range")
            clips.append(Clip(self.recording(c.get("recording")), float(c.get("start", 0)),
                              None if c.get("end") is None else float(c["end"]), str(c.get("label", ""))[:120]))
        view, fps = body.get("view", "front"), body.get("fps", 30)
        rate = float(body.get("playback_rate", 1))
        labels = body.get("labels", True)
        if not isinstance(labels, bool):
            raise ValueError("Labels must be on or off")
        validate_clips(clips, view, fps, rate)
        with self.lock:
            if sum(j["status"] in ("queued", "exporting") for j in self.jobs.values()) >= 4:
                raise ValueError("Four exports are already queued. Wait for one to finish.")
            if len(self.jobs) >= 100:
                # Completed files and job manifests remain downloadable after an app restart.
                for key in [k for k, j in self.jobs.items() if j["status"] not in ("queued", "exporting")][:50]:
                    self.jobs.pop(key); self.cancel_events.pop(key, None)
            self.exports.mkdir(parents=True, exist_ok=True)
            job_id = uuid.uuid4().hex
            self.jobs[job_id] = {"id": job_id, "status": "queued", "progress": 0, "clips": len(clips), "error": None}
            event = self.cancel_events[job_id] = threading.Event()
        self._update(job_id)
        self.pool.submit(self._render, job_id, clips, view, fps, rate, labels, event)
        return self.status(job_id)

    def _render(self, job_id, clips, view, fps, rate, labels, event):
        try:
            if event.is_set():
                raise ExportCancelled()
            self._update(job_id, status="exporting")
            result = export_video(clips, self.exports / f"{job_id}.mp4", view=view, fps=fps, playback_rate=rate,
                                  labels=labels, cancelled=event.is_set,
                                  progress=lambda p: self._update(job_id, progress=round(p, 4)))
            self._update(job_id, status="done", progress=1, duration=result["duration"],
                         download_url=f"/api/video/exports/{job_id}/download")
        except ExportCancelled:
            self._update(job_id, status="cancelled", error=None)
        except Exception as exc:
            self._update(job_id, status="error", error=str(exc))

    def cancel(self, job_id):
        state = self.status(job_id)
        if state["status"] in ("queued", "exporting"):
            self.cancel_events[job_id].set()
        return self.status(job_id)


def create_video_blueprint(recordings_dir, exports_dir):
    blueprint = Blueprint("drive_video_exports", __name__)
    manager = VideoExports(recordings_dir, exports_dir)
    blueprint.manager = manager

    @blueprint.errorhandler(ValueError)
    @blueprint.errorhandler(TypeError)
    def bad_request(exc):
        return jsonify(error=str(exc)), 400

    @blueprint.route("/api/recording/<path:filename>/video-info")
    def info(filename):
        try:
            return jsonify(recording_info(manager.recording(filename)))
        except OSError as exc:
            return jsonify(error=f"Cannot read the recording: {exc}"), 400

    @blueprint.route("/api/video/exports", methods=["POST"])
    def create():
        try:
            return jsonify(manager.create(request.get_json(silent=True))), 202
        except RuntimeError as exc:
            return jsonify(error=str(exc)), 503
        except OSError as exc:
            return jsonify(error=f"Cannot create video export: {exc}"), 400

    @blueprint.route("/api/video/exports/<job_id>", methods=["GET", "DELETE"])
    def status(job_id):
        try:
            return jsonify(manager.cancel(job_id) if request.method == "DELETE" else manager.status(job_id))
        except FileNotFoundError as exc:
            return jsonify(error=str(exc)), 404

    @blueprint.route("/api/video/exports/<job_id>/download")
    def download(job_id):
        try:
            state = manager.status(job_id)
        except FileNotFoundError as exc:
            return jsonify(error=str(exc)), 404
        if state["status"] != "done":
            return jsonify(error="This video is not ready to download"), 409
        path = manager.exports / f"{job_id}.mp4"
        if not path.is_file():
            return jsonify(error="The exported video file is no longer available"), 404
        return send_file(path, mimetype="video/mp4", as_attachment=request.args.get("inline") != "1",
                         download_name=f"drive-montage-{job_id[:8]}.mp4", conditional=True)

    return blueprint
