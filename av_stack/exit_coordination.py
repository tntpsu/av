"""Non-commanding native observation adapter for model validation."""
from dataclasses import asdict, replace
import math
from pathlib import Path
import pickle
import time

from av_stack.lane_change_reference import LaneChangePath
from av_stack.lane_model import lane_center_offset
from behavior.coordinated_prediction import (
    CommandSample,
    FirstControl,
    MotionInput,
    SpeedOwners,
    rollout,
)
from behavior.lane_change import change_duration_s
from av_stack.prediction_worker import PredictionWorker


def calculate_snapshot(blob):
    """Runs only in the background process on already serialized owners."""
    job = pickle.loads(blob)
    inp, owners, role = job["input"], job["owners"], job["role"]
    started = time.monotonic()
    result = rollout(inp, **owners)
    primary_time = time.monotonic() - started
    result.update(
        state="shadow",
        role=role,
        path=asdict(inp.path),
        source_speed_mps=inp.speed_mps,
        source_station_m=inp.station_m,
        source_unity_frame_count=job["source_unity_frame_count"],
        source_recording_frame=job["source_recording_frame"],
        command_history_basis="previous_sent_commands_on_original_native_body_epochs",
        observation_period_s=job["observation_period_s"],
    )

    def serialize_trace(prediction):
        prediction["trace"] = [
            dict(
                **{k: v for k, v in point.items() if k != "actors"},
                actors=[asdict(a) for a in point["actors"]]
            )
            for point in prediction["trace"]
        ]

    serialize_trace(result)
    keep_time = None
    if role == "counterfactual_commit_now":
        center = lane_center_offset(inp.origin_lane, inp.lane_count, inp.lane_width_m)
        path = replace(inp.path, y0=center, y1=center, to_lane=inp.origin_lane)
        started = time.monotonic()
        keep = rollout(replace(inp, target_lane=inp.origin_lane, path=path), **owners)
        keep_time = time.monotonic() - started
        keep.update(state="shadow", role="executed_keep", path=asdict(path))
        serialize_trace(keep)
        result["continuation_forecast"] = keep
    result["branch_computation_wall_s"] = dict(primary=primary_time, keep=keep_time)
    return result


class ExitCoordinationRuntime:
    def __init__(self, route):
        self.route = route
        self.history = []
        self.last_sample = -math.inf
        self.last_state = None
        self.last = self.unavailable("initial_absence")
        self.worker = None
        self.ready = None
        self.waiting = None
        actors = [a for a in route.track.get("traffic_actors", []) if a.get("enabled", True)]
        if route.track.get("lead_vehicle", {}).get("enabled", False):
            actors.insert(0, route.track["lead_vehicle"])
        self.fixed_desired = tuple(self.fixed_desired_speed(a) for a in actors)

    @staticmethod
    def fixed_desired_speed(actor):
        # Domain identification only. Forecasts receive current native desired
        # speed, never the future values/timing of an actor's scenario script.
        profile = actor.get("speed_profile", {})
        kind = profile.get("type", "constant")
        if kind in ("constant", "slower"):
            return float(profile.get("speed_mps", 20.0))
        if kind == "accel_at_time" and profile.get("accel_at_time_s", 0.0) == 0.0:
            return float(profile.get("accel_to_speed_mps", 25.0))
        return None

    @staticmethod
    def unavailable(reason, time_s=None, state="unavailable"):
        return dict(
            schema_version="coupled_motion_prediction_v1",
            source_time_s=time_s,
            state=state,
            reason=reason,
            command_authority=False,
            qualified_for_admission=False,
        )

    def note_command(self, time_s, command):
        if time_s is None:
            return
        sample = CommandSample(float(time_s), float(command["throttle"]), float(command["brake"]))
        if self.history and time_s < self.history[-1].time_s:
            self.close()
            self.history.clear()
            self.last_sample = -math.inf
            self.last_state = None
        if self.history and time_s == self.history[-1].time_s:
            self.history[-1] = sample
        else:
            self.history.append(sample)
        self.history = [
            c for c in self.history if time_s - c.time_s <= self.route.lane_cfg.confirm_s
        ]

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None
        self.ready = self.waiting = None

    def poll(self):
        if self.worker is None:
            return
        if self.ready is None:
            result = self.worker.poll()
            if result is not None:
                self.ready = self.last = result
        if not self.worker.busy and self.waiting is not None:
            blob, info, _ = self.waiting
            self.waiting = None
            self.worker.submit(blob, info)

    def recording_result(self, now):
        if now is None:
            return self.unavailable("current_recording_epoch_required")
        self.poll()
        if now is not None and self.ready is not None and self.ready["source_time_s"] <= now:
            result = dict(self.ready, recorded_time_s=now)
            self.ready = None
            return result
        if (
            now is not None
            and self.last.get("source_time_s") == now
            and self.last["state"] != "shadow"
        ):
            return self.last
        return self.unavailable("no_completed_snapshot_at_this_recording_epoch", now, "not_sampled")

    @staticmethod
    def freeze_snapshot(job):
        return pickle.dumps(job, protocol=5)

    def note(self, owner, obs, decision, gov, raw, first):
        r = self.route
        now = obs.t
        self.poll()
        self.last = self.unavailable("not_selected_for_model_observation", now, "not_sampled")
        y = r.yield_runtime
        current = y.current_observation if y is not None else None
        row = r.last_intent
        if (
            current is None
            or current.time_s != now
            or not current.supported
            or current.finished
            or not row.get("source_available")
            or not row.get("requested")
        ):
            self.last = self.unavailable("current_supported_yield_observation_required", now)
            return
        if y.unsupported_model_lanes:
            self.last = self.unavailable("complete_modeled_actor_dynamics_required", now)
            return
        if len(current.actors) != len(self.fixed_desired) or any(
            desired is None or not math.isclose(actor.desired_speed_mps, desired, abs_tol=1e-4)
            for actor, desired in zip(current.actors, self.fixed_desired)
        ):
            self.last = self.unavailable("fixed_current_desired_speed_domain_required", now)
            return
        state = (row["state"], decision.state, decision.reason == "committed")
        changed = state != self.last_state
        # Sampling is telemetry cadence only; this mode never authorizes a
        # maneuver or delays/advances an existing planner timer.
        if now - self.last_sample < r.lane_cfg.confirm_s and state == self.last_state:
            return
        if self.worker is not None and self.worker.busy and not changed:
            self.last = self.unavailable("background_snapshot_in_progress", now, "not_sampled")
            return
        self.last_sample = now
        self.last_state = state
        if decision.state == "abort" or r.committed or r.missed or r.aborted:
            self.last = self.unavailable("outside_supported_prediction_execution", now)
            return
        lane = obs.physical_lane
        goal = r.required_lane
        if decision.state == "changing":
            path = decision.path
            if not isinstance(path, LaneChangePath) or path.finished(obs.station_m):
                self.last = self.unavailable("remaining_production_path_required", now)
                return
            role = "executed_commit" if decision.reason == "committed" else "executed_continuation"
            lane, goal = path.from_lane, path.to_lane
        else:
            if abs(goal - lane) != 1 or obs.current_target != lane:
                self.last = self.unavailable("adjacent_from_rest_candidate_required", now)
                return
            design = max(obs.speed_mps, obs.free_flow_speed_mps, 0.5)
            duration, _ = change_duration_s(r.lane_cfg, obs.lane_width_m, design, obs.kappa_horizon)
            if not math.isfinite(duration) or duration > r.lane_cfg.max_duration_s:
                self.last = self.unavailable("production_path_budget_unavailable", now)
                return
            path = LaneChangePath.minimum_jerk(
                obs.station_m,
                lane_center_offset(lane, obs.lane_count, obs.lane_width_m),
                lane_center_offset(goal, obs.lane_count, obs.lane_width_m),
                duration * design,
                lane,
                goal,
                design_speed_mps=design,
                t0=now,
            )
            role = "counterfactual_commit_now"
        curve = r.network.curves[r.topology.root_road_id]
        if r.estimator.road_id != r.topology.root_road_id or any(
            s.curvature_right_per_m != 0
            for s in curve.segments
            if s.start_m <= path.u0 + path.length_m and s.end_m >= obs.station_m
        ):
            self.last = self.unavailable("straight_root_prediction_domain_required", now)
            return
        if not isinstance(first, FirstControl):
            raise ValueError("Exact pre-control snapshot required")
        # The source-bound base road profile is independent of temporary
        # following/yield constraints. ACC is recomputed on the private copy.
        profile = getattr(owner, "_velocity_profile_base", None)
        if profile is None or profile.is_loop:
            self.last = self.unavailable("source_bound_base_speed_profile_required", now)
            return
        ceiling = tuple(
            (float(s), float(v)) for s, v in zip(profile.stations_m, profile.speeds_mps)
        )
        # Keep the actual private policy state even when stronger ACC clips
        # its public proposal. The first epoch already has the resolved owner.
        cap = y.planner.cap
        pair = y.planner.pair
        inp = MotionInput(
            now,
            obs.station_m,
            obs.speed_mps,
            obs.free_flow_speed_mps,
            obs.lane_count,
            obs.lane_width_m,
            lane,
            goal,
            current.actors,
            path,
            tuple(self.history),
            ceiling,
            cap,
            float(y.planner.cap_accel),
            pair[0] if cap is not None and pair else None,
            first,
        )
        owners = dict(
            longitudinal=owner.controller.longitudinal_controller,
            acc=owner.acc_controller,
            sensor=owner.acc_sensor,
            lane_cfg=r.lane_cfg,
            config=r.config,
            speed_owners=SpeedOwners(
                owner.speed_governor,
                owner._velocity_profiler,
                profile,
                owner._velocity_profile,
                owner.original_target_speed,
                owner._velocity_profiler_shadow_mode,
            ),
            yield_policy=y.planner,
            yield_observation=current,
        )
        recorder = getattr(owner, "recorder", None)
        output = getattr(recorder, "output_file", None)
        if not isinstance(output, (str, Path)):
            self.last = self.unavailable("recording_required_for_shadow_model", now)
            return
        frame = getattr(recorder, "frame_count", None)
        if type(frame) is not int or frame < 0:
            self.last = self.unavailable("recording_frame_identity_required", now)
            return
        job = dict(
            input=inp,
            owners=owners,
            role=role,
            source_unity_frame_count=raw.get("unityFrameCount"),
            source_recording_frame=frame,
            observation_period_s=r.lane_cfg.confirm_s,
        )
        # Pickling on this thread freezes the epoch before live owners step.
        # The worker never reads an owner, current HDF row or future schedule.
        blob = self.freeze_snapshot(job)
        info = dict(
            source_time_s=now,
            role=role,
            source_recording_frame=frame,
            source_unity_frame_count=raw.get("unityFrameCount"),
        )
        if self.worker is None:
            self.worker = PredictionWorker(
                Path(output).with_suffix(".coordination"), calculate_snapshot
            )
        priority = 2 if role == "executed_commit" else 1 if changed else 0
        if not self.worker.submit(blob, info):
            if self.waiting is None or priority >= self.waiting[2]:
                self.waiting = (blob, info, priority)
        self.last = self.unavailable("background_snapshot_pending", now, "not_sampled")
