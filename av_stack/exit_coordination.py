"""Non-commanding native observation adapter for model validation."""
from dataclasses import asdict, replace
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import pickle
import time

from av_stack.lane_change_reference import LaneChangePath, TwoPhaseReturnPath
from av_stack.lane_model import lane_center_offset
from behavior.coordinated_prediction import (
    CommandSample,
    FirstControl,
    MotionInput,
    SpeedOwners,
    rollout,
)
from behavior.lane_change import change_duration_s, mobil_terms, CoordinatedTiming
from av_stack.prediction_worker import PredictionWorker


def calculate_snapshot(blob):
    """Runs only in the background process on already serialized owners."""
    job = pickle.loads(blob)
    if job.get('response_seeds') is not None:
        from av_stack.response_prediction import calculate_response_snapshot
        return calculate_response_snapshot(job)
    inp, owners, role = job["input"], job["owners"], job["role"]
    started = time.monotonic()
    result = rollout(inp, **owners)
    primary_time = time.monotonic() - started
    result.update(
        state="shadow",
        role=role,
        path=asdict(inp.path),
        source_speed_mps=inp.speed_mps,
        source_free_flow_mps=inp.free_flow_mps,
        source_station_m=inp.station_m,
        source_unity_frame_count=job["source_unity_frame_count"],
        source_recording_frame=job["source_recording_frame"],
        command_history_basis="previous_sent_commands_on_original_native_body_epochs",
        observation_period_s=job["observation_period_s"],
        first_control=asdict(inp.first_control),
    )
    if "model_configuration" in job:
        result["model_configuration"] = job["model_configuration"]
        result["model_identity"] = job["model_identity"]
    if job.get("model_qualification_packet") is not None:
        result["model_qualification_packet"] = job["model_qualification_packet"]
        from behavior.coordinated_options import evaluate
        from behavior.coordinated_assessment import ErrorEnvelope

        context = job["assessment_context"]
        options = evaluate(
            job,
            envelope=ErrorEnvelope(**json.loads(job["model_qualification_packet"])["policy"]),
            **context,
            continuation=role in ("executed_continuation", "executed_recovery"),
            prediction=result
        )
        result["common_assessment"] = {
            k: v for k, v in options.items() if k not in ("prediction", "recovery_prediction")
        }
        if options.get("recovery_prediction") is not None:
            result["recovery_forecast"] = options["recovery_prediction"]

    def serialize_trace(prediction):
        prediction["trace"] = [
            dict(
                **{k: v for k, v in point.items() if k != "actors"},
                actors=[asdict(a) for a in point["actors"]]
            )
            for point in prediction["trace"]
        ]

    serialize_trace(result)
    if result.get("recovery_forecast") is not None:
        serialize_trace(result["recovery_forecast"])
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
        self.recovery_worker = None
        self.ready = None
        self.waiting = None
        self.qualification = None
        self.qualification_packet = None
        self.assessment = None
        from behavior.coordination_evidence import model_config, model_identity

        # This is the complete constructor configuration, before the existing
        # later map-derived lateral thresholds mutate the shared config dict.
        # Those derived values are not inputs to this straight-road rollout.
        self.model_configuration = deepcopy(model_config(route.config))
        self.model_identity = model_identity(self.model_configuration)
        if route.cfg["coordination_mode"] == "enabled":
            from behavior.coordination_evidence import load_qualification

            self.qualification = load_qualification(
                route.cfg["coordination_qualification"], route.config
            )
            self.qualification_packet = Path(route.cfg["coordination_qualification"]).read_text()
            if (
                hashlib.sha256(self.qualification_packet.encode()).hexdigest()
                != self.qualification.receipt_sha256
            ):
                raise ValueError("Qualification receipt changed during initialization")
        actors = [a for a in route.track.get("traffic_actors", []) if a.get("enabled", True)]
        if route.track.get("lead_vehicle", {}).get("enabled", False):
            actors.insert(0, route.track["lead_vehicle"])
        self.has_unqualified_gap_responses = any(a.get("gap_response_mode", "off") != "off" for a in actors)
        self.fixed_desired = tuple(self.fixed_desired_speed(a) for a in actors)
        if self.qualification is not None:
            from av_stack.coordination_recovery_worker import InitialRecoveryWorker
            self.recovery_worker = InitialRecoveryWorker()

    @staticmethod
    def fixed_desired_speed(actor):
        # Domain identification only. Forecasts receive current native desired
        # speed, never the future values/timing of an actor's scenario script.
        if actor.get("gap_response_mode", "off") != "off":
            return None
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

    def prepare_recording_worker(self, output):
        """Start the passive process while parked, without taking a snapshot."""
        if not output or self.worker is not None:
            return
        worker = PredictionWorker(Path(output).with_suffix(".coordination"), calculate_snapshot)
        try:
            worker.prime()
        except BaseException:
            worker.close()
            raise
        self.worker = worker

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
        if self.recovery_worker is not None:
            self.recovery_worker.close()
            self.recovery_worker = None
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

    @staticmethod
    def preview_first_control(owner, gov, raw, reference, frame_values):
        """Preview the existing pre-controller inputs; never step an owner.

        Initial admission is limited to a straight, positive-speed from-rest
        path without post-teleport intervention. The post-decision snapshot
        independently records the actual inputs for native parity/replay.
        """
        if (
            reference is None
            or frame_values is None
            or getattr(owner, "post_jump_cooldown_frames", 0) > 0
            or getattr(owner.controller.longitudinal_controller, "rolling_back", False)
        ):
            raise ValueError("Unmodified current longitudinal source required")
        lc = owner.config["control"]["longitudinal"]
        idm = float(raw.get("acc_idm_accel_mps2", 0.0) or 0.0)
        routed = bool(
            lc.get("acc_idm_accel_routing_enabled")
            and not lc.get("acc_idm_accel_routing_shadow_mode", True)
            and raw.get("acc_active", 0.0)
            and (idm < 0 or lc.get("acc_idm_accel_routing_positive"))
        )
        accel = idm if routed else gov["planned_accel"]
        if gov.get("final_longitudinal_owner_code") == "exit_yield":
            proposed = float(gov["exit_yield_accel_mps2"])
            if accel is None or proposed < accel:
                accel, routed = proposed, False
        velocity = reference["velocity"]
        maximum = owner.safety_config.get("max_speed", 10.0)
        if velocity > maximum:
            velocity = 0.9 * maximum
        floor = owner.speed_governor.config.comfort_governor_min_speed
        return FirstControl(
            velocity,
            accel,
            str(raw.get("acc_state_code", "") or ""),
            idm,
            routed,
            bool(getattr(owner, "emergency_stop_latched", False)),
            frame_values["control_dt"],
            reference.get("curvature"),
            float(floor) if floor > 0 else reference.get("min_speed_floor"),
            frame_values.get("smoothed_grade", 0.0),
        )

    def admission(self, owner, observation, gov, raw, reference, frame_values, road_permitted,
                  *, first_control=None, actual_command=None, current_source=None,
                  deadline_wall_s=None):
        """Return one same-epoch observation for the existing planner."""
        from types import SimpleNamespace
        from behavior.coordinated_options import evaluate

        r, o = self.route, observation
        self.assessment = dict(
            schema_version="exit_coordination_decision_v1",
            time_s=o.t,
            command_authority=False,
            result="unavailable",
            reason="outside_supported_new_admission",
            model_qualification_sha256=None,
        )
        if (self.has_unqualified_gap_responses and r.last_intent.get("requested")
            and not (r.committed or r.missed or r.aborted)
            and getattr(getattr(owner, "_lane_change_decision", None), "state", "") not in ("changing", "abort")):
            self.assessment["reason"] = "driver_response_domain_not_qualified"
            return replace(o, coordinated_departure_required=True, coordinated_timing=None)
        initial_speed = max(
            float(
                getattr(
                    owner, "_track_ego_initial_speed_mps", r.track.get("ego_initial_speed_mps", 0.0)
                )
                or 0.0
            ),
            float(raw.get("egoInitialSpeedMps", 0.0) or 0.0),
        )
        if initial_speed > 0:
            self.assessment["reason"] = "cold_rolling_camera_initialization_not_qualified"
            return o
        if (
            self.qualification is None
            or not road_permitted
            or not r.last_intent.get("requested")
            or not r.last_intent.get("source_available")
            or r.committed
            or r.missed
            or r.aborted
            or o.physical_lane != o.current_target
            or abs(r.required_lane - o.physical_lane) != 1
            or getattr(getattr(owner, "_lane_change_decision", None), "state", "")
            in ("changing", "abort")
            or o.speed_mps < r.lane_cfg.min_speed_ratio * o.free_flow_speed_mps
            or not mobil_terms(
                r.lane_cfg,
                o.speed_mps,
                o.free_flow_speed_mps,
                o.physical_lane,
                r.required_lane,
                o.traffic,
            ).safe
        ):
            return o
        current_yield = r.yield_runtime.current_observation if r.yield_runtime is not None else None
        if (type(raw.get("gtLaneDesiredSpeedSchema")) is not int
                or raw["gtLaneDesiredSpeedSchema"] != 1 or current_yield is None
                or type(current_yield.desired_speed_schema) is not int
                or current_yield.desired_speed_schema != 1):
            self.assessment["reason"] = "current_driver_preferences_unavailable"
            return o
        try:
            assessment_wall_start = time.monotonic()
            if current_source is not None and not current_source():
                raise ValueError('Staged input is no longer current')
            first = (self.preview_first_control(owner, gov, raw, reference, frame_values)
                     if first_control is None else first_control)
            job = self.snapshot(
                owner, o, SimpleNamespace(state="keep", reason="candidate"), gov, raw, first
            )
            if job is None:
                self.assessment["reason"] = self.last["reason"]
                return o
            inp = job["input"]
            if not self.qualification.supports(inp):
                self.assessment["reason"] = "outside_qualified_speed_domain"
                return o
            covariance = owner._camera_lane_snapshot["covariance"]
            envelope = self.qualification.envelope(3 * math.sqrt(float(covariance[0][0])))
            lateral = 3 * math.sqrt(float(covariance[1][1])) + r.lane_cfg.abort_tracking_margin_m
            context = dict(envelope=envelope, lateral_bound_m=lateral,
                deadline_station_m=r.connection.decision_station_m, crossing_permitted=True)
            request = None
            provider = None
            if self.recovery_worker is not None:
                from behavior.coordinated_options import assessment_arguments
                deadline = owner._camera_lane_snapshot.get('feedback_deadline_physics_s')
                if type(deadline) not in (int, float) or not math.isfinite(deadline):
                    raise ValueError('Current native feedback deadline required')
                limit = assessment_wall_start + max(0.0, deadline - o.t)
                if deadline_wall_s is not None:
                    limit = min(limit, deadline_wall_s)
                request = self.recovery_worker.prepare(job, assessment_arguments(job, **context),
                    deadline_wall_s=limit,
                    include_primary=True)
                provider = lambda current, arguments, horizon: self.recovery_worker.finish(
                    request, current, arguments, horizon)
            try:
                if getattr(request, 'primary_future', None) is not None:
                    options = self.recovery_worker.finish_departure(
                        request, job, assessment_arguments(job, **context))
                else:
                    options = evaluate(job, **context, skip_blocked_recovery=True,
                                       recovery_provider=provider)
            finally:
                if request is not None:
                    self.recovery_worker.discard(request)
            if current_source is not None and not current_source():
                raise ValueError('Staged input changed while assessing')
            if deadline_wall_s is not None and time.monotonic() > deadline_wall_s:
                raise TimeoutError('Staged assessment exceeded original feedback deadline')
            if actual_command is not None:
                predicted = options.get('primary_delivery', {}).get('first_command')
                if predicted is None:
                    trace = options.get('prediction', {}).get('trace', ())
                    predicted = trace[0] if trace else None
                if (not isinstance(predicted, dict) or any(
                        type(predicted.get(k)) not in (int, float)
                        or not math.isfinite(predicted[k]) or not 0 <= predicted[k] <= 1
                        or type(actual_command.get(k)) not in (int, float)
                        or not math.isfinite(actual_command[k])
                        or abs(predicted[k] - actual_command[k]) > 1e-6
                        for k in ('throttle', 'brake'))):
                    raise ValueError('Staged first command does not match published control')
            passed = all(
                options[k] is not None and options[k]["result"] == "conditional_pass"
                for k in ("primary", "recovery")
            )
            self.assessment.update(
                result="pass" if passed else "blocked",
                reason="same_timeline_candidate_and_origin_hold"
                if passed
                else "complete_candidate_blocked",
                model_qualification_sha256=self.qualification.receipt_sha256,
                original_navigation_state=r.last_intent["state"],
                source_unity_frame_count=raw.get("unityFrameCount"),
                source_recording_frame=job["source_recording_frame"],
                path=asdict(inp.path),
                first_control=asdict(first),
                primary=options["primary"],
                recovery=options["recovery"],
                recovery_kind=options["recovery_kind"],
                lateral_bound_m=lateral,
                assessment_wall_ms=1000 * (time.monotonic() - assessment_wall_start),
                recovery_delivery=options.get('recovery_delivery'),
                primary_delivery=options.get('primary_delivery'),
            )
            coverage = r.last_intent.get("traffic", {})
            if not all(coverage.get(k) for k in ("fresh", "front", "side", "rear")):
                raise ValueError("Current complete traffic coverage required")
            prepared = replace(o, permitted=True, mandatory_target_lane=inp.target_lane,
                coordinated_departure_required=True, coordinated_timing=None)
            self.assessment['confirmation_basis'] = 'current_measured_gap_then_fresh_trajectory'
            if not passed:
                return prepared
            target_time = options["primary"]["metrics"]["target_lane_time_s"]
            timing = CoordinatedTiming(
                o.t,
                o.station_m,
                o.speed_mps,
                o.free_flow_speed_mps,
                inp.origin_lane,
                inp.target_lane,
                inp.lane_count,
                inp.lane_width_m,
                inp.path.length_m,
                target_time,
                self.qualification.receipt_sha256,
            )
            r.last_intent.update(state="prepare_exit", reason="qualified_coordinated_candidate")
            return replace(prepared, coordinated_timing=timing)
        except Exception as error:
            self.assessment.update(
                result="unavailable", reason="assessment_unavailable:" + str(error)
            )
            # Unsupported model conditions retain the original live owner.
            return o

    def snapshot(self, owner, obs, decision, gov, raw, first):
        r = self.route
        now = obs.t
        self.last = self.unavailable("not_selected_for_model_observation", now, "not_sampled")
        y = r.yield_runtime
        current = y.current_observation if y is not None else None
        row = r.last_intent
        if (
            current is None
            or current.time_s != now
            or not current.supported
            or current.finished
            and decision.state != "abort"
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
        if r.committed or r.missed or r.aborted and decision.state != "abort":
            self.last = self.unavailable("outside_supported_prediction_execution", now)
            return
        lane = obs.physical_lane
        goal = r.required_lane
        if decision.state in ("changing", "abort"):
            path = decision.path
            if (not isinstance(path, (LaneChangePath, TwoPhaseReturnPath))
                    or obs.station_m < path.u0 or path.finished(obs.station_m)):
                self.last = self.unavailable("remaining_production_path_required", now)
                return
            role = (
                "executed_recovery"
                if decision.state == "abort"
                else "executed_commit"
                if decision.reason == "committed"
                else "executed_continuation"
            )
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
            yield_observation=replace(current, finished=True)
            if decision.state == "abort"
            else current,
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
            model_configuration=self.model_configuration,
            model_identity=self.model_identity,
        )
        if self.qualification_packet is not None:
            job["model_qualification_packet"] = self.qualification_packet
            covariance = owner._camera_lane_snapshot["covariance"]
            job["assessment_context"] = dict(
                lateral_bound_m=3 * math.sqrt(float(covariance[1][1]))
                + r.lane_cfg.abort_tracking_margin_m,
                deadline_station_m=r.connection.decision_station_m,
                crossing_permitted=bool(owner._lane_model.lane_change_permitted),
            )
        return job

    def note(self, owner, obs, decision, gov, raw, first):
        r = self.route
        now = obs.t
        self.poll()
        self.last = self.unavailable("not_selected_for_model_observation", now, "not_sampled")
        state = (r.last_intent.get("state"), decision.state, decision.reason == "committed")
        changed = state != self.last_state
        # Telemetry cadence only; fresh decision assessment is a separate call.
        if now - self.last_sample < r.lane_cfg.confirm_s and not changed:
            return
        if self.worker is not None and self.worker.busy and not changed:
            self.last = self.unavailable("background_snapshot_in_progress", now, "not_sampled")
            return
        job = self.snapshot(owner, obs, decision, gov, raw, first)
        if job is None:
            return
        self.last_sample, self.last_state = now, state
        role = job["role"]
        frame = job["source_recording_frame"]
        output = owner.recorder.output_file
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


class StagedAdmission:
    """One camera cycle's private assessment, with no independent authority.

    Capture before the real PID call; finish after the real command publication.
    The original planner and admission protocol still own the decision.
    """

    @staticmethod
    def eligible(owner, route, observation, road_permitted):
        if not (getattr(owner, '_admission_cycle_token', None) is not None
            and road_permitted and observation.physical_lane == observation.current_target
            and getattr(owner, '_lane_change_path', None) is None
            and getattr(owner, '_gt_control_override', None) is None
            and not getattr(getattr(owner, '_steering_injection', None), 'enabled', False)
            and observation.regime_is_lmpc
            and observation.speed_mps >= route.lane_cfg.min_speed_ratio * observation.free_flow_speed_mps):return False
        runtime=getattr(route,'coordination_runtime',None)
        choose=getattr(runtime,'departure_target',None)
        try:target=choose(observation) if choose is not None else route.required_lane
        except ValueError:return False
        requested=getattr(runtime,'navigation_allows_staging',None)
        navigation_ready=requested() if requested is not None else route.last_intent.get('state')=='approach'
        return bool(abs(target - observation.physical_lane) == 1
            and mobil_terms(route.lane_cfg, observation.speed_mps, observation.free_flow_speed_mps,
                            observation.physical_lane, target, observation.traffic).safe
            and navigation_ready
            and route.last_intent.get('requested') and route.last_intent.get('source_available')
            and not (route.committed or route.missed or route.aborted)
            and getattr(owner, '_camera_lane_snapshot', {}).get('local_candidate_eligible'))

    @staticmethod
    def fingerprint(owner, raw):
        # Control annotations may change; the estimator, image and native pose
        # used to build this input must not. Serialize only semantic inputs.
        snapshot = owner._camera_lane_snapshot
        keys = ('road_id', 'local_candidate_eligible', 'state', 'mean', 'covariance',
                'observation_frame_id', 'observation_time_s', 'measurement_age_s')
        from perception.junction_feedback import json_value
        value = {k: snapshot.get(k) for k in keys}
        model = owner._lane_model
        value['lane_model'] = {k: getattr(model, k, None) for k in (
            'physical_lane_index', 'ego_lane_index', 'target_lane_index',
            'lane_count', 'lane_width_m', 'lane_change_permitted')}
        value['traffic'] = {k: v for k, v in raw.items()
                            if k.startswith(('trafficActor', 'gtLane'))}
        from av_stack.response_prediction import ResponseCoordinationRuntime
        runtime=getattr(getattr(owner,'_exit_route_runtime',None),'coordination_runtime',None)
        if isinstance(runtime,ResponseCoordinationRuntime):
            value['traffic']={k:raw.get(k) for k in ('trafficActorStationM','trafficActorSpeedMps',
                'trafficActorReaction','gtLaneLeaderGapM','gtLaneLeaderSpeedMps',
                'gtLaneFollowerGapM','gtLaneFollowerSpeedMps')}
        value['applied_indication'] = raw.get('egoAppliedIndicationJson')
        value['speed_mps'] = raw.get('speed')
        value.update(camera=getattr(owner, '_camera_accepted_camera', None),
                     native_frame=raw.get('unityFrameCount'),
                     native_clock=raw.get('physicsClockJson'), native_time=raw.get('unityTime'))
        return json.dumps(json_value(value), sort_keys=True, allow_nan=False)

    def __init__(self, owner, observation, gov, raw, reference, frame_values, road_permitted):
        self.started = time.monotonic()
        self.token = owner._admission_cycle_token
        self.source = self.fingerprint(owner, raw)
        self.observation = deepcopy(observation)
        self.raw_live = raw
        self.gov = gov
        self.reference = reference
        self.frame_values = frame_values
        self.road_permitted = road_permitted
        deadline = owner._camera_lane_snapshot.get('feedback_deadline_physics_s')
        self.deadline = (self.started + max(0., deadline - observation.t)
            if type(deadline) in (int, float) and math.isfinite(deadline) else self.started)
        self.frozen = self.first = None
        self.error = None
        self.consumed = False

    def current(self, owner):
        try:
            return (owner._admission_cycle_token is self.token
                and self.source == self.fingerprint(owner, self.raw_live))
        except (AttributeError, TypeError, ValueError):
            return False

    def capture(self, owner, gov, raw, first):
        """Copy only model owners; HDF, bridge and MPC solver stay live/uncopied."""
        from types import SimpleNamespace
        try:
            if self.frozen is not None or self.first is not None:
                raise ValueError('Duplicate pre-control capture')
            if not self.current(owner) or not isinstance(first, FirstControl):
                raise ValueError('Current actual FirstControl required')
            if (getattr(owner, 'post_jump_cooldown_frames', 0) > 0
                    or getattr(owner.controller.longitudinal_controller, 'rolling_back', False)):
                raise ValueError('Unmodified current longitudinal source required')
            recorder = owner.recorder
            values = dict(controller=SimpleNamespace(
                longitudinal_controller=owner.controller.longitudinal_controller),
                recorder=SimpleNamespace(output_file=recorder.output_file,
                                         frame_count=recorder.frame_count))
            for key in ('acc_controller', 'acc_sensor', 'speed_governor',
                        '_velocity_profiler', '_velocity_profile_base', '_velocity_profile',
                        '_velocity_profiler_shadow_mode', 'original_target_speed', 'config',
                        'safety_config', '_camera_lane_snapshot', '_lane_model'):
                values[key] = getattr(owner, key)
            for key, default in (('emergency_stop_latched', False),
                                 ('_track_ego_initial_speed_mps', 0.),
                                 ('post_jump_cooldown_frames', 0),
                                 ('_lane_change_decision', None)):
                values[key] = getattr(owner, key, default)
            self.frozen, self.gov, self.raw, self.reference, self.frame_values = deepcopy((
                SimpleNamespace(**values), gov, raw, self.reference, self.frame_values))
            self.first = first
        except Exception as error:
            self.error = 'pre_control_capture:' + str(error)

    def finish(self, owner, command, sent_mono):
        wait_start = time.monotonic()
        if self.consumed:
            raise ValueError('Staged admission already consumed')
        self.consumed = True
        route = owner._exit_route_runtime
        runtime = route.coordination_runtime
        observation = self.observation
        try:
            if self.error or self.frozen is None or self.first is None:
                raise ValueError(self.error or 'Actual pre-control capture required')
            if not self.current(owner):
                raise ValueError('Staged input is no longer current')
            trace = command.get('_command_trace_context', {})
            if (type(sent_mono) not in (int, float) or not math.isfinite(sent_mono)
                    or trace.get('writer') != 'camera'
                    or trace.get('vehicle', {}).get('unity_frame_count') != self.raw.get('unityFrameCount')
                    or trace.get('vehicle', {}).get('physics_clock_json') != self.raw.get('physicsClockJson')
                    or trace.get('feedback', {}).get('target_lane_index') != observation.current_target
                    or command.get('emergency_stop')
                    or command.get('b1_bypass_active')
                    or getattr(owner, 'emergency_stop_latched', False)
                    or command.get('regime') != 1):
                raise ValueError('Unmodified camera LMPC command required')
            observation = runtime.admission(self.frozen, observation, self.gov, self.raw,
                self.reference, self.frame_values, self.road_permitted,
                first_control=self.first, actual_command=command,
                current_source=lambda: self.current(owner), deadline_wall_s=self.deadline)
        except Exception as error:
            runtime.assessment = dict(schema_version='exit_coordination_decision_v1',
                time_s=observation.t, command_authority=False, result='unavailable',
                reason='staged_assessment_unavailable:' + str(error),
                model_qualification_sha256=None)
        if not self.current(owner):
            # A reentrant/new camera cycle owns its own planner state.
            runtime.assessment['result'] = 'unavailable'
            runtime.assessment['reason'] = 'staged_input_changed'
            return
        runtime.assessment.update(command_publication='before_current_assessment',
            post_send_assessment_ms=1000 * (time.monotonic() - wait_start),
            staging_elapsed_ms=1000 * (time.monotonic() - self.started))
        owner._pf_finish_lane_change(observation, self.road_permitted, self.gov)
        if self.frozen is not None and self.first is not None and self.error is None:
            decision = owner._lane_change_decision
            try:
                runtime.note(self.frozen, observation, decision, self.gov, self.raw, self.first)
            except Exception as error:
                runtime.last = runtime.unavailable('prediction_error:' + str(error), observation.t)
