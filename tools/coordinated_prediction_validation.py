"""Compare executed shadow forecasts with later native observations only.

Counterfactual forecasts are counted but never scored against an execution that
did not happen. These are model-development statistics, not admission credit.
"""
from pathlib import Path
import hashlib
import json

import h5py
import numpy as np

from tools.camera_clock import direct_physics_clock


def summary(values):
    a = np.asarray(values, float)
    if not len(a):
        return dict(count=0)
    return dict(
        count=len(a),
        mean=float(a.mean()),
        p50_abs=float(np.quantile(abs(a), 0.5)),
        p95_abs=float(np.quantile(abs(a), 0.95)),
        maximum_abs=float(abs(a).max()),
        minimum=float(a.min()),
        maximum=float(a.max()),
    )


def modeled_actor_row(stations, speeds, count, observed_count=None):
    """Use the complete actor count; unused recorder columns are explicit -1.

    The minimum four-column storage width is not a fourth physical actor.
    Missing actors, extra nonpadding values and count changes remain errors.
    """
    if (
        type(count) is not int
        or count < 0
        or observed_count is not None
        and observed_count != count
    ):
        raise ValueError("Actor identity count changed")
    result = []
    for values in (stations, speeds):
        values = np.asarray(values, float)
        if (
            values.ndim != 1
            or len(values) < count
            or not np.isfinite(values).all()
            or np.any(values[:count] < 0)
            or np.any(values[count:] != -1)
        ):
            raise ValueError("Incomplete actor source or nonpadding extra actor")
        result.append(values[:count])
    return tuple(result)


def completed_artifact(reference, recording):
    if (
        reference.get("command_authority") is not False
        or reference.get("qualified_for_admission") is not False
    ):
        raise ValueError("Historical observation cannot become an admission result")
    root = Path(recording).resolve().parent
    for path_key, hash_key in (
        ("artifact_relative_path", "artifact_sha256"),
        ("input_relative_path", "input_sha256"),
    ):
        relative = Path(reference[path_key])
        path = (root / relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root):
            raise ValueError("Background artifacts must stay beside their recording")
        from tools.development_storage import diagnostic_bytes
        raw = diagnostic_bytes(path, recording)
        if hashlib.sha256(raw).hexdigest() != reference[hash_key]:
            raise ValueError("Background artifact hash mismatch")
        if path_key == "artifact_relative_path":
            prediction = json.loads(raw)
    if any(
        prediction.get(k) != reference.get(k)
        for k in ("source_time_s", "role", "source_unity_frame_count", "source_recording_frame")
    ):
        raise ValueError("Snapshot/artifact source identity differs")
    return prediction


def straight_truth_chart(root):
    """Return the initial straight chart, including geometry-identical splits.

    A speed-limit boundary does not end a geometric chart. Stop at the first
    curvature or geometric discontinuity; never bridge a later straight,
    another road, or an unsupported grade. RoadCurve rejects graded roads.
    """
    from av_stack.road_network import EPS, wrap

    first = root.segments[0]
    if first.curvature_right_per_m != 0:
        raise ValueError("Straight initial body-truth chart required")
    previous = first
    count = 1
    for segment in root.segments[1:]:
        if (
            segment.curvature_right_per_m != 0
            or abs(segment.start_m - previous.end_m) > EPS
            or abs(wrap(segment.heading_right_rad - first.heading_right_rad)) > EPS
            or not np.allclose(
                segment.origin, previous.frame(previous.end_m).point, rtol=0, atol=EPS
            )
        ):
            break
        previous = segment
        count += 1
    return root.frame(0.0), dict(
        start_m=first.start_m, end_m=previous.end_m, straight_segments=count
    )


def analyze(recording, output, *, project_prediction=None, purpose_withdrawal_sha256=None, native_truth=None):
    path = Path(recording)
    out = Path(output)
    if out.exists():
        raise ValueError("Output must be new")
    with path.open("rb") as stream:
        before = hashlib.file_digest(stream, "sha256").hexdigest()
    if native_truth is not None:
        from tools.response_native_observation_truth import bind_native_truth
        bind_native_truth(native_truth, path, recording_sha256=before)
    with h5py.File(path, "r") as f:
        clock = direct_physics_clock(f, "vehicle")
        if not clock["supported"] or not all(
            np.all(clock[k])
            for k in ("metadata_valid", "monotonic_valid", "pose_supported", "observed_valid")
        ):
            raise ValueError("Complete original native body epochs required")
        times = clock["timestamps"]
        purpose_boundaries=[]
        if purpose_withdrawal_sha256 is not None:
            cfg=json.loads(f['meta/runtime_config_json'][0])
            settings=cfg.get('behavior',{}).get('route_intent',{}).get('response_prediction') or {}
            if settings.get('return_experiment_sha256')!=purpose_withdrawal_sha256:
                raise ValueError('External purpose boundary lacks its source-bound registered child')
            from tools.physical_returns import analyze_returns
            proof=analyze_returns(f)
            if proof['status']!='PASS':
                raise ValueError('External purpose boundary lacks complete independent source/application/return proof')
            purpose_boundaries=[dict(source_time_s=v['source_time_s'],request_id=v['request_id'],
                first_physics_time_s=v['first_physics_time_s'],settled_time_s=v['settled_time_s']) for v in proof['accepted']]
        if not np.all(np.asarray(f["vehicle/gt_station_projection_ego"][:]) == 1):
            raise ValueError("Direct continuous native station required for grading")
        rows = [json.loads(x) for x in f["control/route_intent_json"][:]]
        feedback = [json.loads(x) for x in f["control/lane_feedback_json"][:]]
        arrays = {
            key: np.asarray(f[key][:], float)
            for key in (
                "vehicle/gt_station_m",
                "vehicle/speed",
                "vehicle/traffic_actor_station_m",
                "vehicle/traffic_actor_speed_mps",
            )
        }
        truth_basis = "legacy_native_station_diagnostic"
        truth_chart = None
        if "vehicle/position" in f and "meta/runtime_config_json" in f:
            # Grade the direct body position on its native physics clock in the
            # independently source-bound chart. The separate station reporter
            # is not needed as a second geometric sampling approximation.
            from tools.exit_execution import recorded_network

            network = recorded_network(f)
            root = network.curves[network.topology.root_road_id]
            frame, truth_chart = straight_truth_chart(root)
            positions = np.asarray(f["vehicle/position"][:], float)
            stations = (positions - frame.point) @ frame.tangent
            eligible = np.array(
                [r.get("road_id") == network.topology.root_road_id for r in feedback]
            )
            eligible &= (stations >= truth_chart['start_m']) & (stations <= truth_chart['end_m'])
            arrays["vehicle/gt_station_m"] = np.where(eligible, stations, np.nan)
            truth_basis = "native_body_position_in_source_bound_straight_root_chart"
        commands = {
            key: np.asarray(f["control/" + key][:], float)
            for key in ("throttle", "brake")
            if "control/" + key in f
        }
        actor_counts = (
            np.asarray(f["vehicle/traffic_actor_count"][:], int)
            if "vehicle/traffic_actor_count" in f
            else None
        )
        checked_actor_rows = set()

        def check_actor_row(index, count):
            if (index, count) not in checked_actor_rows:
                modeled_actor_row(
                    arrays["vehicle/traffic_actor_station_m"][index],
                    arrays["vehicle/traffic_actor_speed_mps"][index],
                    count,
                    None if actor_counts is None else actor_counts[index],
                )
                checked_actor_rows.add((index, count))

        if (
            any(len(a) != len(times) for a in arrays.values())
            or len(rows) != len(times)
            or len(feedback) != len(times)
        ):
            raise ValueError("Body-aligned observations required")
        # Duplicate image refinements share one body epoch; retain the last
        # aligned row without inventing elapsed time or extra body samples.
        indices = np.r_[np.flatnonzero(np.diff(times) > 0), len(times) - 1]
        unique_times = times[indices]
        values = {key: value[indices] for key, value in arrays.items()}
        # Camera rows retain their source indices and every original eligibility
        # and trajectory-domain test. Only independent future truth is richer.
        camera_unique_times = unique_times
        camera_indices = indices
        if native_truth is not None:
            if truth_basis != 'native_body_position_in_source_bound_straight_root_chart':
                raise ValueError('Receipt truth needs the original source-bound straight body chart')
            if not np.array_equal(native_truth.original_camera_times, times):
                raise ValueError('Receipt truth changed original camera-body source indices')
            truth_stations = (native_truth.positions - frame.point) @ frame.tangent
            truth_stations = np.where((truth_stations >= truth_chart['start_m'])
                & (truth_stations <= truth_chart['end_m']), truth_stations, np.nan)
            truth_indices = np.r_[np.flatnonzero(np.diff(native_truth.times) > 0), len(native_truth.times)-1]
            unique_times = native_truth.times[truth_indices]
            values = {
                'vehicle/gt_station_m': truth_stations[truth_indices],
                'vehicle/speed': native_truth.speed[truth_indices],
                'vehicle/traffic_actor_station_m': native_truth.actor_stations[truth_indices],
                'vehicle/traffic_actor_speed_mps': native_truth.actor_speeds[truth_indices],
            }
        counts = {}
        errors = []
        forecasts = []
        seen = set()
        unscored = {}
        first_command_errors = []
        observations = []
        for frame, row in enumerate(rows):
            prediction = row.get("coordination_prediction")
            if (
                isinstance(prediction, dict)
                and prediction.get("state") == "shadow"
                and prediction.get("delivery_kind") == "bounded_background_snapshot"
            ):
                if abs(prediction["recorded_time_s"] - times[frame]) > 1e-6:
                    raise ValueError("Background delivery epoch mismatch")
                source_frame = prediction["source_recording_frame"]
                if (
                    type(source_frame) is not int
                    or not 0 <= source_frame <= frame
                    or abs(times[source_frame] - prediction["source_time_s"]) > 1e-6
                ):
                    raise ValueError("Background original recording epoch mismatch")
                if (
                    int(f["vehicle/unity_frame_count"][source_frame])
                    != prediction["source_unity_frame_count"]
                ):
                    raise ValueError("Background original native frame mismatch")
                prediction = completed_artifact(prediction, path)
                if project_prediction is not None:
                    prediction = project_prediction(prediction)
                first = prediction["trace"][0]
                mean = feedback[source_frame].get("mean")
                if not mean or abs(first["station_m"] - mean[0]) > 1e-8:
                    raise ValueError("Background snapshot station differs from original estimate")
                if np.float32(first["speed_mps"]) != np.float32(
                    arrays["vehicle/speed"][source_frame]
                ):
                    raise ValueError("Background snapshot speed differs from original source")
                for key, field in (
                    ("station_m", "vehicle/traffic_actor_station_m"),
                    ("speed_mps", "vehicle/traffic_actor_speed_mps"),
                ):
                    count = len(first["actors"])
                    check_actor_row(source_frame, count)
                    if not np.array_equal(
                        np.asarray([a[key] for a in first["actors"]], np.float32),
                        np.asarray(arrays[field][source_frame][:count], np.float32),
                    ):
                        raise ValueError("Background actor state differs from original source")
                frame = source_frame
            if project_prediction is not None and isinstance(prediction,dict) and 'graded_truth_branch' not in prediction:
                prediction = project_prediction(prediction)
            observations.append((frame, prediction))
            if isinstance(prediction, dict) and prediction.get("continuation_forecast"):
                child = dict(prediction["continuation_forecast"])
                for key in ("model_identity", "model_configuration", "source_free_flow_mps"):
                    if key in prediction:
                        child[key] = prediction[key]
                observations.append((frame, child))
        producer_contexts = {}
        missing_contexts = 0
        for frame, p in observations:
            if not isinstance(p, dict):
                continue
            state = p.get("state")
            counts[state] = counts.get(state, 0) + 1
            if state != "shadow":
                reason = p.get("reason", "unknown")
                unscored[reason] = unscored.get(reason, 0) + 1
                continue
            if (
                p.get("command_authority") is not False
                or p.get("qualified_for_admission") is not False
            ):
                raise ValueError("Shadow prediction authority contract changed")
            source = p["source_time_s"]
            if p.get("model_identity") is not None and p.get("model_configuration") is not None:
                context = dict(identity=p["model_identity"], configuration=p["model_configuration"])
                key = hashlib.sha256(
                    json.dumps(context, sort_keys=True, allow_nan=False).encode()
                ).hexdigest()
                producer_contexts[key] = context
            else:
                missing_contexts += 1
            if abs(source - times[frame]) > 1e-6:
                raise ValueError("Forecast source epoch mismatch")
            identity = (source, p["role"])
            if identity in seen:
                continue
            seen.add(identity)
            first = p["trace"][0]
            if all(key in commands and key in first for key in ("throttle", "brake")):
                first_command_errors.append(
                    max(abs(first[key] - commands[key][frame]) for key in ("throttle", "brake"))
                )
            info = dict(
                frame=frame,
                source_time_s=source,
                role=p["role"],
                scored_points=0,
                outside_domain_points=0,
                source_speed_mps=first["speed_mps"],
                source_free_flow_mps=p.get("source_free_flow_mps"),
                source_desired_speed_schema=p.get("source_desired_speed_schema"),
                native_desired_speed_schema=(
                    int(f["vehicle/lane_traffic_desired_speed_schema"][frame])
                    if "vehicle/lane_traffic_desired_speed_schema" in f else 0
                ),
                source_max_actor_desired_mps=max(
                    (a.get("desired_speed_mps", float("inf")) for a in first["actors"]), default=0.0
                ),
            )
            covariance = feedback[frame].get("covariance")
            info["source_station_bound_m"] = (
                3 * float(np.sqrt(covariance[0][0]))
                if covariance is not None and covariance[0][0] >= 0
                else None
            )
            if not np.isfinite(info["source_max_actor_desired_mps"]):
                info["source_max_actor_desired_mps"] = None
            if p["role"] == "counterfactual_commit_now":
                info["reason"] = "hypothetical_path_not_executed"
                forecasts.append(info)
                continue
            if p["role"] not in (
                "executed_commit",
                "executed_continuation",
                "executed_keep",
                "executed_recovery",
            ):
                raise ValueError("Unknown forecast role")
            keep_transition = next(
                (
                    times[k]
                    for k in range(frame + 1, len(rows))
                    if rows[k].get("maneuver_authorized") is True
                    or rows[k].get("lane_change_reason") == "committed"
                ),
                float("inf"),
            )
            purpose_end=min((b['source_time_s'] for b in purpose_boundaries
                if source<b['source_time_s']),default=float('inf'))
            if p['role'] in ('executed_commit','executed_continuation') and any(
                    b['source_time_s']<=source<b['settled_time_s'] for b in purpose_boundaries):
                raise ValueError('Post-withdrawal recovery mislabeled as the old departure')
            for point in p["trace"]:
                horizon = float(point["time_s"])
                if horizon <= 0:
                    continue
                target = source + horizon
                if p['role'] in ('executed_commit','executed_continuation') and target>=purpose_end:
                    info['outside_domain_points']+=1
                    info['external_purpose_cut_points']=info.get('external_purpose_cut_points',0)+1
                    info['causal_domain_end_time_s']=purpose_end
                    continue
                if p["role"] == "executed_keep" and target >= keep_transition:
                    info["outside_domain_points"] += 1
                    continue
                j = int(np.searchsorted(unique_times, target, side="left"))
                if (
                    j == 0
                    or j >= len(unique_times)
                    or unique_times[j] - unique_times[j - 1] > 0.2 + 1e-9
                ):
                    info["outside_domain_points"] += 1
                    continue
                camera_j = int(np.searchsorted(camera_unique_times, target, side='left'))
                if camera_j == 0 or camera_j >= len(camera_unique_times):
                    info['outside_domain_points'] += 1
                    continue
                lo, hi = camera_indices[camera_j - 1], camera_indices[camera_j]
                if any(
                    feedback[k].get("road_id") != "main"
                    or not feedback[k].get("local_candidate_eligible")
                    or rows[k].get("state")
                    in (
                        ("missed_exit", "exit_following")
                        if p["role"] == "executed_recovery"
                        else ("abort", "missed_exit", "exit_following")
                    )
                    for k in (lo, hi)
                ):
                    info["outside_domain_points"] += 1
                    continue
                if p["role"] == "executed_keep" and any(
                    rows[k].get("lane_change_reason") in ("committed", "changing", "cooldown")
                    or rows[k].get("maneuver_authorized") is True
                    for k in (lo, hi)
                ):
                    info["outside_domain_points"] += 1
                    continue
                fraction = (target - unique_times[j - 1]) / (unique_times[j] - unique_times[j - 1])

                def interpolate(key):
                    return values[key][j - 1] * (1 - fraction) + values[key][j] * fraction

                actual_s = interpolate("vehicle/gt_station_m")
                if not np.isfinite(actual_s):
                    info["outside_domain_points"] += 1
                    continue
                actual_v = interpolate("vehicle/speed")
                actor_s = interpolate("vehicle/traffic_actor_station_m")
                actor_v = interpolate("vehicle/traffic_actor_speed_mps")
                predicted = point["actors"]
                check_actor_row(lo, len(predicted))
                check_actor_row(hi, len(predicted))
                actor_s, actor_v = actor_s[: len(predicted)], actor_v[: len(predicted)]
                ids = [a["id"] for a in predicted]
                if ids != ["traffic/" + str(k) for k in range(len(predicted))]:
                    raise ValueError("Actor identities not source-bound order")
                es = np.asarray([a["station_m"] for a in predicted]) - actor_s
                ev = np.asarray([a["speed_mps"] for a in predicted]) - actor_v
                errors.append(
                    dict(
                        source_frame=frame,
                        horizon_s=horizon,
                        station_error_m=float(point["station_m"] - actual_s),
                        speed_error_mps=float(point["speed_mps"] - actual_v),
                        max_actor_station_error_m=float(abs(es).max()) if len(es) else 0.0,
                        max_actor_speed_error_mps=float(abs(ev).max()) if len(ev) else 0.0,
                    )
                )
                info["scored_points"] += 1
            forecasts.append(info)
    with path.open("rb") as stream:
        after = hashlib.file_digest(stream, "sha256").hexdigest()
    if before != after:
        raise ValueError("Input changed during read-only validation")
    bands = {}
    for name, lo, hi in [
        ("to_1s", 0.0, 1.0),
        ("1_to_3s", 1.0, 3.0),
        ("3_to_end", 3.0, float("inf")),
    ]:
        selected = [x for x in errors if lo < x["horizon_s"] <= hi + 1e-8]
        bands[name] = {
            k: summary([x[k] for x in selected])
            for k in (
                "station_error_m",
                "speed_error_mps",
                "max_actor_station_error_m",
                "max_actor_speed_error_mps",
            )
        }
    report = dict(
        schema_version="coordinated_prediction_validation_v1",
        status="OBSERVED",
        evidence_scope="model_development_on_executed_paths_only",
        source_recording=str(path.resolve()),
        source_sha256=before,
        command_authority=False,
        qualified_for_admission=False,
        state_counts=counts,
        unavailable_and_unsampled_reasons=unscored,
        forecasts=forecasts,
        scored_future_points=len(errors),
        first_command_absolute_error=summary(first_command_errors),
        producer_model_contexts=list(producer_contexts.values()),
        missing_model_context_forecasts=missing_contexts,
        truth_basis=truth_basis,
        **({'truth_chart': truth_chart} if truth_chart is not None else {}),
        **({'native_observation_truth': native_truth.evidence()} if native_truth is not None else {}),
        **({'verified_external_purpose_boundaries':purpose_boundaries,
            'purpose_withdrawal_manifest_sha256':purpose_withdrawal_sha256} if purpose_withdrawal_sha256 is not None else {}),
        horizon_bands=bands,
        dependence=(
            "Forecasts and horizon samples within each drive are correlated; "
            "counts are not independent trials."
        ),
        truth=(
            "Direct native body position/speed and complete simulator actor states; "
            "no lateral truth is fed to prediction."
        ),
    )
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out / "errors.json").write_text(json.dumps(errors, indent=2, allow_nan=False) + "\n")
    return report
