from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest
import yaml

from tools import sim_event_experiment as experiment


def world_fixture():
    actor = dict(enabled=True, reaction="idm", travel_direction="same",
                 speed_profile={"type": "constant", "speed_mps": 9.0},
                 gap_response_delta_speed_mps=1.5, gap_response_delay_s=.75,
                 gap_response_rate_mps2=1.0, gap_response_jerk_mps3=2.0, gap_response_range_m=75.,
                 idm_max_accel_mps2=2., idm_comfortable_decel_mps2=3., idm_min_gap_m=2.,
                 idm_time_headway_s=1.5)
    return dict(lanes=3, lane_width_m=3.6, ego_lane=1, ego_initial_speed_mps=0., start_distance=1000.,
                loop=False, lead_vehicle={"enabled": False}, segments=[{"type": "straight", "length": 8000.}],
                traffic_actors=[dict(actor, lane=i//8, start_distance_m=850.+i*50,
                                     gap_response_mode="close" if i == 20 else "off") for i in range(24)],
                speed_limit=6.5)


def inputs(tmp_path):
    def save(name, data):
        p = tmp_path / name
        p.write_text(json.dumps(data))
        return hashlib.sha256(p.read_bytes()).hexdigest()

    raw = yaml.safe_dump(world_fixture())
    track = hashlib.sha256(raw.encode()).hexdigest()
    parent = dict(case_id="development", physics_step_s=.02, signal_start_time_s=60,
                  signal_end_time_s=330, actor_lanes=[i//8 for i in range(24)])
    dep = save("departure.json", parent)
    child = dict(case_id="development", departure_manifest_sha256=dep, start_time_s=60,
                 end_time_s=100, initial_relative_role=1)
    act = save("activation.json", child)
    case = dict(id="development", partition="development", track_sha256=track, truth_branch="close",
                activation_experiment_sha256=act, departure_experiment_sha256=dep)
    source = dict(case_id="development", case_sha256=save("validation-case.json", case), world_sha256=track)
    return {"meta/runtime_config_json": [json.dumps({"track": {"connected_source_yaml": raw}})]}, source


def test_only_digest_bound_development_assets_drive_experiment(tmp_path):
    h, source = inputs(tmp_path)
    world, _, spec, refs = experiment.experiment_inputs(h, source, tmp_path)
    assert spec == dict(mode="close", role=1, responder=1850, limit=6.5)
    assert refs["track_sha256"] == source["world_sha256"]
    assert len(world["traffic_actors"]) == 24
    foreign = dict(h)
    foreign["meta/runtime_config_json"] = [json.dumps({"track": {"connected_source_yaml": "lanes: 2"}})]
    with pytest.raises(ValueError, match="Embedded world"):
        experiment.experiment_inputs(foreign, source, tmp_path)
    (tmp_path / "activation.json").write_text("{}")
    with pytest.raises(ValueError, match="Changed source"):
        experiment.experiment_inputs(h, source, tmp_path)


@pytest.mark.parametrize("field", ["lane", "start", "desired", "second_responder", "clock", "geometry"])
def test_unsupported_world_is_rejected(field):
    w = world_fixture()
    scope = dict(physics_step_s=.02, actor_lanes=[i//8 for i in range(24)])
    if field == "lane":
        w["traffic_actors"][20]["lane"] = 1
    elif field == "start":
        w["ego_initial_speed_mps"] = 4
    elif field == "desired":
        w["traffic_actors"][1]["speed_profile"]["speed_mps"] = 12
    elif field == "second_responder":
        w["traffic_actors"][3]["gap_response_mode"] = "open"
    elif field == "clock":
        scope["physics_step_s"] = .1
    else:
        w["segments"][0]["type"] = "arc"
    with pytest.raises(ValueError):
        experiment.validate_world(w, "close", scope)


def test_recorded_change_uses_physics_epoch_and_bracketing_rows():
    trace = [dict(physics_s=100 + i*.13, row=50+i,
                  vehicle_frame=1000+i,
                  actors=[dict(actor_id=20, role=1, speed_mps=9 - i*.13*.1)]) for i in range(90)]
    e = dict(id="event", trace_sha256="trace", first_row=50,
             triggers=[dict(row=52, kind="actor_response_started", actor_id=20)])
    transition = dict(event_seq=1, physics_time_s=100.24, unity_frame_count=1001, target_lane=2, side=1,
                      accepted=True, trace_session="run", reason="accepted_command", trace_seq=42,
                      feedback_deadline_physics_s=100.3)
    signal = dict(schema="native_applied_indication_v1", origin="accepted_command", trace_session="run",
                  reason="accepted_command", physics_time_s=100.26, state_change_physics_s=100.24,
                  episode_start_physics_s=100.24, feedback_deadline_physics_s=100.3, unity_frame_count=1002,
                  target_lane=2, side=1, accepted=True, source_fresh=True, trace_seq=42, last_event_seq=1,
                  dropped_before_seq=0, events=[transition])
    h = {"vehicle/ego_applied_indication_json": {52: json.dumps(signal)}}
    measured = experiment.measured_response(h, e, trace)
    assert measured["applied_signal_physics_s"] == 100.24
    assert measured["speed_change_8s_mps"] == pytest.approx(-.8)
    assert measured["source_rows"] == [52, 113, 114]
    with pytest.raises(ValueError, match="continuous"):
        experiment.measured_response(h, e, trace[:35])
    signal["unity_frame_count"] -= 1
    h["vehicle/ego_applied_indication_json"][52] = json.dumps(signal)
    with pytest.raises(ValueError, match="epoch"):
        experiment.measured_response(h, e, trace)


def simulator_result(mode):
    change = {"open": 1.5, "close": -1.5, "off": 0.}[mode]
    return dict(spec={"mode": mode}, activation_time_s=65., observed_component_roles=[int(mode != "off")],
                responder_speed_change_8s=change, estop_control_frames=0, minimum_actual_body_gap_m=20.,
                diagnostic_samples=[dict(time_s=80, response_phase=3 if mode != "off" else 0, ego_station=1450.,
                                         ego_speed=6.5, actors=[dict(id="traffic/20", s=1500., v=9.+change)])])


def test_paired_runs_vary_only_one_policy_and_fail_on_missing_mechanism(monkeypatch):
    calls = []
    def simulate(spec, *, world, scope):
        calls.append((deepcopy(spec), id(world), id(scope)))
        return simulator_result(spec["mode"])
    monkeypatch.setattr(experiment, "simulate", simulate)
    spec = dict(mode="close", role=1, limit=6.5, responder=830)
    arms = experiment.paired_runs({}, {}, spec)
    assert [c[0]["mode"] for c in calls] == ["close", "close", "open", "off"]
    assert all(({**args, "mode": "close"}, w, s) == calls[0] for args, w, s in calls)
    measured = dict(actor_id=20, role=1, first_observed_physics_s=65.4, applied_signal_physics_s=65.38,
                    speed_change_8s_mps=-1.4)
    report = experiment.compare(arms, measured, 1)
    assert report["status"] == "OBSERVED"
    assert report["simulated_minus_recorded_signal_s"] == pytest.approx(-.38)
    assert report["recorded_signal_to_first_observation_s"] == pytest.approx(.02)
    assert report["eight_second_speed_change_error_mps"] == pytest.approx(-.1)
    for index, update, check in [
        (1, {"simulation_result_sha256": "different"}, "repeat_outputs_identical"),
        (2, {"signal_start_s": 72}, "same_signal_opportunity"),
        (2, {"speed_change_8s_mps": .001}, "alternative_reversed_speed_response"),
        (3, {"roles_during_signal": [1]}, "off_ignored_signal"),
        (0, {"actor_response_observed": False}, "recorded_response_recurred"),
    ]:
        changed = deepcopy(arms)
        changed[index].update(update)
        result = experiment.compare(changed, measured, 1)
        assert result["status"] == "NOT_REPRODUCED" and result["checks"][check] is False


def test_signal_alone_does_not_count_as_response():
    result = simulator_result("close")
    result["diagnostic_samples"][0]["response_phase"] = 0
    assert not experiment.arm_result(result)["actor_response_observed"]


def test_synthetic_module_filename_is_excluded_from_code_manifest(monkeypatch):
    monkeypatch.setitem(experiment.sys.modules, "test_dynamic", SimpleNamespace(__file__="_classes.py"))
    manifest = experiment.source_identity()
    assert "tools/sim_event_experiment.py" in manifest["files"]
    assert "_classes.py" not in manifest["files"]
