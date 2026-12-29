import hashlib
import json
from dataclasses import replace

import h5py
import numpy as np
import pytest

from tools import sim_event_catalog as catalog
from tools import sim_event_sources as sources


def make_episode(tmp_path, monkeypatch):
    """Small, complete registered development drive with distinct camera and vehicle epochs."""
    case = "fixture"
    base = tmp_path / "design" / case
    path = base / "recordings" / "drive.h5"
    path.parent.mkdir(parents=True)
    n = 901
    frames = np.arange(n)
    time = frames / 10.0
    provenance = {"track_id": case, "git_sha_full": "version"}

    def clocks(kind):
        return [json.dumps(dict(schema="unity_physics_clock_v1", source_kind=kind,
                                source_frame_id=i if kind == "camera" else -1,
                                unity_frame_count=i if kind == "camera" else i + 1,
                                simulation_time_s=float(t + .01), physics_time_s=float(t),
                                fixed_delta_time_s=.02, in_fixed_step=False, interpolation_mode=0,
                                direct_body_attachment=True, ground_truth_mode=False,
                                body_is_kinematic=False, pose_clock_supported=True))
                for i, t in enumerate(time)]

    def observation(i):
        actor = dict(actorId=0, phase=int(405 <= i < 460), role=0, capable=True, baseDesiredMps=9,
                     effectiveDesiredMps=9, ageS=0, offsetMps=0, offsetRateMps2=0, deltaMps=1,
                     delayS=1, rateMps2=1, jerkMps3=2, rangeM=50, idmMaxAccelMps2=2)
        return json.dumps(dict(schema=1, unityFrameCount=i+1, targetLane=-1, side=0,
                               signalProbe=False, lit=False, signalAgeS=0, actors=[actor]))

    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps({"recording_provenance": provenance})
        f["vehicle/timestamps"] = time
        f["vehicle/unity_time"] = time
        f["vehicle/physics_clock_json"] = clocks("vehicle")
        f["camera/physics_clock_json"] = clocks("camera")
        f["camera/capture_source_frame_id"] = frames
        f["camera/capture_unity_frame_count"] = frames
        f["vehicle/unity_frame_count"] = frames + 1
        f["camera/image_is_placeholder"] = np.zeros(n)
        f["camera/images"] = np.zeros((n, 2, 2, 3), dtype="u1")
        f["vehicle/traffic_actor_count"] = np.ones(n, dtype=int)
        f["vehicle/traffic_driver_response_observation_json"] = [observation(i) for i in range(n)]
        f["vehicle/traffic_actor_station_m"] = (time * 9)[:, None]
        f["vehicle/traffic_actor_speed_mps"] = np.full((n, 1), 9)
        f["vehicle/speed"] = np.full(n, 8)
        for key in ["throttle", "brake", "steering"]:
            f["control/" + key] = np.full(n, .1)
        states = ["keep"] * n
        states[400:410] = ["changing"] * 10
        states[410:420] = ["abort"] * 10
        f["control/lane_change_state"] = states
        f["control/route_intent_json"] = [json.dumps({"time_s": t, "lane_change_reason": state})
                                          for t, state in zip(time, states)]

    def fingerprint(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    raw_hash = fingerprint(path)
    receipt = {"case_id": case, "partition": "development", "qualifying_full_milestone": False,
               "acquisition_valid": True, "registration_sha256": "registration",
               "prospective_case_sha256": "case", "recording": {"path": str(path), "sha256": raw_hash}}
    receipt_path = base / "receipt.json"
    receipt_path.write_text(json.dumps(receipt))
    report = {"id": case, "schema": "response_selective_design_cell_v1",
              "independent_qualification_credit": False, "model_qualification_issued": False,
              "driving_release_complete": False, "recording_sha256": raw_hash,
              "acquisition_receipt_sha256": fingerprint(receipt_path)}
    report_path = base.parent / "grades" / case / "design-report.json"
    report_path.parent.mkdir(parents=True)
    report_path.write_text(json.dumps(report))
    entry = {"recording_name": path.name, "source_revision": "version", "case_sha256": "case",
             "recording_sha256": raw_hash, "receipt_sha256": fingerprint(receipt_path),
             "report_sha256": fingerprint(report_path), "world_sha256": "world"}
    registry = {"capture_set": "design", "lineage": "fixture-family", "episodes": {case: entry},
                "registration_sha256": "registration", "protected_sha256": {}}
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps(registry))
    monkeypatch.setattr(sources, "REGISTRY", registry_path)
    return path, registry


def test_catalog_and_replay_through_cli(tmp_path, monkeypatch):
    path, _ = make_episode(tmp_path, monkeypatch)
    before = path.stat().st_mtime_ns
    output = tmp_path / "catalog.json"
    prefix = ["--captures", str(tmp_path)]
    catalog.main([*prefix, "mine", "--output", str(output)])
    saved = json.loads(output.read_text())
    episode = saved["episodes"]["fixture"]
    assert not episode["source"]["training_eligible"] and not episode["source"]["qualification_credit"]
    control, event = sorted(episode["events"], key=lambda e: len(e["triggers"]))
    assert control["selection_probability"] == 1 / episode["control_candidates"]
    assert control["last_row"] < event["first_row"] or event["last_row"] < control["first_row"]
    assert event["first_row"] == 200 and event["last_row"] == 610
    assert [(r["kind"], r["row"]) for r in event["triggers"]] == [
        ("lane_change_started", 400), ("actor_response_started", 405), ("lane_change_abort", 410)]
    assert event["triggers"][1]["actor_id"] == 0
    assert event["triggers"][1]["camera_frame"] == 405 and event["triggers"][1]["vehicle_frame"] == 406
    play = [*prefix, "replay", str(output), event["id"], "--output", str(tmp_path / "played")]
    catalog.main(play)
    trace = json.loads((tmp_path / "played/trace.json").read_text())
    assert (tmp_path / "played/complete.json").exists()
    assert catalog.digest(trace["samples"]) == event["trace_sha256"]
    assert trace["samples"][210]["decision"]["maneuver_reason"] == "abort"
    assert path.stat().st_mtime_ns == before
    with pytest.raises(FileExistsError):
        catalog.main(play)
    event["end_s"] += 2
    output.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="no longer matches"):
        catalog.main([*play[:-1], str(tmp_path / "forged")])
    assert not (tmp_path / "forged").exists()


@pytest.mark.parametrize("fault", ["unknown", "protected_hash", "holdout_receipt", "report", "aliased_bytes"])
def test_source_denial_before_mining(tmp_path, monkeypatch, fault):
    path, registry = make_episode(tmp_path, monkeypatch)
    entry = registry["episodes"]["fixture"]
    case = "fixture"
    if fault == "unknown":
        case = "unregistered_independent"
    elif fault == "protected_hash":
        registry["protected_sha256"][entry["recording_sha256"]] = "historical_release"
    elif fault == "holdout_receipt":
        receipt = path.parents[1] / "receipt.json"
        data = json.loads(receipt.read_text())
        data["partition"] = "independent_holdout"
        receipt.write_text(json.dumps(data))
        entry["receipt_sha256"] = hashlib.sha256(receipt.read_bytes()).hexdigest()
        report = tmp_path / "design/grades/fixture/design-report.json"
        data = json.loads(report.read_text())
        data["acquisition_receipt_sha256"] = entry["receipt_sha256"]
        report.write_text(json.dumps(data))
        entry["report_sha256"] = hashlib.sha256(report.read_bytes()).hexdigest()
    elif fault == "report":
        (tmp_path / "design/grades/fixture/design-report.json").write_text("{}")
    else:
        other = tmp_path / "release.h5"
        other.write_bytes(b"protected recording substituted under the development filename")
        path.unlink()
        path.symlink_to(other)
    sources.REGISTRY.write_text(json.dumps(registry))
    with pytest.raises(ValueError):
        with sources.open_episode(tmp_path, case):
            pytest.fail("Protected or invalid source opened for mining")


def test_gaps_and_identity_changes_do_not_create_transitions(tmp_path, monkeypatch):
    path, registry = make_episode(tmp_path, monkeypatch)
    with h5py.File(path, "r+") as h:
        # Drop the observation at entry to the maneuver and mix actor epochs at response onset.
        h["vehicle/traffic_driver_response_observation_json"][399] = ""
        data = json.loads(h["vehicle/traffic_driver_response_observation_json"][405])
        data["unityFrameCount"] -= 1
        h["vehicle/traffic_driver_response_observation_json"][405] = json.dumps(data)
        source = dict(registry["episodes"]["fixture"], case_id="fixture")
        episode, segments = catalog.inspect_episode(h, source)
    reasons = [r for e in episode["events"] for r in e["triggers"]]
    assert {r["kind"] for r in reasons} == {"lane_keeping_control", "lane_change_abort"}
    assert sum(episode["quality"]["rejected_rows"].values()) == 2
    sample = segments[-1][0]
    following = segments[-1][1]
    assert catalog.continuous(sample, following)
    actor = following.actors[0]
    for disruptive in (replace(following, actors=()), replace(following, actors=(replace(actor, actor_id=3),)),
                       replace(following, actors=(replace(actor, station_m=10000),)),
                       replace(following, physics_s=sample.physics_s + 2)):
        assert not catalog.continuous(sample, disruptive)


def test_decision_unavailable_at_wrong_epoch():
    assert catalog.decision_at_epoch('{"time_s":1,"lane_change_reason":"old"}', 2) == {"available": False}
    assert catalog.decision_at_epoch("{}", 1) == {"available": False}


def test_catalog_output_never_overwrites_existing_file_or_alias(tmp_path):
    original = tmp_path / "original"
    original.write_bytes(b"holdout")
    alias = tmp_path / "alias"
    alias.symlink_to(original)
    with pytest.raises(FileExistsError):
        catalog.publish_json(alias, {})
    assert original.read_bytes() == b"holdout"
