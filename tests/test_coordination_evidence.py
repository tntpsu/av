"""Holdout partition, prospective policy and executable identity boundaries."""
from dataclasses import asdict
import json

import pytest

from av_stack.config import load_config
from behavior.coordinated_assessment import ErrorEnvelope
from behavior.coordination_evidence import digest, load_qualification, model_identity


@pytest.fixture
def packet(tmp_path):
    cfg = load_config()
    policy = asdict(ErrorEnvelope(12, 0.1, 0.2, 0, 0.6, 0, 1, 0.05, 0, 0.15, 0.01))
    cells = [
        dict(
            id=regime,
            regime=regime,
            status="PASS",
            envelope_violations=0,
            physical_source_pass=True,
            scored_future_points=1000,
            recording_sha256=letter * 64,
            scored_roles=["executed_keep", "executed_commit", "executed_continuation"],
        )
        for regime, letter in [("awake", "a"), ("asleep", "b")]
    ]
    value = dict(
        schema_version="exit_motion_holdout_qualification_v1",
        status="PASS",
        partition="independent_holdout",
        driving_release_complete=False,
        model_identity=model_identity(cfg),
        policy=policy,
        prospective_policy_sha256=digest(policy),
        cells=cells,
        prospective_cell_ids=["awake", "asleep"],
        development_recording_sha256=["c" * 64],
        domain=dict(
            road="straight_root",
            traffic="source_bound_fixed_lane_current_desired_idm",
            startup="standing_camera_priming",
            minimum_speed_mps=6.0,
            maximum_speed_mps=13.0,
            maximum_actor_desired_mps=15.0,
        ),
    )
    path = tmp_path / "synthetic-unit-receipt.json"
    return cfg, path, value


def test_receipt_has_a_narrower_role_than_driving_release(packet):
    cfg, path, value = packet
    path.write_text(json.dumps(value))
    q = load_qualification(path, cfg)
    assert q.envelope(0.05).at(8) == pytest.approx((1.7, 0.6, 1.4, 0.23))
    with pytest.raises(ValueError):
        q.envelope(0.2)
    # Changing the production owners invalidates this model receipt.
    cfg["control"]["longitudinal"]["speed_loop_max_mps2"] += 0.01
    with pytest.raises(ValueError, match="changed"):
        load_qualification(path, cfg)


@pytest.mark.parametrize(
    "fault",
    [
        "development",
        "cell_missing",
        "duplicate",
        "regime",
        "physical",
        "error",
        "policy",
        "source",
        "phase",
        "release",
        "unqualified",
    ],
)
def test_incomplete_or_reused_evidence_cannot_enable_the_model(packet, fault):
    cfg, path, value = packet
    if fault == "development":
        value["development_recording_sha256"].append("a" * 64)
    elif fault == "cell_missing":
        value["cells"].pop()
    elif fault == "duplicate":
        value["cells"].append(value["cells"][0])
    elif fault == "regime":
        value["cells"][1]["regime"] = "awake"
    elif fault == "physical":
        value["cells"][0]["physical_source_pass"] = False
    elif fault == "error":
        value["cells"][0]["envelope_violations"] = 1
    elif fault == "policy":
        value["policy"]["own_station_rate_mps"] = 99.0
    elif fault == "source":
        value["model_identity"]["source_sha256"]["behavior/coordinated_prediction.py"] = "f" * 64
    elif fault == "phase":
        for cell in value["cells"]:
            cell["scored_roles"] = ["executed_keep"]
    elif fault == "release":
        value["driving_release_complete"] = True
    else:
        value["status"] = "OBSERVED"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        load_qualification(path, cfg)


@pytest.mark.parametrize("source", [
    "av_stack/exit_yield.py",
    "perception/junction_state.py",
    "perception/junction_estimator.py",
    "unity/AVSimulation/Assets/Scripts/CarController.cs",
    "unity/AVSimulation/Assets/Scripts/LaneTrafficTable.cs",
])
def test_current_driver_adapter_and_native_pairing_are_bound(packet, source):
    cfg, path, value = packet
    value["model_identity"]["source_sha256"][source] = "e" * 64
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="changed"):
        load_qualification(path, cfg)


def test_legacy_identity_is_diagnostic_only_and_cannot_authorize(packet):
    from behavior.coordination_evidence import verify_qualification
    cfg, path, value = packet
    from behavior.coordination_evidence import C23_MODEL_SOURCES
    value["model_identity"]["source_sha256"] = {
        k: v for k, v in value["model_identity"]["source_sha256"].items() if k in C23_MODEL_SOURCES
    }
    for name in ("av_stack/exit_yield.py",
                 "unity/AVSimulation/Assets/Scripts/CarController.cs",
                 "unity/AVSimulation/Assets/Scripts/LaneTrafficTable.cs"):
        del value["model_identity"]["source_sha256"][name]
    raw = json.dumps(value).encode()
    with pytest.raises(ValueError, match="changed"):
        verify_qualification(raw, cfg)
    assert verify_qualification(raw, cfg, require_current_sources=False)
    del value["model_identity"]["source_sha256"]["behavior/lane_change.py"]
    with pytest.raises(ValueError, match="changed"):
        verify_qualification(json.dumps(value).encode(), cfg, require_current_sources=False)
