"""T-UNITY-SPAWN-ON-ARC (2026-11-22): the start pose is written at static ride height, behind an arm. Promoted 2026-11-23: `start_av_stack.sh`
passes the arm by default; the player's own default is still the legacy pose, so one player serves both arms.

`GroundTruthReporter.Start` wrote the rigidbody ORIGIN onto the path's road-surface point. The chassis box reaches 0.50 m below the origin, so every
start embedded it 0.50 m in the single-sided road mesh — 0.80 m under ride height — and PhysX's ejection depended on where the mesh's triangle edges
cut the box: 0–51 N·s on four probed starts, 15.5–168 kN·s on four others (1.2–89° off the road heading at the first frame). The fix places the
origin at the chassis bottom plus the suspension's rest clearance above the road point (`CarController.PlaceAtRideHeight`). This file pins the C#
call paths to the arm, the ride height to the suspension constant it is derived from, and the two recorded fields through the Python chain; the lint
(`spawn_chassis_impulse`) is tested in tests/test_philviz_invariant_lint.py and the recorder round trip in tests/test_recorder_two_writer_fields.py.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CS = REPO / "unity" / "AVSimulation" / "Assets" / "Scripts"


class TestUnitySourcePins:
    gt = (CS / "GroundTruthReporter.cs").read_text()
    car = (CS / "CarController.cs").read_text()

    def test_the_player_defaults_to_the_legacy_pose(self):
        assert re.search(r"public bool spawnAtRideHeight = false;", self.gt)
        assert re.search(r"public bool spawnRideHeightApplied = false;", self.gt)

    def test_the_launcher_defaults_to_ride_height(self):
        sh = (REPO / "start_av_stack.sh").read_text()
        assert sh.count('SPAWN_AT_RIDE_HEIGHT="true"') == 1 and 'SPAWN_AT_RIDE_HEIGHT=""' not in sh
        # the ground-truth launcher starts the player itself and was not in the promotion gate: its runs stay on the legacy pose
        assert "--spawn-at-ride-height" not in (REPO / "start_ground_truth.sh").read_text(), "update SCRIPT_RUNBOOK + architecture 'Start pose'"

    def test_both_start_pose_writers_go_through_the_arm(self):
        # the start-override branch and the t = 0 branch each write the pose; a third writer must be added here with its own call
        assert self.gt.count("cachedCarRigidbody.position = startPos;") == 2
        assert self.gt.count("ApplySpawnRideHeight(startPos, startDir);") == 2
        for m in re.finditer(r"cachedCarRigidbody\.position = startPos;", self.gt):
            assert "ApplySpawnRideHeight(startPos, startDir);" in self.gt[m.end():m.end() + 1200], "a start pose is written without the arm"

    def test_the_arm_is_reported_only_when_the_placement_was_applied(self):
        body = self.gt[self.gt.index("private void ApplySpawnRideHeight("):]
        body = body[:body.index("\n    }")]
        assert "if (!spawnAtRideHeight || cachedCarRigidbody == null)" in body
        assert "spawnRideHeightApplied = car != null && car.PlaceAtRideHeight(" in body
        assert "groundTruthReporter.spawnRideHeightApplied ? 1 : 0" in (CS / "AVBridge.cs").read_text()

    def test_the_ride_height_is_derived_from_the_suspension_not_tuned(self):
        assert "public float RestChassisClearanceM => wheelSuspensionDistance * (1.0f - wheelSuspensionTargetPosition);" in self.car
        assert "spring.targetPosition = wheelSuspensionTargetPosition;" in self.car, "the spring and the start pose read ONE rest point"
        place = self.car[self.car.index("public bool PlaceAtRideHeight("):]
        place = place[:place.index("\n    }")]
        assert "(rotation * Vector3.up) * (bottomBelowOriginM + RestChassisClearanceM)" in place
        assert "rb.linearVelocity = Vector3.zero;" in place and "rb.angularVelocity = Vector3.zero;" in place

    def test_the_rest_clearance_is_the_one_the_probes_measured(self):
        d = float(re.search(r"public float wheelSuspensionDistance = ([0-9.]+)f;", self.car).group(1))
        t = float(re.search(r"private const float wheelSuspensionTargetPosition = ([0-9.]+)f;", self.car).group(1))
        # 0.35 × 0.85 = 0.2975 m; the player logged clearance 0.298 m and the settled car read 0.296–0.297 m on five level starts
        assert d * (1.0 - t) == pytest.approx(0.2975, abs=1e-4)

    def test_the_impulse_is_the_maximum_over_enter_and_stay(self):
        line = "chassisCollisionImpulseMaxNs = Mathf.Max(chassisCollisionImpulseMaxNs, collision.impulse.magnitude);"
        assert self.car.count(line) == 2
        for hook in ("void OnCollisionEnter(Collision collision)", "void OnCollisionStay(Collision collision)"):
            assert line in self.car[self.car.index(hook):self.car.index(hook) + 400], hook

    def test_cli_flag_reaches_the_player(self):
        sh = (REPO / "start_av_stack.sh").read_text()
        assert "--spawn-at-ride-height" in self.gt
        assert 'UNITY_PLAYER_ARGS+=("--spawn-at-ride-height" "$SPAWN_AT_RIDE_HEIGHT")' in sh


class TestPythonChain:
    """Both fields at every hop: a field dropped at one of them is recorded as its default on every frame, silently."""

    def test_bridge_orchestrator_format_and_recorder_carry_both_fields(self):
        bridge = (REPO / "bridge" / "server.py").read_text()
        orch = (REPO / "av_stack" / "orchestrator.py").read_text()
        fmt = (REPO / "data" / "formats" / "data_format.py").read_text()
        rec = (REPO / "data" / "recorder.py").read_text()
        for camel, snake in (("spawnAtRideHeight", "spawn_at_ride_height"), ("chassisCollisionImpulseMaxNs", "chassis_collision_impulse_max_ns")):
            assert f"{camel}: Optional[" in bridge, camel
            assert orch.count(f"'{snake}':") == 1 and orch.count(f"{snake}=") == 1, f"{snake}: the state dict AND the VehicleState kwargs"
            assert f"{snake}:" in fmt, snake
            assert f'"vehicle/{snake}"' in rec and rec.count(f'"{snake}"') >= 1, f"{snake}: dataset + the resize list"

    def test_an_absent_impulse_is_nan_not_zero(self):
        orch = (REPO / "av_stack" / "orchestrator.py").read_text()
        assert orch.count("if vehicle_state_dict.get('chassisCollisionImpulseMaxNs') is not None else float('nan')") == 2
