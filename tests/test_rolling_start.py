"""T-CAP-ROLLING-START. Python side (2026-11-19): a scenario that starts the ego at speed (track YAML `ego_initial_speed_mps`) starts the longitudinal
speed filter from its first measurement. From 0.0 the filter reads (1 − speed_smoothing)·v on frame 0 — 10.5 m/s at 15 — and the loop answers a 4.5 m/s
under-speed that does not exist. Harness first: the production controller alone, no Unity.

Unity side (2026-11-25): the velocity is not written at spawn — the player sits parked through the ~29 s model load, and a car spawned at 12 m/s would
coast ~350 m with nobody steering. The stack asks for the start once it is ready to steer (`AVStack._request_rolling_start`: every command carries
`rolling_start_speed_mps`), Unity applies it once (`CarController.StartRolling`) and reports the applied speed on every frame
(`vehicle/ego_initial_speed_mps`). `--ego-initial-speed` replaces the scenario's value for one run and marks the recording as an experiment.
No track declares the key: standing starts are untouched (the flag defaults off, the snapshot key is absent, the arm reads 0). The lint
(`rolling_start_speed`) is tested in tests/test_philviz_invariant_lint.py and the recorder round trip in tests/test_recorder_two_writer_fields.py."""
from __future__ import annotations

import copy
import glob
import logging
from pathlib import Path

import pytest
import yaml

from av_stack.config import load_config
from av_stack.orchestrator import AVStack, resolve_ego_initial_speed, track_ego_initial_speed_mps
from bridge.client import UnityBridgeClient
from control.pid_controller import VehicleController

logging.disable(logging.WARNING)

REPO = Path(__file__).resolve().parents[1]
CS = REPO / "unity" / "AVSimulation" / "Assets" / "Scripts"


def _longitudinal(seed: bool):
    cfg = copy.deepcopy(load_config(None))
    lc = VehicleController(full_config=cfg).longitudinal_controller
    lc.speed_smoothing_alpha = float(cfg["control"]["longitudinal"]["speed_smoothing"])   # what the orchestrator passes (0.3)
    lc.max_speed = 17.0
    lc.seed_speed_filter_on_first_frame = seed
    return lc


def _hold(lc, v: float, n: int = 12):
    rows = []
    for _ in range(n):
        th, br = lc.compute_control(current_speed=v, reference_velocity=v, dt=0.05, reference_accel=0.0)
        rows.append((float(th), float(br), float(lc.last_speed)))
    return rows


class TestSpeedFilterSeed:
    def test_unseeded_filter_reads_a_rolling_start_as_under_speed(self):
        """The mechanism, kept on record: frame 0 smoothed = 0.7·15, a throttle pulse while the filter catches up."""
        rows = _hold(_longitudinal(seed=False), 15.0)
        assert rows[0][2] == pytest.approx(10.5)
        assert max(r[0] for r in rows[:5]) > 0.03

    def test_seeded_filter_starts_at_the_measurement_and_holds_like_a_warm_controller(self):
        warm = _longitudinal(seed=False)
        _hold(warm, 15.0, n=200)
        th_w, br_w, _ = _hold(warm, 15.0, n=1)[0]
        rows = _hold(_longitudinal(seed=True), 15.0)
        assert all(r[2] == pytest.approx(15.0) for r in rows)
        assert all(r[0] == pytest.approx(th_w, abs=1e-9) and r[1] == pytest.approx(br_w, abs=1e-9) for r in rows)

    def test_seed_fires_once_then_the_filter_runs(self):
        lc = _longitudinal(seed=True)
        _hold(lc, 15.0, n=1)
        assert lc.seed_speed_filter_on_first_frame is False
        lc.compute_control(current_speed=16.0, reference_velocity=16.0, dt=0.05, reference_accel=0.0)
        a = lc.speed_smoothing_alpha
        assert lc.last_speed == pytest.approx(a * 15.0 + (1 - a) * 16.0)

    def test_standing_start_is_untouched(self):
        assert VehicleController(full_config=copy.deepcopy(load_config(None))).longitudinal_controller.seed_speed_filter_on_first_frame is False
        assert _hold(_longitudinal(seed=False), 0.0) == _hold(_longitudinal(seed=True), 0.0)


class TestScenarioKey:
    def test_the_key_is_read_from_the_track_yaml(self, tmp_path):
        p = tmp_path / "t.yml"
        for text, want in (("ego_initial_speed_mps: 15.0\n", 15.0), ("name: x\n", 0.0), ("ego_initial_speed_mps: -3\n", 0.0),
                           ("ego_initial_speed_mps: .nan\n", 0.0), ("ego_initial_speed_mps: fast\n", 0.0)):
            p.write_text(text)
            assert track_ego_initial_speed_mps(str(p)) == want, text
        assert track_ego_initial_speed_mps(None) == 0.0
        assert track_ego_initial_speed_mps(str(tmp_path / "missing.yml")) == 0.0

    def test_no_track_declares_a_rolling_start(self):
        """The player can apply one since 2026-11-25. Declaring it in a scenario file changes what every nightly measures on that scenario — a
        decision for the scenario's owner, taken with its gate; until then a rolling start is the launch option's A/B arm only."""
        files = glob.glob("tracks/*.yml") + glob.glob("tracks/scenarios/*.yml")
        assert files and all(track_ego_initial_speed_mps(f) == 0.0 for f in files)

    def test_snapshot_carries_the_arm_only_for_a_rolling_start(self, tmp_path):
        base = yaml.safe_load(open("tracks/highway_3lane.yml"))
        stack = AVStack.__new__(AVStack)
        p = tmp_path / "highway_3lane.yml"
        p.write_text(yaml.safe_dump(base))
        assert "ego_initial_speed_mps" not in stack._track_snapshot_dict(str(p))
        base["ego_initial_speed_mps"] = 15.0
        p.write_text(yaml.safe_dump(base))
        assert stack._track_snapshot_dict(str(p))["ego_initial_speed_mps"] == 15.0


class TestLaunchOption:
    """`--ego-initial-speed` replaces the scenario's start speed for one run. The scenario file is where a scenario's configuration lives, so a
    value that CHANGES it is recorded as such — the recording is an experiment arm, never the track's nightly sample."""

    def _yaml(self, tmp_path, v0=None):
        base = yaml.safe_load(open("tracks/highway_3lane.yml"))
        if v0 is not None:
            base["ego_initial_speed_mps"] = v0
        p = tmp_path / "highway_3lane.yml"
        p.write_text(yaml.safe_dump(base))
        return str(p)

    def test_the_option_wins_and_is_named_only_when_it_changes_the_scenario(self, tmp_path):
        standing, rolling = self._yaml(tmp_path), None
        assert resolve_ego_initial_speed(standing, None) == (0.0, "track_yaml")
        assert resolve_ego_initial_speed(standing, 12.0) == (12.0, "launch_option")
        assert resolve_ego_initial_speed(standing, 0.0) == (0.0, "track_yaml")              # says what the file says: not an arm
        rolling = self._yaml(tmp_path, 15.0)
        assert resolve_ego_initial_speed(rolling, None) == (15.0, "track_yaml")
        assert resolve_ego_initial_speed(rolling, 15.0) == (15.0, "track_yaml")
        assert resolve_ego_initial_speed(rolling, 0.0) == (0.0, "launch_option")            # the standing arm of a rolling scenario
        assert resolve_ego_initial_speed(None, 12.0) == (12.0, "launch_option")

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), -3.0, "fast"])
    def test_an_unusable_option_is_a_standing_start_or_the_file(self, tmp_path, bad):
        v, _ = resolve_ego_initial_speed(self._yaml(tmp_path), bad)
        assert v == 0.0

    def test_the_snapshot_records_the_effective_start_and_its_source(self, tmp_path):
        stack = AVStack.__new__(AVStack)
        stack._ego_initial_speed_option = 12.0
        track = stack._track_snapshot_dict(self._yaml(tmp_path))
        assert track["ego_initial_speed_mps"] == 12.0 and track["ego_initial_speed_source"] == "launch_option"
        assert track["yaml"] == "highway_3lane.yml" and track["lanes"] == 3 and track["lane_change_permitted"] is True   # the layout keys are still written
        stack._ego_initial_speed_option = 0.0
        track = stack._track_snapshot_dict(self._yaml(tmp_path, 15.0))
        assert "ego_initial_speed_mps" not in track and track["ego_initial_speed_source"] == "launch_option"
        stack._ego_initial_speed_option = None
        assert "ego_initial_speed_source" not in stack._track_snapshot_dict(self._yaml(tmp_path, 15.0))

    def test_an_override_without_a_track_file_is_still_declared(self):
        stack = AVStack.__new__(AVStack)
        stack._ego_initial_speed_option = 12.0
        assert stack._track_snapshot_dict(None) == {"yaml": None, "ego_initial_speed_mps": 12.0, "ego_initial_speed_source": "launch_option"}

    def test_the_option_reaches_the_stack_from_the_command_line(self):
        orch = (REPO / "av_stack" / "orchestrator.py").read_text()
        assert "parser.add_argument('--ego-initial-speed', type=float, default=None," in orch
        assert "ego_initial_speed_mps=args.ego_initial_speed," in orch
        assert "resolve_ego_initial_speed(track_yaml_path, ego_initial_speed_mps)" in orch, "the filter seed and the handshake read the EFFECTIVE start"
        assert "--ego-initial-speed" in (REPO / "start_av_stack.sh").read_text() and "--ego-initial-speed" in (REPO / "docs" / "SCRIPT_RUNBOOK.md").read_text()


class _Bridge:
    """The two calls the handshake makes. Unity answers a command carrying the request on the `after`-th state poll (None = never)."""

    def __init__(self, after=2, lose_first_state=False):
        self.rolling_start_speed_mps = 0.0
        self.sent, self.polls, self.after, self.lose_first_state = [], 0, after, lose_first_state
        self._kicked = 0.0

    def set_control_command(self, **kw):
        self.sent.append({**kw, "rolling_start_speed_mps": self.rolling_start_speed_mps})

    def get_latest_vehicle_state(self):
        self.polls += 1
        if self.lose_first_state and self.polls == 1:
            return None
        if self.after is not None and self.polls >= self.after and self.sent and self.sent[0]["rolling_start_speed_mps"] > 0.0:
            self._kicked = self.sent[0]["rolling_start_speed_mps"]
        return {"speed": self._kicked, "egoInitialSpeedMps": self._kicked}


class TestStartHandshake:
    def _stack(self, v0, **kw):
        stack = AVStack.__new__(AVStack)
        stack.bridge, stack._track_ego_initial_speed_mps = _Bridge(**kw), v0
        return stack

    def test_a_standing_start_sends_nothing(self):
        stack = self._stack(0.0)
        assert stack._request_rolling_start(poll_s=0.0) == 0.0
        assert stack.bridge.sent == [] and stack.bridge.polls == 0 and stack.bridge.rolling_start_speed_mps == 0.0

    def test_the_request_is_a_neutral_command_and_the_answer_is_unitys(self):
        stack = self._stack(12.0, after=3, lose_first_state=True)
        assert stack._request_rolling_start(poll_s=0.0) == 12.0
        assert stack.bridge.sent[0]["trace_context"] == {"schema": "control_source_v1", "writer": "rolling_start"}
        assert [{k:v for k,v in c.items() if k != "trace_context"} for c in stack.bridge.sent] == [{"steering": 0.0, "throttle": 0.0, "brake": 0.0, "target_lane_index": -1, "rolling_start_speed_mps": 12.0}]
        assert stack.bridge.polls == 3
        assert stack.bridge.rolling_start_speed_mps == 12.0, "held: every later command repeats the request, Unity applies it once"

    def test_a_player_that_never_answers_is_a_standing_start_with_the_request_withdrawn(self):
        stack = self._stack(12.0, after=None)
        assert stack._request_rolling_start(timeout_s=0.05, poll_s=0.0) is None
        assert stack.bridge.rolling_start_speed_mps == 0.0
        assert [c["rolling_start_speed_mps"] for c in stack.bridge.sent] == [12.0, 0.0], "the withdrawal is sent, not only held"

    def test_a_stack_built_without_the_attribute_starts_standing(self):
        stack = AVStack.__new__(AVStack)
        stack.bridge = _Bridge()
        assert stack._request_rolling_start(poll_s=0.0) == 0.0 and stack.bridge.sent == []

    def test_the_handshake_runs_once_before_the_loop(self):
        orch = (REPO / "av_stack" / "orchestrator.py").read_text()
        import inspect
        run = inspect.getsource(AVStack.run)
        assert run.count("self._request_rolling_start()") == 1
        assert run.index("self._wait_for_first_frame(") < run.index("self._request_rolling_start()") < run.index("self.running = True")


class TestCommandCarriesTheRequest:
    """Both steering writers and every neutral / emergency command go through one builder: the request is injected there, not at a call site."""

    def test_every_built_command_carries_the_held_request(self):
        client = UnityBridgeClient("http://localhost:8000")
        assert client._build_control_command(steering=0.1, throttle=0.2, brake=0.0)["rolling_start_speed_mps"] == 0.0
        client.rolling_start_speed_mps = 12.0
        for kw in (dict(steering=0.0, throttle=0.0, brake=0.0), dict(steering=0.1, throttle=0.4, brake=0.0), dict(steering=0.0, throttle=0.0, brake=1.0)):
            assert client._build_control_command(**kw)["rolling_start_speed_mps"] == 12.0

    def test_the_bridge_model_keeps_the_field(self):
        bridge = (REPO / "bridge" / "server.py").read_text()
        cmd = bridge[bridge.index("class ControlCommand(BaseModel)"):]
        assert "    rolling_start_speed_mps: float = 0.0" in cmd[:cmd.index("\n\n\n")], "pydantic drops a field the model does not declare"
        assert (REPO / "bridge" / "client.py").read_text().count('"rolling_start_speed_mps":') == 1


class TestUnitySourcePins:
    car = (CS / "CarController.cs").read_text()
    bridge = (CS / "AVBridge.cs").read_text()

    def _start_rolling(self) -> str:
        body = self.car[self.car.index("public bool StartRolling(float speedMps)"):]
        return body[:body.index("\n    }")]

    def test_the_start_sets_body_and_wheel_speed_and_releases_the_brake_together(self):
        body = self._start_rolling()
        assert "rb.linearVelocity = transform.forward * speedMps;" in body and "rb.angularVelocity = Vector3.zero;" in body
        # a wheel at rest under a moving body is a full-slip transient: v / r, in the deg/s the WheelCollider takes
        assert "float wheelDegPerS = speedMps / Mathf.Max(wheelRadius, 0.01f) * Mathf.Rad2Deg;" in body and "wheel.rotationSpeed = wheelDegPerS;" in body
        assert "wheel.brakeTorque = 0f;" in body and "parkingBrakeHeld = false;" in body
        assert body.index("rb.linearVelocity") < body.index("parkingBrakeHeld = false;")

    def test_nothing_writes_a_velocity_at_spawn(self):
        """The parked window is ~29 s. The only writer of a start velocity is the command handler's one-shot."""
        assert self.car.count("StartRolling(") == 1 and self.bridge.count("carController.StartRolling(") == 1
        assert "StartRolling(" not in (CS / "GroundTruthReporter.cs").read_text() and "StartRolling(" not in (CS / "TrackLoader.cs").read_text()

    def test_the_kick_is_one_shot_and_shares_the_drive_start_with_the_standing_release(self):
        kick = self.bridge.index("if (driveStartTime < 0f && command.rolling_start_speed_mps > 0f && carController != null")
        standing = self.bridge.index("if (driveStartTime < 0f && !command.feedback_deadline_enabled && command.throttle > 0.05f)")
        assert kick < standing, "the rolling kick is tested first: a command with both starts the drive rolling"
        block = self.bridge[kick:standing]
        assert "&& carController.StartRolling(command.rolling_start_speed_mps))" in block
        assert "driveStartTime = Time.time;" in block, "one-shot, and the traffic actors start with the ego"
        assert self.bridge.count("rollingStartAppliedMps = command.rolling_start_speed_mps;") == 1 and "rollingStartAppliedMps = command.rolling_start_speed_mps;" in block
        release = self.bridge[standing:].split("}", 1)[0]
        assert release.index("driveStartTime = Time.time;") < release.index("carController.parkingBrakeHeld = false;")

    def test_camera_standing_start_requires_matching_actuator_input_before_traffic_starts(self):
        late = self.bridge[self.bridge.index("void LateUpdate()"):self.bridge.index("private void StartTrafficWhenDriving()")]
        assert "driveStartTime >= 0f" in late and "!lastControlCommand.feedback_deadline_enabled" in late
        release = late.index("!carController.TryReleaseCameraParkingBrake(lastControlCommand.trace_session, lastControlCommand.trace_seq)")
        assert release < late.index("return;") < late.index("driveStartTime = Time.time;") < late.index("StartTrafficWhenDriving();")
        body = self.car[self.car.index("public bool TryReleaseCameraParkingBrake("):]
        body = body[:body.index("\n    }")]
        assert "throttleInput <= 0.05f || brakeInput != 0f" in body
        check = body.index("!commandTrace.HasCameraLaunchInput(session, seq, Time.fixedTimeAsDouble + Time.fixedDeltaTime)")
        assert check < body.index("return false;") < body.index("parkingBrakeHeld = false;") < body.index("return true;")

    def test_the_reported_arm_is_the_applied_speed_not_the_request(self):
        assert "currentState.egoInitialSpeedMps = rollingStartAppliedMps;" in self.bridge
        assert "private float rollingStartAppliedMps = 0f;" in self.bridge
        assert "public float egoInitialSpeedMps = 0.0f;" in self.car
        assert "public float rolling_start_speed_mps = 0.0f;" in self.bridge

    def test_the_track_loader_knows_the_key(self):
        assert 'line.StartsWith("ego_initial_speed_mps:") ||' in (CS / "TrackLoader.cs").read_text()


class TestPythonChain:
    """The applied speed at every hop: a field dropped at one of them is recorded as 0 on every frame — a standing start, silently."""

    def test_bridge_orchestrator_format_and_recorder_carry_the_arm(self):
        bridge = (REPO / "bridge" / "server.py").read_text()
        orch = (REPO / "av_stack" / "orchestrator.py").read_text()
        fmt = (REPO / "data" / "formats" / "data_format.py").read_text()
        rec = (REPO / "data" / "recorder.py").read_text()
        assert "egoInitialSpeedMps: Optional[float] = None" in bridge
        assert orch.count("vehicle_state_dict.get('egoInitialSpeedMps')") == 2, "the state dict AND the VehicleState kwargs"
        assert orch.count("'ego_initial_speed_mps': float(") == 1 and orch.count("ego_initial_speed_mps=float(") == 1
        assert "ego_initial_speed_mps: float = 0.0" in fmt
        assert rec.count('"vehicle/ego_initial_speed_mps"') == 2 and rec.count('"ego_initial_speed_mps"') == 1, "create + write, and the resize list"
