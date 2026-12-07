"""T-ODOMETER-TELEPORT-GUARD-HITCH (2026-11-20 found, 2026-11-21 armed): the map odometer skipped every position step > 5 m as a teleport, so a
Unity hitch at speed (0.52 s at 12 m/s = a 6.2 m step) dropped distance from the station every map lookup indexes — I-79 `20261120_150214`
odometer − GT −7.4 m. The `kinematic` bound is what the car can have driven since the last update."""
from __future__ import annotations

import glob
import logging

import pytest
import yaml

from av_stack.config import load_config
from av_stack.orchestrator import MAP_ODOMETER_TELEPORT_CAP_M, map_odometer_teleport_bound_m

logging.disable(logging.WARNING)


class TestTheBound:
    def test_legacy_is_five_metres_whatever_the_frame(self):
        assert map_odometer_teleport_bound_m(12.0, 0.52) == 5.0 and map_odometer_teleport_bound_m(30.0, 1.0, "fixed_5m") == 5.0

    def test_kinematic_is_the_legacy_bound_on_every_normal_frame(self):
        for v, dt in ((12.0, 0.05), (12.0, 0.07), (15.0, 0.07), (12.0, 0.22)):
            assert map_odometer_teleport_bound_m(v, dt, "kinematic") == 5.0

    def test_kinematic_accepts_a_hitch_and_still_rejects_a_reset(self):
        assert map_odometer_teleport_bound_m(12.0, 0.52, "kinematic") == pytest.approx(1.5 * 12.0 * 0.52 + 1.0)      # 10.36 m > the 6.2 m step
        assert map_odometer_teleport_bound_m(12.0, 60.0, "kinematic") == MAP_ODOMETER_TELEPORT_CAP_M == 50.0
        for bad in ((None, 0.5), (12.0, None), (12.0, -1.0), (float("nan"), 0.5)):
            assert map_odometer_teleport_bound_m(*bad, "kinematic") == 5.0

    def test_the_switch(self):
        assert load_config(None)["trajectory"]["map_odometer_teleport_bound"] == "kinematic"         # PROMOTED 2026-11-21
        assert yaml.safe_load(open("config/exp_ab_odometer_teleport_fixed.yaml")) == {"trajectory": {"map_odometer_teleport_bound": "fixed_5m"}}
        assert yaml.safe_load(open("config/exp_ab_odometer_teleport_kinematic.yaml")) == {"trajectory": {"map_odometer_teleport_bound": "kinematic"}}


class TestTheIntegrator:
    """The production `_update_track_odometer` on a corridor map (its first 60 m are a level straight): 12 m/s with one 0.52 s hitch."""

    @staticmethod
    def _drive(mode: str) -> float:
        from av_stack.orchestrator import AVStack
        p = sorted(glob.glob("tracks/corridors/*.yml"))[0]
        # This renderless integrator fixture supplies GT positions, not camera/native clocks.
        st = AVStack(config_path="config/exp_ab_lane_reference_lane_model.yaml", bridge_url="http://127.0.0.1:9", record_data=False, track_yaml_path=p)
        st.config.setdefault("trajectory", {})["map_odometer_teleport_bound"] = mode
        t, x = 0.0, 0.0
        start = float(st._track_odometer_m)                                   # the spawn station (the YAML's start_distance)
        for k in range(60):
            dt = 0.52 if k == 30 else 0.05
            t += dt; x += 12.0 * dt
            st._update_track_odometer({"position": {"x": x, "y": 0.8, "z": 0.0}, "unityTime": t, "speed": 12.0, "roadFrameLateralOffset": 0.0})
        return float(st._track_odometer_m) - start, x

    def test_legacy_drops_the_hitch_and_kinematic_keeps_it(self):
        legacy, x = self._drive("fixed_5m")
        kin, _ = self._drive("kinematic")
        first = 12.0 * 0.05
        assert kin == pytest.approx(x - first, abs=1e-6)                       # every step after the first position counted
        assert legacy == pytest.approx(x - first - 12.0 * 0.52, abs=1e-6)      # the 6.24 m step dropped


def test_the_arm_is_in_the_recording(tmp_path):
    import h5py, json
    from data.recorder import DataRecorder
    from tools.debug_visualizer.backend import invariant_lint as il
    rec = DataRecorder(str(tmp_path), recording_name="odo_snapshot")
    rec.write_runtime_config_snapshot({"trajectory": {"mpc": {}, "map_odometer_teleport_bound": "kinematic"}, "control": {}, "acc": {}}, None)
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        assert json.loads(f["meta/runtime_config_json"][0])["trajectory"]["map_odometer_teleport_bound"] == "kinematic"
    assert "trajectory.map_odometer_teleport_bound" in il.ARM_KEYS
