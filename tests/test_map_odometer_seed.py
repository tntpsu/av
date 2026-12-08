"""T-START-DISTANCE-ODOMETER-SEED (2026-11-23): the map odometer started from the track YAML's `start_distance` whatever the launcher told the PLAYER.
`start_av_stack.sh --start-distance / --start-t / --start-random` reach Unity only, so the eight I-79 runs of the spawn arm's round 2 (started at 62 m, YAML
10) indexed the map 52 m behind on every frame for 4.5 km and never reached the geometry track-end stop. `trajectory.map_odometer_seed_source:
gt_station_first_frame` replaces the declared start with Unity's first-frame station when the two differ by more than the station resolves."""
from __future__ import annotations

import glob
import json
import logging
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import av_stack.orchestrator as orch
from av_stack.config import load_config
from av_stack.orchestrator import map_odometer_seed_m, plan_view_station_m

logging.disable(logging.WARNING)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "tools" / "debug_visualizer"))
OWNER_CLS = next(c for c in vars(orch).values() if isinstance(c, type) and "_update_track_odometer" in vars(c))
NEW, LEGACY = "gt_station_first_frame", "track_yaml"
CORRIDORS = sorted(glob.glob(str(REPO / "tracks" / "corridors" / "*.yml")))


def _plan_and_3d_lengths(track_yaml: str):
    plan = solid = 0.0
    for seg in yaml.safe_load(open(track_yaml))["segments"]:
        n = abs(float(seg["radius"])) * math.radians(abs(float(seg.get("angle_deg", seg.get("angle", 0.0))))) if seg["type"] == "arc" else float(seg["length"])
        plan += n
        solid += n * math.hypot(1.0, float(seg.get("grade", 0.0) or 0.0))
    return plan, solid


class TestTheRule:
    def test_legacy_keeps_the_declared_start_wherever_the_car_is(self):
        assert map_odometer_seed_m(10.0, 62.0, 4500.0, 1.0, False) == (10.0, "track_yaml")              # the default argument is the legacy mode
        assert map_odometer_seed_m(10.0, 62.0, 4500.0, 1.0, False, LEGACY) == (10.0, "track_yaml")

    def test_a_moved_start_is_seeded_from_the_measurement(self):
        assert map_odometer_seed_m(10.0, 61.96, 4500.0, 1.0, False, NEW) == (61.96, "gt_station")
        assert map_odometer_seed_m(10.0, 3.0, 4500.0, 1.0, False, NEW) == (3.0, "gt_station")           # moved BACK is a move too

    def test_an_unmoved_start_keeps_the_declared_value_exactly(self):
        # the 80 no-flag runs of round 2 read |station − declared| ≤ 4.8e-7 m on frame 0; a nearest-vertex station resolves half a sample at best
        for gt in (10.0, 10.0 + 4.8e-7, 9.6, 10.5):
            assert map_odometer_seed_m(10.0, gt, 4500.0, 1.0, False, NEW) == (10.0, "track_yaml")
        assert map_odometer_seed_m(10.0, 10.51, 4500.0, 1.0, False, NEW)[1] == "gt_station"
        assert map_odometer_seed_m(10.0, 10.9, 4500.0, 2.0, False, NEW) == (10.0, "track_yaml")         # the tolerance is the track's own spacing
        assert map_odometer_seed_m(3.0, 3.2, 300.0, 0.5, True, NEW) == (3.0, "track_yaml") and map_odometer_seed_m(3.0, 3.3, 300.0, 0.5, True, NEW)[1] == "gt_station"

    def test_a_loop_compares_across_its_seam(self):
        assert map_odometer_seed_m(0.2, 299.9, 300.0, 1.0, True, NEW) == (0.2, "track_yaml")            # 0.3 m apart around the seam
        assert map_odometer_seed_m(0.2, 299.9, 300.0, 1.0, False, NEW) == (299.9, "gt_station")         # an open path has no seam

    @pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), -1.0, "x", 4502.0])
    def test_no_usable_station_keeps_the_declared_start(self, bad):
        # absent before the 2026-11-16 player, −1 before Unity's first ground-truth update, never past the end of the path
        assert map_odometer_seed_m(10.0, bad, 4500.0, 1.0, False, NEW) == (10.0, "track_yaml")

    def test_a_track_without_a_length_keeps_the_declared_start(self):
        for total in (None, 0.0, float("nan")):
            assert map_odometer_seed_m(10.0, 62.0, total, 1.0, False, NEW) == (10.0, "track_yaml")


class TestPlanView:
    """Unity's station is the 3-D path length; the map and its odometer are plan-view."""

    def test_a_flat_track_or_no_table_is_unchanged(self):
        assert plan_view_station_m(62.0, None) == 62.0 and plan_view_station_m(62.0, []) == 62.0
        assert plan_view_station_m(62.0, [(60.0, 0.0), (500.0, 0.0)]) == 62.0

    def test_a_grade_shortens_the_station_by_its_own_stretch(self):
        table = [(60.0, 0.0), (1000.0, 0.035), (500.0, -0.05)]
        assert plan_view_station_m(60.0 + 500.0 * math.hypot(1.0, 0.035), table) == pytest.approx(560.0, abs=1e-9)
        assert plan_view_station_m(60.0 + 1000.0 * math.hypot(1.0, 0.035) + 100.0 * math.hypot(1.0, 0.05), table) == pytest.approx(1160.0, abs=1e-9)
        assert 4000.0 - plan_view_station_m(4000.0, [(5000.0, 0.035)]) == pytest.approx(2.45, abs=0.01)       # what an unconverted seed would carry

    def test_an_unreadable_station_stays_unusable(self):
        assert plan_view_station_m(None, [(60.0, 0.0)]) is None and plan_view_station_m(float("nan"), [(60.0, 0.0)]) is None
        assert plan_view_station_m(-1.0, [(60.0, 0.02)]) == -1.0                                              # the seed rule rejects a negative station

    @pytest.mark.parametrize("track", CORRIDORS, ids=[Path(p).stem for p in CORRIDORS])
    def test_the_end_of_unitys_path_is_the_end_of_the_map(self, track):
        """The TrackBuilder twin's 3-D length (`gt_station_replay`) converts to the plan-view length the stack's loader sums — on every graded corridor."""
        from gt_station_replay import replay_for_track
        plan, solid = _plan_and_3d_lengths(track)
        table = [(abs(float(s["radius"])) * math.radians(abs(float(s["angle_deg"]))) if s["type"] == "arc" else float(s["length"]), float(s.get("grade", 0.0) or 0.0))
                 for s in yaml.safe_load(open(track))["segments"]]
        twin = replay_for_track(Path(track)).total
        assert solid - plan > 0.5, "a corridor without grade no longer tests the conversion"
        assert twin == pytest.approx(solid, abs=0.10)                      # the twin sums 3-D chords of the smoothed profile
        assert plan_view_station_m(twin, table) == pytest.approx(plan, abs=0.10)
        assert plan_view_station_m(solid, table) == pytest.approx(plan, abs=1e-6)


def _owner(mode=NEW, *, start=10.0, total=4500.0, loop=False, spacing=1.0, grade_table=None):
    traj = {"map_odometer_lane_offset_correction": True, **({} if mode is None else {"map_odometer_seed_source": mode})}
    o = SimpleNamespace(config={"trajectory": traj}, _reference_entry_track_total_length_m=total, _reference_entry_track_curves=[], _track_loop=loop,
                        _track_odometer_m=start, _track_odometer_unwrapped_m=start, _track_odometer_raw_m=start, _track_odometer_last_pos=None,
                        _map_odometer_update_count=0, _map_odometer_teleport_skip_count=0, _map_segment_lookup_count=0, _map_segment_lookup_success_count=0,
                        _track_sample_spacing_m=spacing, _track_grade_table=grade_table)
    for name in ("_update_track_odometer", "_extract_position", "_map_curvature_at_distance"):
        setattr(o, name, types.MethodType(getattr(OWNER_CLS, name), o))
    return o


def _frame(x, station=None, t=None):
    return {"position": {"x": x, "y": 0.8, "z": 0.0}, "speed": 12.0, "roadFrameLateralOffset": 0.0,
            **({} if station is None else {"gtStationM": station}), **({} if t is None else {"unityTime": t})}


def _stations(o):
    return o._track_odometer_m, o._track_odometer_unwrapped_m, o._track_odometer_raw_m


class TestTheIntegrator:
    """The production `_update_track_odometer`: the seed is decided on its first call and never again."""

    def test_the_first_frame_seeds_all_three_odometers(self):
        o = _owner()
        assert o._update_track_odometer(_frame(0.0, 61.96)) == 61.96 and _stations(o) == (61.96, 61.96, 61.96)
        assert o._map_odometer_seed_record == {"mode": NEW, "source": "gt_station", "seed_m": 61.96, "declared_start_m": 10.0,
                                               "gt_station_first_frame_m": 61.96, "gt_station_plan_view_m": 61.96}

    def test_later_frames_integrate_and_never_reseed(self):
        o = _owner()
        for k in range(200):
            o._update_track_odometer(_frame(0.6 * k, 61.96 if k == 0 else 3000.0, t=0.05 * k))      # a station that jumps later must not move the odometer
        assert _stations(o) == pytest.approx((61.96 + 0.6 * 199,) * 3, abs=1e-9)
        assert o._map_odometer_seed_record["source"] == "gt_station" and o._map_odometer_seed_record["seed_m"] == 61.96

    def test_an_unmoved_start_is_bit_identical_to_the_legacy_integrator(self):
        new, old = _owner(NEW), _owner(LEGACY)
        for k in range(200):
            station = 10.0 + 2.4e-7 + 0.6 * k
            assert new._update_track_odometer(_frame(0.6 * k, station, t=0.05 * k)) == old._update_track_odometer(_frame(0.6 * k, station, t=0.05 * k))
        assert _stations(new) == _stations(old) and new._map_odometer_seed_record["source"] == "track_yaml"

    @pytest.mark.parametrize("mode", [LEGACY, None])
    def test_the_kill_switch_and_an_absent_key_keep_the_declared_start(self, mode):
        o = _owner(mode)
        o._update_track_odometer(_frame(0.0, 61.96))
        assert _stations(o) == (10.0, 10.0, 10.0) and o._map_odometer_seed_record["source"] == "track_yaml"
        assert o._map_odometer_seed_record["mode"] == LEGACY

    @pytest.mark.parametrize("station", [None, -1.0, float("nan")])
    def test_a_first_frame_without_a_station_keeps_the_declared_start(self, station):
        o = _owner()
        o._update_track_odometer(_frame(0.0, station))
        assert _stations(o) == (10.0, 10.0, 10.0)
        json.dumps(o._map_odometer_seed_record, allow_nan=False)                # the record goes into the recording's metadata

    def test_a_graded_track_is_seeded_in_plan_view(self):
        o = _owner(grade_table=[(60.0, 0.0), (4440.0, 0.035)])
        o._update_track_odometer(_frame(0.0, 60.0 + 2000.0 * math.hypot(1.0, 0.035)))
        assert _stations(o) == pytest.approx((2060.0,) * 3, abs=1e-9) and o._map_odometer_seed_record["gt_station_plan_view_m"] == pytest.approx(2060.0)

    def test_a_loop_keeps_the_wrapped_odometer_inside_the_lap(self):
        o = _owner(start=3.0, total=300.0, loop=True)
        o._update_track_odometer(_frame(0.0, 250.0))
        assert _stations(o) == (250.0, 250.0, 250.0)
        for k in range(1, 101):
            o._update_track_odometer(_frame(0.6 * k, t=0.05 * k))
        assert o._track_odometer_m == pytest.approx(10.0) and o._track_odometer_unwrapped_m == pytest.approx(310.0)


class TestTheRunEnds:
    """Round 2's failure, on the production stack: an I-79 section started at 62 m must reach the geometry track-end stop."""

    @staticmethod
    def _drive(mode: str):
        from av_stack.orchestrator import AVStack
        track = next(p for p in CORRIDORS if "km3_" in p)
        # This renderless integrator fixture supplies GT positions, not camera/native clocks.
        st = AVStack(config_path="config/exp_ab_lane_reference_lane_model.yaml", bridge_url="http://127.0.0.1:9", record_data=False, track_yaml_path=track)
        st.config.setdefault("trajectory", {})["map_odometer_seed_source"] = mode
        total = float(st._reference_entry_track_total_length_m)
        x, t, reason = 0.0, 0.0, None
        while reason is None and x < total - 62.0:                               # the car drives from 62 m to the end of the path, no further
            st._update_track_odometer({"position": {"x": x, "y": 0.8, "z": 0.0}, "unityTime": t, "speed": 30.0, "roadFrameLateralOffset": 0.0,
                                       "gtStationM": 62.0 + x, "groundTruthLookaheadDistance": 16.0})
            reason = st._track_end_reached()
            x += 1.5; t += 0.05
        return st, reason, total

    def test_the_stop_fires_on_a_moved_start_and_did_not_on_the_legacy_seed(self):
        st, reason, total = self._drive(NEW)
        assert reason == "track_end_open_path" and st._map_odometer_seed_record["source"] == "gt_station"
        assert 16.0 < total - st._track_odometer_unwrapped_m < 16.0 + 6.0        # stopped a lookahead and a frame or two before the end
        legacy, reason_legacy, _ = self._drive(LEGACY)
        assert reason_legacy is None                                             # the car is at the end of the road and the stack does not know
        assert total - legacy._track_odometer_unwrapped_m == pytest.approx(52.0, abs=1.6)

    def test_the_loader_keeps_the_grade_of_every_segment(self):
        st, _, total = self._drive(LEGACY)
        plan, solid = _plan_and_3d_lengths(next(p for p in CORRIDORS if "km3_" in p))
        assert sum(n for n, _ in st._track_grade_table) == pytest.approx(total) and total == pytest.approx(plan)
        assert plan_view_station_m(solid, st._track_grade_table) == pytest.approx(plan, abs=1e-6)


class TestTheSwitch:
    def test_the_base_config_and_its_kill_switch(self):
        assert load_config(None)["trajectory"]["map_odometer_seed_source"] == NEW
        assert yaml.safe_load(open(REPO / "config" / "exp_ab_map_odometer_seed_track_yaml.yaml")) == {"trajectory": {"map_odometer_seed_source": LEGACY}}

    def test_the_arm_is_in_the_recording(self, tmp_path):
        import h5py
        from data.recorder import DataRecorder
        from tools.debug_visualizer.backend import invariant_lint as il
        for cfg, want in (({"mpc": {}, "map_odometer_seed_source": NEW}, NEW), ({"mpc": {}}, LEGACY)):
            rec = DataRecorder(str(tmp_path), recording_name=f"seed_{want}")
            rec.write_runtime_config_snapshot({"trajectory": cfg, "control": {}, "acc": {}}, None)
            rec.close()
            with h5py.File(rec.output_file, "r") as f:
                assert json.loads(f["meta/runtime_config_json"][0])["trajectory"]["map_odometer_seed_source"] == want
        assert "trajectory.map_odometer_seed_source" in il.ARM_KEYS


class TestTheLintNamesTheSeed:
    """`map_odometer_vs_gt` FAILed all eight stage-B runs and blamed the integrator. An offset that is whole on the first moving frame is the seed's."""

    @staticmethod
    def _finding(tmp_path, offset_m):
        import h5py
        from backend import invariant_lint as il
        t = np.arange(600) * 0.05
        gt = 62.0 + 12.0 * t
        with h5py.File(tmp_path / "seed.h5", "w") as f:
            f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": "s_loop"}})
            f.create_dataset("meta/runtime_config_json", (1,), dtype=h5py.string_dtype(),
                             data=[json.dumps({"trajectory": {"map_odometer_lane_offset_correction": True}})])
            for key, data in (("vehicle/unity_time", t), ("vehicle/speed", np.full(len(t), 12.0)), ("vehicle/gt_station_m", gt),
                              ("control/velocity_profile_station_m", gt + offset_m), ("control/curvature_map_abs", np.zeros(len(t))),
                              ("ground_truth/path_curvature", np.zeros(len(t)))):
                f.create_dataset(key, data=np.asarray(data, dtype=np.float64))
        with h5py.File(tmp_path / "seed.h5", "r") as f:
            return il.check_map_odometer_vs_gt(f)

    def test_an_offset_whole_on_the_first_frame_is_the_seed(self, tmp_path):
        r = self._finding(tmp_path, np.full(600, -52.0))
        assert r["severity"] == "FAIL" and "SEED is the writer" in r["detail"] and "-52.0 m on the first moving frame" in r["detail"]
        assert r["value"]["direct"]["first_m"] == pytest.approx(-52.0) and r["value"]["direct"]["drift_m"] == pytest.approx(0.0, abs=0.01)

    def test_an_offset_that_grows_is_not_the_seed(self, tmp_path):
        r = self._finding(tmp_path, np.linspace(0.0, -6.0, 600))
        assert r["severity"] == "FAIL" and "SEED" not in r["detail"] and r["value"]["direct"]["drift_m"] == pytest.approx(-6.0, abs=0.01)

    def test_a_seeded_run_says_nothing(self, tmp_path):
        r = self._finding(tmp_path, np.full(600, 0.03))
        assert r["severity"] == "PASS" and "SEED" not in r["detail"]


class TestAMovedStartIsAnExperiment:
    """2026-11-25: a `--start-distance` / `--start-t` / `--start-random` launch drives different road from the scenario's own start, and nothing in the
    recording said so — a freshest-per-track picker would take it as the track's sample. The launcher hands the option to the stack as well as the
    player; the snapshot names the source when the launch MOVES the start, and `experiment_arm` rejects the recording. Named by launch intent, not by
    the measured seed: a rolling start reads a metre past an unmoved start on its first frame (all eleven rolling runs of 11-25: declared 10, seed 11)."""

    @staticmethod
    def _yaml(tmp_path, name, **keys):
        p = tmp_path / f"{name}.yml"
        p.write_text(yaml.safe_dump({"name": name, "segments": [{"type": "straight", "length": 100.0}], **keys}))
        return str(p)

    def test_only_a_launch_that_moves_the_start_is_named(self, tmp_path):
        src = orch.resolve_start_position_source
        at_10, undeclared, by_t = self._yaml(tmp_path, "at_10", start_distance=10.0), self._yaml(tmp_path, "undeclared"), self._yaml(tmp_path, "by_t", start_t=0.25)
        for nothing in (None, {}, {"distance": None, "t": None, "random": None}, {"random": "false"}, "62"):
            assert src(at_10, nothing) == "track_yaml", nothing
        assert src(at_10, {"distance": 62.0}) == "launch_option"
        assert src(at_10, {"distance": 10.0}) == "track_yaml"                      # says what the file says: nothing moved
        assert src(at_10, {"t": 0.0}) == "launch_option"                           # the file declares a distance; t = 0 is 10 m behind it
        assert src(at_10, {"random": "true"}) == "launch_option" and src(at_10, {"random": "True", "distance": 10.0}) == "launch_option"
        assert src(undeclared, {"distance": 0.0}) == "track_yaml" and src(undeclared, {"distance": 5.0}) == "launch_option"
        assert src(by_t, {"t": 0.25}) == "track_yaml" and src(by_t, {"t": 0.5}) == "launch_option" and src(by_t, {"distance": 30.0}) == "launch_option"
        assert src(None, {"distance": 62.0}) == "launch_option" and src(None, {"distance": 0.0}) == "track_yaml"
        for unusable in ("far", float("nan"), float("inf")):
            assert src(at_10, {"distance": unusable, "t": unusable}) == "track_yaml", unusable

    def test_the_snapshot_names_it_and_the_recording_is_an_experiment(self, tmp_path):
        from backend import invariant_lint as il
        stack = orch.AVStack.__new__(orch.AVStack)
        path = self._yaml(tmp_path, "at_10", start_distance=10.0)
        stack._start_position_option = {"distance": 62.0, "t": None, "random": None}
        track = stack._track_snapshot_dict(path)
        assert track["start_position_source"] == "launch_option" and il.experiment_arm({"track": track}) == il.EXPERIMENT_START_POSITION
        stack._start_position_option = {"distance": 10.0, "t": None, "random": None}
        track = stack._track_snapshot_dict(path)
        assert "start_position_source" not in track and il.experiment_arm({"track": track}) is None
        del stack._start_position_option                                           # a stack built without the option
        assert "start_position_source" not in stack._track_snapshot_dict(path)

    def test_road_height_and_world_pose_do_not_change_the_declared_route_station(self, tmp_path):
        path=self._yaml(tmp_path,'placed_road',start_distance=300.,start_x=17.,start_y=2.,start_z=-25.,start_heading_deg=37.)
        assert orch.resolve_start_position_source(path,{'distance':300.})=='track_yaml'
        assert orch.resolve_start_position_source(path,{'distance':301.})=='launch_option'

    def test_no_track_file_declares_a_start_the_resolver_cannot_read(self):
        """The rule compares the launch against `start_distance` / `start_t`. A track file that placed its start by another key would make every
        `--start-distance` on it read as a move (or none) without anyone noticing."""
        for path in sorted(glob.glob(str(REPO / "tracks" / "**" / "*.yml"), recursive=True)):
            cfg = yaml.safe_load(open(path)) or {}
            other = {k for k in cfg if k.startswith("start_")} - {"start_distance", "start_t", "start_x", "start_y", "start_z", "start_heading_deg"}
            assert not other, (path, other)
            assert orch.resolve_start_position_source(path, {"distance": cfg.get("start_distance"), "t": cfg.get("start_t")}) == "track_yaml", path

    def test_the_launcher_tells_the_stack_as_well_as_the_player(self):
        sh, py = (REPO / "start_av_stack.sh").read_text(), (REPO / "av_stack" / "orchestrator.py").read_text()
        for opt, var in (("--start-t", "START_T"), ("--start-distance", "START_DISTANCE"), ("--start-random", "START_RANDOM")):
            assert f'UNITY_PLAYER_ARGS+=("{opt}" "${var}")' in sh and f'PASSTHROUGH_ARGS+=("{opt}" "${var}")' in sh, opt
            assert sh.index(f'PASSTHROUGH_ARGS+=("{opt}"') < sh.index('"${PASSTHROUGH_ARGS[@]}" 2>&1 | tee'), "handed over before the stack is launched"
            assert f"parser.add_argument('{opt}'," in py, opt
        assert 'start_position_option={"distance": args.start_distance, "t": args.start_t, "random": args.start_random},' in py
        assert "start_override:start_position" in (REPO / "docs" / "SCRIPT_RUNBOOK.md").read_text()
        assert "track.start_position_source" in (REPO / "tools" / "nightly" / "sweep" / "PROMPT.md").read_text(), "the sweep's verbatim picker names the key"
