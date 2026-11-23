"""T-SLOOP-OPEN-TRACK-END (2026-11-18): the run ends before the ground truth runs off the end of a track whose path does not close.

Every track YAML declares `loop: true`, and the stack believed it. Unity decides closure from the geometry (`TrackPath.IsClosed`: the last sample within half
a sample spacing of the first), and five base tracks do not close. On those the stack stopped only once three lookahead ground-truth lane lines read beyond
20 m — a race: s_loop's extrapolated lines read 15.9–18.3 m, and at 0.12 g one run in ten reached the path's end first (at-car cross-track 0.000 → −3.574 m at
452.2 m of 452.0, emergency stop). `safety.track_end_stop_mode: geometry` stops on the stack's own odometer while every ground-truth field still measures the
road; `legacy_gt_corrupt` is the old rule."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import yaml

import av_stack.orchestrator as orch
from av_stack.track_geometry import TRACK_END_ODOMETER_TOLERANCE_M, open_track_stop_station_m, track_path_closure

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "debug_visualizer"))
from backend import invariant_lint as il  # noqa: E402

OWNER_CLS = next(c for c in vars(orch).values() if isinstance(c, type) and "_track_end_reached" in vars(c))
CLOSED_TRACKS = {"autobahn_30", "circle", "mixed_radius", "oval", "sweeping_highway"}
OPEN_TRACKS = {"hairpin_15", "highway_3lane", "highway_65", "hill_highway", "s_loop"}
# T-TRACK-LOOP-FLAG (2026-11-19): open tracks whose YAML still says `loop: true` (no Unity pairs yet). This set only shrinks: a track leaves it with its A/B.
OPEN_TRACKS_STILL_SAYING_LOOP = {"hairpin_15", "highway_3lane", "highway_65"}
ASLEEP_DT, AWAKE_DT = (0.036, 0.070), (0.050,)      # the two cadence regimes' loop periods


def _closure(track: str):
    return track_path_closure(yaml.safe_load(open(REPO / "tracks" / f"{track}.yml")))


def _fake(total: float, *, closed, loop: bool = True, mode: str | None = "geometry", lookahead: float = 6.0, spacing: float = 1.0, odo: float = 0.0):
    return SimpleNamespace(_reference_entry_track_total_length_m=total, _track_loop_verified=False, _track_loop=loop, _track_odometer_unwrapped_m=odo,
                           safety_config={} if mode is None else {"track_end_stop_mode": mode}, _track_path_closed=closed, _track_sample_spacing_m=spacing,
                           _track_odometer_last_deltas_m=(0.0, 0.0), _gt_lookahead_distance_m=lookahead, _gt_boundary_corrupt_streak=0)


def _drive(fake, speed_mps: float, dts, accel_mps2: float = 0.0, limit_m: float = 80.0):
    """The run loop's order: check, then take one camera frame (the odometer advances by v·dt). Returns (reason, the stations of the frames taken)."""
    v, stations, start = speed_mps, [fake._track_odometer_unwrapped_m], fake._track_odometer_unwrapped_m
    for i in range(100000):
        reason = OWNER_CLS._track_end_reached(fake)
        if reason or stations[-1] - start > limit_m:
            return reason, stations
        dt = dts[i % len(dts)]
        v = max(1.0, v + accel_mps2 * dt)                                 # a braking car creeps on to the end rather than reversing
        fake._track_odometer_unwrapped_m += v * dt
        fake._track_odometer_last_deltas_m = (fake._track_odometer_last_deltas_m[1], v * dt)
        stations.append(fake._track_odometer_unwrapped_m)
    raise AssertionError("drive did not end")


# ── which paths close ────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_loop_flag_does_not_close_a_path() -> None:
    names = {p.stem for p in (REPO / "tracks").glob("*.yml")}
    assert names == CLOSED_TRACKS | OPEN_TRACKS, "a track was added or removed: decide which set it belongs to from its geometry"
    assert OPEN_TRACKS_STILL_SAYING_LOOP < OPEN_TRACKS
    for name in sorted(names):
        cfg = yaml.safe_load(open(REPO / "tracks" / f"{name}.yml"))
        assert cfg.get("loop") is (name in CLOSED_TRACKS or name in OPEN_TRACKS_STILL_SAYING_LOOP), (name, "the flag must state the topology")
        c = track_path_closure(cfg)
        assert c is not None and c.closed == (name in CLOSED_TRACKS), (name, c)
        assert (c.end_gap_m < 0.5 * c.sample_spacing_m) == c.closed


def test_closure_matches_the_station_replay_twin_on_every_track_and_scenario() -> None:
    from tools.gt_station_replay import replay_for_track
    paths = sorted((REPO / "tracks").rglob("*.yml"))                      # base tracks, scenarios, corridors and any directory added later
    assert len(paths) > 30 and any(p.parent.name == "corridors" for p in paths)
    for p in paths:
        c = track_path_closure(yaml.safe_load(open(p))); rep = replay_for_track(p)
        assert c is not None and c.closed == rep.closed and c.path_length_m == pytest.approx(rep.total), p.name


def test_s_loop_ends_355_m_from_its_start() -> None:
    c = _closure("s_loop")
    assert not c.closed and c.path_length_m == pytest.approx(452.0, abs=0.1) and c.end_gap_m == pytest.approx(355.14, abs=0.05)


def test_closure_is_undecidable_without_segments_or_with_a_connector() -> None:
    cfg = yaml.safe_load(open(REPO / "tracks" / "s_loop.yml"))
    assert track_path_closure({}) is None and track_path_closure({"segments": []}) is None
    assert track_path_closure({**cfg, "loop_connector": True}) is None
    assert not any(yaml.safe_load(open(p)).get("loop_connector") for p in (REPO / "tracks").rglob("*.yml")), "a connector is now in use: build it in the Python twin"


# ── where the stop is ────────────────────────────────────────────────────────────────────────────────────────────────

def test_stop_station_leaves_the_lookahead_reach_the_odometer_tolerance_and_one_step() -> None:
    assert open_track_stop_station_m(452.0, 6.0, 1.0, 1.05) == pytest.approx(452.0 - 6.0 - 1.0 - TRACK_END_ODOMETER_TOLERANCE_M - 1.05)
    assert open_track_stop_station_m(390.0, 6.0, 0.5, 0.0) == pytest.approx(390.0 - 6.5 - TRACK_END_ODOMETER_TOLERANCE_M)
    assert open_track_stop_station_m(452.0, -1.0, -1.0, -1.0) == pytest.approx(452.0 - TRACK_END_ODOMETER_TOLERANCE_M)


def test_the_tolerance_is_the_map_odometer_lints() -> None:
    assert TRACK_END_ODOMETER_TOLERANCE_M == il.MAP_ODOMETER_WARN_M


@pytest.mark.parametrize("dts", [ASLEEP_DT, AWAKE_DT], ids=["asleep", "awake"])
@pytest.mark.parametrize("speed,accel", [(2.0, 0.0), (4.8, 0.0), (7.5, 0.0), (8.3, 0.0), (12.0, 0.0), (15.0, 0.0), (5.0, 3.0), (12.0, -3.0)])
def test_open_path_run_ends_with_every_frame_inside_the_measured_road(dts, speed, accel) -> None:
    total, look, spacing = 452.0, 6.0, 1.0
    fake = _fake(total, closed=False, odo=total - 40.0)
    reason, stations = _drive(fake, speed, dts, accel)
    assert reason == "track_end_open_path"
    assert stations[-1] + look + spacing + TRACK_END_ODOMETER_TOLERANCE_M <= total + 1e-9, "the last frame's lookahead ground truth is within tolerance of the end"
    assert total - stations[-1] <= look + spacing + TRACK_END_ODOMETER_TOLERANCE_M + 2.0 * float(np.max(np.diff(stations))) + 1e-9, "and the stop is not needlessly early"


def test_open_path_stops_whatever_the_loop_flag_says() -> None:
    for loop in (True, False):
        reason, _ = _drive(_fake(452.0, closed=False, loop=loop, odo=420.0), 8.3, ASLEEP_DT)
        assert reason == "track_end_open_path"


def test_geometry_is_the_default_rule() -> None:
    reason, stations = _drive(_fake(452.0, closed=False, mode=None, odo=420.0), 8.3, ASLEEP_DT)
    assert reason == "track_end_open_path" and stations[-1] < 445.0
    assert yaml.safe_load(open(REPO / "config" / "av_stack_config.yaml"))["safety"]["track_end_stop_mode"] == "geometry"
    assert yaml.safe_load(open(REPO / "config" / "exp_ab_track_end_stop_legacy.yaml")) == {"safety": {"track_end_stop_mode": "legacy_gt_corrupt"}}


def test_closed_path_never_stops_and_the_lap_is_verified() -> None:
    fake = _fake(714.2, closed=True, odo=690.0)
    reason, stations = _drive(fake, 12.0, ASLEEP_DT, limit_m=60.0)
    assert reason is None and stations[-1] > 714.2 + 10.0 and fake._track_loop_verified


def test_a_verified_lap_is_not_checked_again() -> None:
    fake = _fake(452.0, closed=False, odo=451.0)
    fake._track_loop_verified = True
    assert OWNER_CLS._track_end_reached(fake) is None


# ── the kill-switch reproduces the legacy rule ───────────────────────────────────────────────────────────────────────

def test_legacy_rule_on_an_open_path_waits_for_three_corrupt_lookahead_frames() -> None:
    fake = _fake(452.0, closed=False, mode="legacy_gt_corrupt", odo=420.0)
    reason, stations = _drive(fake, 8.3, ASLEEP_DT, limit_m=33.0)
    assert reason is None and stations[-1] > 452.0, "the defect: with lines under 20 m the car drives past the path's end"
    fake = _fake(452.0, closed=False, mode="legacy_gt_corrupt", odo=446.9)
    fake._gt_boundary_corrupt_streak = 3
    assert OWNER_CLS._track_end_reached(fake) is None, "not within 5 m of the end yet"
    fake._track_odometer_unwrapped_m = 447.1
    assert OWNER_CLS._track_end_reached(fake) == "track_end_gt_corrupt"
    fake._gt_boundary_corrupt_streak = 2
    assert OWNER_CLS._track_end_reached(fake) is None


def test_legacy_rule_stops_an_explicitly_non_looping_track_5_m_before_the_end() -> None:
    fake = _fake(452.0, closed=False, loop=False, mode="legacy_gt_corrupt", odo=446.9)
    assert OWNER_CLS._track_end_reached(fake) is None
    fake._track_odometer_unwrapped_m = 447.0
    assert OWNER_CLS._track_end_reached(fake) == "track_end_non_looping"


def test_undecidable_closure_falls_back_to_the_legacy_rule() -> None:
    fake = _fake(452.0, closed=None, odo=420.0)
    reason, stations = _drive(fake, 8.3, ASLEEP_DT, limit_m=33.0)
    assert reason is None and stations[-1] > 452.0
    delattr(fake, "_track_path_closed")                                  # an object built without __init__
    fake._track_odometer_unwrapped_m, fake._gt_boundary_corrupt_streak = 448.0, 3
    assert OWNER_CLS._track_end_reached(fake) == "track_end_gt_corrupt"


def test_no_track_profile_means_no_end() -> None:
    fake = _fake(452.0, closed=False, odo=1e6)
    fake._reference_entry_track_total_length_m = None
    assert OWNER_CLS._track_end_reached(fake) is None


# ── the odometer keeps the step the stop is sized on ─────────────────────────────────────────────────────────────────

def test_the_odometer_update_records_its_last_two_steps_and_the_gt_lookahead() -> None:
    fake = SimpleNamespace(config={"trajectory": {"map_odometer_lane_offset_correction": True}}, _reference_entry_track_total_length_m=452.0,
                           _reference_entry_track_curves=[], _track_loop=True, _track_odometer_m=0.0, _track_odometer_unwrapped_m=0.0, _track_odometer_raw_m=0.0,
                           _track_odometer_last_pos=None, _map_odometer_update_count=0, _map_odometer_teleport_skip_count=0, _map_segment_lookup_count=0,
                           _map_segment_lookup_success_count=0)
    for name in ("_update_track_odometer", "_extract_position", "_map_curvature_at_distance"):
        setattr(fake, name, types.MethodType(getattr(OWNER_CLS, name), fake))
    for k, x in enumerate((0.0, 0.3, 0.9, 1.4)):
        fake._update_track_odometer({"position": {"x": x, "y": 0.0, "z": 0.0}, **({"groundTruthLookaheadDistance": 6.0} if k else {})})
    assert fake._track_odometer_last_deltas_m == pytest.approx((0.6, 0.5))
    assert fake._gt_lookahead_distance_m == 6.0
    fake._update_track_odometer({"position": {"x": 1.9, "y": 0.0, "z": 0.0}, "ground_truth_lookahead_distance": float("nan")})
    assert fake._gt_lookahead_distance_m == 6.0, "a non-finite distance keeps the last good one"


# ── the lint sees it in a recording ──────────────────────────────────────────────────────────────────────────────────

def _recording(path: Path, track: str, station_max: float, *, lookahead: float | None = 6.0, legacy_station: bool = False,
               mode: str | None = None, reason: str | None = None, gt_station_max: float | None = None, gt_station=None) -> Path:
    s = np.linspace(380.0, station_max, 400)
    if gt_station_max is not None:
        gt_station = np.linspace(380.0, gt_station_max, 400)
    total = _closure(track).path_length_m if legacy_station else 0.0      # the pre-11-13 station wrapped at the path length
    prov = {"track_id": track, **({"run_end_reason": reason} if reason else {})}
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps({"recording_provenance": prov})
        if legacy_station:
            f.create_dataset("control/velocity_profile_station_m", data=np.mod(s, total).astype(np.float32))
        else:
            f.create_dataset("control/track_odometer_raw_m", data=(s + 0.4).astype(np.float32))
            f.create_dataset("control/map_odometer_correction_m", data=np.full(len(s), 0.4, dtype=np.float32))
        if lookahead is not None:
            f.create_dataset("vehicle/ground_truth_lookahead_distance", data=np.full(len(s), lookahead, dtype=np.float32))
        if gt_station is not None:
            f.create_dataset("vehicle/gt_station_m", data=np.asarray(gt_station, dtype=np.float32))
        if mode is not None:
            f.create_dataset("meta/runtime_config_json", (1,), dtype=h5py.string_dtype(), data=[json.dumps({"safety": {"track_end_stop_mode": mode}})])
    return path


def _check(path: Path):
    with h5py.File(path, "r") as f:
        return il.check_track_end_reach(f)


def test_lint_passes_a_run_that_stops_inside_the_measured_road(tmp_path: Path) -> None:
    r = _check(_recording(tmp_path / "a.h5", "s_loop", 443.4, mode="geometry", reason="track_end_open_path"))
    assert r["severity"] == "PASS" and r["value"]["frames_lookahead_past_end"] == 0 and r["value"]["stop_mode"] == "geometry"
    assert "track_end_open_path" in r["detail"]


def test_lint_warns_when_the_lookahead_ground_truth_ran_off_the_end(tmp_path: Path) -> None:
    r = _check(_recording(tmp_path / "b.h5", "s_loop", 449.0))
    assert r["severity"] == "WARN" and r["value"]["frames_lookahead_past_end"] > 0 and r["value"]["frames_past_end"] == 0
    assert r["value"]["stop_mode"].startswith("legacy_gt_corrupt")


def test_lint_fails_when_the_car_passed_the_end(tmp_path: Path) -> None:
    r = _check(_recording(tmp_path / "c.h5", "s_loop", 452.3))
    assert r["severity"] == "FAIL" and r["value"]["frames_past_end"] > 0 and r["value"]["station_max_m"] == pytest.approx(452.3, abs=0.01)


def test_lint_unwraps_the_station_of_a_recording_without_the_raw_odometer(tmp_path: Path) -> None:
    r = _check(_recording(tmp_path / "d.h5", "s_loop", 452.3, legacy_station=True))
    assert r["severity"] == "FAIL" and r["value"]["station_max_m"] == pytest.approx(452.3, abs=0.01)


def test_lint_without_the_lookahead_distance_judges_only_the_at_car_fields(tmp_path: Path) -> None:
    r = _check(_recording(tmp_path / "e.h5", "s_loop", 449.0, lookahead=None))
    assert r["severity"] == "PASS" and "not recorded" in r["detail"]


def test_every_track_file_is_found_by_its_name() -> None:
    """The lint finds a recording's track by `track_id`. The lookup read `tracks/` and `tracks/scenarios/` only, so the check SKIPPED on every I-79 corridor
    recording (`tracks/corridors/`) — the 24 runs of the 2026-11-21 O1 gate reported 0 lint FAIL without it. A SKIP for a missing input reads as not applicable."""
    from tools.gt_station_replay import track_yaml_for
    paths = sorted((REPO / "tracks").rglob("*.yml"))
    assert len({p.stem for p in paths}) == len(paths), "two track files share a name: a recording's track_id no longer says which one it drove"
    for p in paths:
        assert track_yaml_for(p.stem) == p, p
    assert track_yaml_for(None) is None and track_yaml_for("") is None and track_yaml_for("synthetic_two_direction") is None


def test_lint_judges_a_corridor_recording(tmp_path: Path) -> None:
    corridor = sorted((REPO / "tracks" / "corridors").glob("*.yml"))[0]
    total = track_path_closure(yaml.safe_load(open(corridor))).path_length_m
    r = _check(_recording(tmp_path / "h.h5", corridor.stem, total - 10.0, mode="geometry", reason="track_end_open_path"))
    assert r["severity"] == "PASS" and r["value"]["path_length_m"] == pytest.approx(total), r
    assert _check(_recording(tmp_path / "i.h5", corridor.stem, total + 0.5))["severity"] == "FAIL"


# T-LINT-TRACK-END-ODOMETER-ONLY (2026-11-23): the odometer is the stack's belief. Eight I-79 runs started 52 m ahead of where the stack thought they were
# (T-START-DISTANCE-ODOMETER-SEED), drove to the last two metres of the path, were ended by the corrupt-GT backstop — and the check printed PASS,
# "47.6–49.7 m short". Where Unity's own station is recorded the check judges the worse of the two, each against the length of its own frame.

def _corridor():
    """An I-79 section with grade: (name, plan-view length — the stack's map and odometer, 3-D length — Unity's station and path)."""
    path = REPO / "tracks" / "corridors" / "i79_nb_km3_steep_curve.yml"
    plan = 0.0
    for seg in yaml.safe_load(open(path))["segments"]:
        plan += abs(float(seg["radius"])) * np.radians(abs(float(seg.get("angle_deg", seg.get("angle", 0.0))))) if seg["type"] == "arc" else float(seg["length"])
    return path.stem, float(plan), float(track_path_closure(yaml.safe_load(open(path))).path_length_m)


def test_lint_fails_a_run_the_backstop_ended_at_the_end_while_the_odometer_was_behind(tmp_path: Path) -> None:
    track, plan, solid = _corridor()
    r = _check(_recording(tmp_path / "j.h5", track, plan - 53.0, mode="geometry", reason="gt_boundaries_corrupt", gt_station_max=solid - 1.0))
    v = r["value"]
    assert r["severity"] == "FAIL", r["detail"]
    assert v["frames_lookahead_past_end"] == 0 and v["frames_past_end"] == 0, "the odometer alone still sees nothing: that was the defect"
    assert v["frames_lookahead_past_end_gt"] > 0 and v["frames_past_end_gt"] == 0 and v["gt_station_max_m"] == pytest.approx(solid - 1.0, abs=0.01)
    assert "the geometry stop did not end this run" in r["detail"] and "map_odometer_vs_gt" in r["detail"]
    assert "ended 53.0 m short of the end where Unity's station ended 1.0 m short" in r["detail"]


def test_lint_fails_when_unitys_station_is_the_last_sample(tmp_path: Path) -> None:
    track, plan, solid = _corridor()
    r = _check(_recording(tmp_path / "k.h5", track, plan - 53.0, mode="geometry", reason="gt_boundaries_corrupt", gt_station_max=solid))
    assert r["severity"] == "FAIL" and r["value"]["frames_past_end_gt"] >= 1 and r["value"]["frames_past_end"] == 0
    assert "at or past the end" in r["detail"]


def test_lint_warns_on_unitys_station_when_the_stop_fired_late(tmp_path: Path) -> None:
    """`recording_20261120_150214.h5` (km53, the day before the odometer's grade correction): the geometry stop ended the run, 6.6 m late."""
    track, plan, solid = _corridor()
    r = _check(_recording(tmp_path / "l.h5", track, plan - 8.6, mode="geometry", reason="track_end_open_path", gt_station_max=solid - 2.0))
    assert r["severity"] == "WARN" and r["value"]["frames_lookahead_past_end"] == 0 and r["value"]["frames_lookahead_past_end_gt"] > 0
    assert "the odometer is the writer to fix" in r["detail"]


def test_lint_passes_when_both_stations_stop_inside_the_road(tmp_path: Path) -> None:
    track, plan, solid = _corridor()
    r = _check(_recording(tmp_path / "m.h5", track, plan - 9.0, mode="geometry", reason="track_end_open_path", gt_station_max=solid - 9.2))
    assert r["severity"] == "PASS" and r["value"]["gt_station_recorded"] is True
    assert "3.0 m short of the first extrapolated lookahead sample" in r["detail"] and "writer to fix" not in r["detail"]


def test_a_backstop_that_fired_mid_track_is_not_a_track_end_failure(tmp_path: Path) -> None:
    """The corrupt-GT backstop also guards the middle of a track. Only a backstop stop AT the end says the geometry rule did not know where the end is."""
    track, plan, solid = _corridor()
    r = _check(_recording(tmp_path / "n.h5", track, 2000.0, mode="geometry", reason="gt_boundaries_corrupt", gt_station_max=2052.0))
    assert r["severity"] == "PASS" and r["value"]["frames_lookahead_past_end_gt"] == 0


def test_the_legacy_rule_ending_on_the_backstop_is_still_a_warning(tmp_path: Path) -> None:
    track, plan, solid = _corridor()
    r = _check(_recording(tmp_path / "o.h5", track, plan - 3.0, mode="legacy_gt_corrupt", reason="gt_boundaries_corrupt", gt_station_max=solid - 3.0))
    assert r["severity"] == "WARN"                                       # that rule ends every open-path run this way: the kill-switch arm is not a FAIL


def test_the_odometer_is_judged_against_the_plan_view_length(tmp_path: Path) -> None:
    """The stack's odometer and map are plan-view; Unity's path is 3-D and 1.0–1.9 m longer on an I-79 section. Judged against the 3-D length, an
    odometer 0.2 m PAST the end of its own map passed with a warning."""
    track, plan, solid = _corridor()
    assert solid - plan > 0.5, "a corridor without grade no longer tests the two lengths"
    r = _check(_recording(tmp_path / "p.h5", track, plan + 0.2))
    assert r["severity"] == "FAIL" and r["value"]["path_length_plan_m"] == pytest.approx(plan, abs=0.05) and r["value"]["path_length_m"] == pytest.approx(solid)
    r = _check(_recording(tmp_path / "q.h5", track, plan - 5.5))          # + 6 m of lookahead: past the plan end, short of the 3-D one
    assert r["severity"] == "WARN" and r["value"]["frames_lookahead_past_end"] > 0
    flat = _check(_recording(tmp_path / "r.h5", "s_loop", 443.4))["value"]
    assert flat["path_length_plan_m"] == pytest.approx(flat["path_length_m"], abs=0.01)


@pytest.mark.parametrize("fill", [-1.0, float("nan")])
def test_a_station_unity_did_not_report_is_not_judged(tmp_path: Path, fill: float) -> None:
    track, plan, solid = _corridor()
    r = _check(_recording(tmp_path / "s.h5", track, plan - 9.0, mode="geometry", reason="track_end_open_path", gt_station=np.full(400, fill)))
    assert r["severity"] == "PASS" and r["value"]["gt_station_recorded"] is False and r["value"]["gt_station_max_m"] is None
    assert "Unity's station not recorded" in r["detail"]


def test_lint_skips_a_closed_path_and_an_unknown_track(tmp_path: Path) -> None:
    assert _check(_recording(tmp_path / "f.h5", "oval", 700.0))["severity"] == "SKIP"
    assert _check(_recording(tmp_path / "g.h5", "synthetic_two_direction", 700.0))["severity"] == "SKIP"


def test_the_check_is_registered() -> None:
    assert il.check_track_end_reach in il.CHECKS


# ── the arm is in the recording ──────────────────────────────────────────────────────────────────────────────────────

def test_the_rule_is_in_the_runtime_snapshot(tmp_path: Path) -> None:
    from data.recorder import DataRecorder
    base = REPO / "config" / "av_stack_config.yaml"
    cfg = yaml.safe_load(open(base))
    rec = DataRecorder(str(tmp_path), recording_name="track_end_snapshot")
    rec.write_runtime_config_snapshot(cfg, str(base))
    with h5py.File(rec.output_file, "r") as f:
        assert il.read_snapshot(f)["safety"]["track_end_stop_mode"] == "geometry"
