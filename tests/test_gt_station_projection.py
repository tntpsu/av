"""T-TRAFFIC-STATION-QUANTISED-1M (2026-11-16): the ground-truth station is a Frenet projection onto the path SEGMENT, not the nearest vertex's station.

`GroundTruthReporter.FindClosestPointOnOval` returned `Distances[nearest vertex]`: every traffic gap moved in whole `sample_spacing` steps and the ego's
road heading was a κ·spacing staircase. `TrackPath.ProjectToDistance` (C#) and `tools/gt_station_replay.StationReplay.station` (Python) are twins; this
file checks the twin's geometry, pins the C# call paths to their arms (both default to the legacy lookup until gated), and checks the three statistics
the lint, analyze §29 and the lane-change gate read: a gap's residual against its integrated closing speed, the road-heading holds on a constant-κ
stretch, and the station's own holds.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from tools import gt_station_replay as G  # noqa: E402

CS = REPO / "unity" / "AVSimulation" / "Assets" / "Scripts"
SPACING = 1.0


def _path(points: np.ndarray) -> dict:
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return {"points": points, "distances": d}


def _straight(length: float = 60.0, grade: float = 0.0) -> G.StationReplay:
    z = np.arange(0.0, length + 1e-9, SPACING)
    return G.StationReplay(_path(np.stack([np.zeros_like(z), grade * z, z], axis=1)), spacing=SPACING)


def _arc_points(radius: float, sweep_rad: float) -> np.ndarray:
    """A left arc from the origin heading +z, sampled every SPACING of arc length (TrackBuilder's convention)."""
    n = int(round(radius * sweep_rad / SPACING))
    a = np.linspace(0.0, sweep_rad, n + 1)
    return np.stack([-radius * (1.0 - np.cos(a)), np.zeros_like(a), radius * np.sin(a)], axis=1)


def _on_arc(radius: float, lateral_right: float, arc_s: np.ndarray) -> np.ndarray:
    a = arc_s / radius
    r = radius + lateral_right
    return np.stack([-radius + r * np.cos(a), np.zeros_like(a), r * np.sin(a)], axis=1)


class TestProjectionGeometry:
    def test_exact_on_a_straight_at_any_lateral_offset(self):
        rp = _straight()
        s_true = np.linspace(3.0, 55.0, 400)
        for e in (-5.4, -1.8, 0.0, 0.37, 3.6):
            pos = np.stack([np.full_like(s_true, e), np.zeros_like(s_true), s_true], axis=1)
            assert np.max(np.abs(rp.station(pos) - s_true)) < 1e-9
            legacy = rp.station(pos, "nearest_sample")
            assert np.max(np.abs(legacy - np.round(s_true))) < 1e-9, "the legacy lookup is the nearest vertex's station"

    def test_legacy_error_is_half_a_spacing_and_the_projection_removes_it(self):
        rp = _straight()
        s_true = np.linspace(3.0, 55.0, 2000)
        pos = np.stack([np.zeros_like(s_true), np.zeros_like(s_true), s_true], axis=1)
        err = rp.station(pos, "nearest_sample") - s_true
        assert 0.49 < np.max(np.abs(err)) <= 0.5 + 1e-9
        assert abs(err.std() - SPACING / math.sqrt(12.0)) < 0.01

    @pytest.mark.parametrize("radius,e", [(40.0, 0.0), (40.0, 1.8), (40.0, -1.8), (100.0, 0.4), (15.0, -0.3)])
    def test_station_step_is_bounded_by_the_distance_travelled(self, radius, e):
        rp = G.StationReplay(_path(_arc_points(radius, math.pi / 2)), spacing=SPACING)
        arc_s = np.arange(4.0, radius * math.pi / 2 - 4.0, 0.05)
        step = np.diff(rp.station(_on_arc(radius, e, arc_s)))
        assert step.min() >= -1e-9, "the station never runs backwards"
        # a point at lateral e sweeps the centre-line at 0.05 m per sample; on the chord polyline that is at most 0.05 plus the vertex wedge
        assert step.max() <= 0.05 + abs(e) * SPACING / radius + 1e-6
        legacy = np.diff(rp.station(_on_arc(radius, e, arc_s), "nearest_sample"))
        assert (legacy < 1e-9).mean() > 0.9 and legacy.max() > 0.9 * SPACING, "the legacy station is a staircase of whole spacings"

    def test_vertex_plateau_on_the_outside_of_a_corner_is_bounded(self):
        radius, e = 40.0, 1.8   # outside a left arc = right of the path
        rp = G.StationReplay(_path(_arc_points(radius, math.pi / 2)), spacing=SPACING)
        arc_s = np.arange(4.0, 50.0, 0.002)
        s = rp.station(_on_arc(radius, e, arc_s))
        held = np.diff(s) < 1e-9
        runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], held.view(np.int8), [0]]))))[::2] * 0.002
        # both adjacent segments clamp to the shared vertex inside a wedge of angle spacing/R: arc length (R + e)·spacing/R of the CAR's path, × e/(R + e)
        assert runs.max() <= e * SPACING / radius * (radius + e) / radius + 0.01
        inside = np.diff(rp.station(_on_arc(radius, -e, arc_s)))
        assert (inside < 1e-9).mean() < 0.01, "inside the corner there is no plateau"

    def test_tracking_error_against_the_true_arc_station(self):
        radius = 40.0
        rp = G.StationReplay(_path(_arc_points(radius, math.pi / 2)), spacing=SPACING)
        arc_s = np.arange(4.0, 55.0, 0.01)
        # the polyline's own station is the chord length: 2R·sin(spacing/2R) per vertex, 1.3e-5 short per metre on R40
        chord = 2.0 * radius * math.sin(SPACING / (2.0 * radius)) / SPACING
        cont = rp.station(_on_arc(radius, 0.0, arc_s)) - arc_s * chord
        legacy = rp.station(_on_arc(radius, 0.0, arc_s), "nearest_sample") - arc_s * chord
        assert np.max(np.abs(cont)) < 2e-3
        assert np.max(np.abs(legacy)) > 0.49

    def test_closed_loop_wraps_without_a_jump(self):
        radius = 30.0
        pts = _arc_points(radius, 2.0 * math.pi)
        rp = G.StationReplay(_path(pts), spacing=SPACING, loop=True)
        assert rp.closed
        arc_s = np.arange(-6.0, 6.0, 0.02)
        s = rp.station(_on_arc(radius, 0.4, arc_s))
        d = (np.diff(s) + 0.5 * rp.total) % rp.total - 0.5 * rp.total
        assert d.min() >= -1e-9 and d.max() < 0.05
        assert s.min() >= 0.0 and s.max() < rp.total
        assert (s > 0.9 * rp.total).any() and (s < 0.1 * rp.total).any(), "the sweep crossed the seam"

    def test_open_track_clamps_at_both_ends(self):
        rp = _straight(40.0)
        before, after = np.array([[0.3, 0.0, -7.0]]), np.array([[-0.3, 0.0, 51.0]])
        assert rp.station(before)[0] == pytest.approx(0.0, abs=1e-9)
        assert rp.station(after)[0] == pytest.approx(rp.total, abs=1e-9)

    def test_projection_is_plan_view_on_a_grade(self):
        grade = 0.06
        rp = _straight(60.0, grade)
        z = np.linspace(5.0, 50.0, 200)
        on_road = np.stack([np.full_like(z, 1.8), grade * z, z], axis=1)
        lifted = on_road + np.array([0.0, 3.0, 0.0])
        s = rp.station(on_road)
        assert np.max(np.abs(s - rp.station(lifted))) < 1e-9, "height above the road does not move the station"
        assert np.max(np.abs(s - z * math.sqrt(1.0 + grade * grade))) < 1e-9, "the station is distance along the graded path"

    def test_real_tracks_build_and_project(self):
        for name in ("s_loop", "hairpin_15", "hill_highway", "highway_3lane"):
            rp = G.replay_for_track(REPO / "tracks" / f"{name}.yml")
            s = np.linspace(2.0, rp.total - 2.0, 500)
            back = rp.station(rp.point_at(s))
            assert np.max(np.abs(back - s)) < 1e-6, name
            assert G.spacing_for_track(name) == rp.spacing


class TestUnitySourcePins:
    gt = (CS / "GroundTruthReporter.cs").read_text()
    tp = (CS / "TrackPath.cs").read_text()

    def test_both_arms_default_to_the_legacy_lookup(self):
        assert re.search(r"public bool trafficStationContinuous = false;", self.gt)
        assert re.search(r"public bool egoStationContinuous = false;", self.gt)

    def test_each_call_path_reads_its_own_arm(self):
        ego = re.search(r"float FindClosestPointOnOval\(Vector3 carPosition\)\s*\{(.*?)\}", self.gt, re.S).group(1)
        assert "FindTOnPath(carPosition, egoStationContinuous)" in ego
        traffic = self.gt[self.gt.index("TryGetRoadFrameMetricsAtWorldPosition("):]
        traffic = traffic[traffic.index("{"):traffic.index("return true")]
        assert "FindTOnPath(worldPos, trafficStationContinuous)" in traffic and "FindClosestPointOnOval" not in traffic
        assert self.gt.count("trafficStationContinuous)") == 1, "one consumer: both ends of every gap go through the same function"

    def test_the_continuous_branch_is_the_shared_projection(self):
        body = self.gt[self.gt.index("float FindTOnPath(Vector3 carPosition, bool continuous)"):]
        body = body[:body.index("// Fallback")]
        assert "if (continuous) return tp.ProjectToDistance(carPosition) / tp.TotalLength;" in body
        assert "tp.Distances[bestIdx] / tp.TotalLength" in body, "the legacy branch survives as the kill-switch"

    def test_projection_is_plan_view_and_matches_the_twin(self):
        foot = self.tp[self.tp.index("private float FootOnSegment"):]
        assert ".y" not in foot[:foot.index("\n    }")], "FootOnSegment projects in XZ (the grade artefact of 2026-11-13)"
        assert "SampleSpacing" in self.tp and re.search(r"IsClosed\b.*0\.5f \* SampleSpacing", self.tp, re.S)
        assert "dPrev <= dNext ? sPrev : sNext" in self.tp

    def test_cli_flags_reach_the_player(self):
        sh = (REPO / "start_av_stack.sh").read_text()
        for flag in ("--gt-traffic-station-continuous", "--gt-ego-station-continuous"):
            assert flag in sh and flag in self.gt, flag

    def test_bridge_reports_both_arms_and_stations(self):
        bridge = (CS / "AVBridge.cs").read_text()
        for field in ("gtStationProjectionTraffic", "gtStationProjectionEgo", "gtStationM", "trafficActorStationM"):
            assert field in bridge and field in (CS / "CarController.cs").read_text(), field


def _drive(n: int = 900, dt_pattern=(0.036, 0.070)):
    dt = np.resize(np.asarray(dt_pattern), n)
    return np.concatenate([[0.0], np.cumsum(dt[:-1])])


class TestStatistics:
    """What the lint reads. The legacy numbers are derived, not fitted: a gap between two uniformly quantised ends has residual std spacing/√6."""

    def _gap_fields(self, quantise: bool, lead_speed: float = 10.0, ego_speed: float = 12.0, gap0: float = 80.0) -> dict:
        t = _drive()
        ego_s, lead_s = 20.3 + ego_speed * t, 20.3 + gap0 + 0.41 + lead_speed * t
        if quantise:
            ego_s, lead_s = np.round(ego_s / SPACING) * SPACING, np.round(lead_s / SPACING) * SPACING
        gap = lead_s - ego_s
        none = np.full_like(t, -1.0)
        return {"unity_time": t, "speed": np.full_like(t, ego_speed),
                "lane_traffic_leader_gap_m": np.stack([gap, none], axis=1), "lane_traffic_leader_speed_mps": np.stack([np.full_like(t, lead_speed), none], axis=1),
                "lane_traffic_follower_gap_m": np.stack([none, none], axis=1), "lane_traffic_follower_speed_mps": np.stack([none, none], axis=1)}

    def test_quantised_gap_reads_the_two_ended_prediction(self):
        g = G.traffic_gaps(self._gap_fields(True), SPACING)["lane0_leader"]
        assert g["residual_std_m"] == pytest.approx(SPACING / math.sqrt(6.0), rel=0.15)
        assert g["residual_std_m"] > 0.15 * SPACING
        assert g["step_zero_frac"] + g["step_spacing_frac"] > 0.95, "every step is 0 or one spacing"

    def test_continuous_gap_has_no_residual(self):
        g = G.traffic_gaps(self._gap_fields(False), SPACING)["lane0_leader"]
        assert g["residual_std_m"] < 0.01 * SPACING
        assert g["step_spacing_frac"] < 0.01

    def test_whole_spacing_closing_steps_do_not_read_as_a_staircase(self):
        # 14.3 m/s closing on a 70 ms frame moves a CONTINUOUS gap by one spacing every other frame: a "step = spacing" test alone would false-alarm
        t = _drive()
        f = self._gap_fields(False, lead_speed=0.0, ego_speed=1.0 / 0.070, gap0=900.0)
        g = G.traffic_gaps(f, SPACING)["lane0_leader"]
        assert g["step_spacing_frac"] > 0.3 and g["residual_std_m"] < 0.01 * SPACING
        assert len(t) == len(f["unity_time"])

    def test_no_lane_table_is_empty(self):
        assert G.traffic_gaps({"unity_time": _drive(), "speed": np.ones(900)}, SPACING) == {}

    def _arc_fields(self, radius: float, speed: float, quantise: bool):
        t = _drive()
        s = 5.0 + speed * t
        s_used = np.round(s / SPACING) * SPACING if quantise else s
        heading = np.mod(-np.degrees(s_used / radius), 360.0)
        return heading, np.full_like(t, 1.0 / radius), np.full_like(t, speed), t, s_used

    @pytest.mark.parametrize("radius,speed", [(40.0, 7.0), (100.0, 11.0), (200.0, 12.0)])
    def test_heading_staircase_on_a_quantised_arc(self, radius, speed):
        h, k, v, t, _ = self._arc_fields(radius, speed, True)
        st = G.heading_staircase(h, k, v, t, SPACING)
        expected = 1.0 - speed * 0.036 / SPACING   # only the short frames pass the v·dt < 0.8·spacing mask at 12 m/s
        assert st["step_zero_frac"] > 0.15 and st["step_zero_frac"] == pytest.approx(expected, abs=0.25)
        h, k, v, t, _ = self._arc_fields(radius, speed, False)
        assert G.heading_staircase(h, k, v, t, SPACING)["step_zero_frac"] < 0.01

    def test_heading_staircase_needs_an_arc(self):
        t = _drive()
        assert G.heading_staircase(np.zeros_like(t), np.zeros_like(t), np.full_like(t, 12.0), t, SPACING) is None

    def test_station_hold_separates_the_arms_where_a_grid_test_cannot(self):
        # on an arc the vertex stations are cumulative chords — not whole metres — so "the station is on the grid" fails; "the station held" does not
        radius, speed = 40.0, 7.0
        rp = G.StationReplay(_path(_arc_points(radius, math.pi)), spacing=SPACING)
        t = _drive(300)   # 111 m of a 126 m arc: past the open end the station clamps, and a clamp is a hold
        pos = _on_arc(radius, 0.4, 5.0 + speed * t)
        v = np.full_like(t, speed)
        legacy, cont = rp.station(pos, "nearest_sample"), rp.station(pos)
        assert G.station_hold_frac(legacy, v, t, SPACING) > 0.15
        assert G.station_hold_frac(cont, v, t, SPACING) < 0.05
        assert G.station_hold_frac(cont[:50], v[:50], t[:50], SPACING) is None, "too few frames is no evidence"
