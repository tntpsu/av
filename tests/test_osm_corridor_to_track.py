"""tools/tracks/osm_corridor_to_track.py (T-CAP-REAL-CORRIDOR-I79 stage 1): the converter recovers a KNOWN road from OSM-like noisy vertices —
radii, heading, grades, bridge decks — and writes a YAML the existing track machinery accepts. No network: elevation is injected."""
from __future__ import annotations

import math

import numpy as np
import pytest
import yaml

from av_stack.track_geometry import build_centerline_points, lane_layout, validate_track_geometry
import tools.tracks.osm_corridor_to_track as C

KNOWN = [{"type": "straight", "length": 800.0}, {"type": "arc", "radius": 500.0, "angle_deg": 90.0, "direction": "left"},
         {"type": "straight", "length": 300.0}, {"type": "arc", "radius": 800.0, "angle_deg": 45.0, "direction": "right"},
         {"type": "straight", "length": 700.0}]


def _noisy_source(seed: int = 0, vertex_m: float = 12.0, noise_m: float = 0.8) -> np.ndarray:
    """OSM-like: vertices every ~12 m with ±0.8 m position noise, along the KNOWN road."""
    pts = np.asarray(build_centerline_points(KNOWN, spacing_m=vertex_m))
    rng = np.random.default_rng(seed)
    return pts + rng.normal(0.0, noise_m, pts.shape)


def _convert(xy: np.ndarray, z: np.ndarray | None = None, spacing: float = 5.0, margin_m: float = 300.0):
    """As `build` does it: heading and curvature on the whole source, then the section cut out `margin_m` inside both ends."""
    s, xyr, _ = C.resample(C.denoise_polyline(xy), spacing)
    th, k = C.heading_and_curvature(s, xyr, 150.0)
    m = (s >= margin_m) & (s <= s[-1] - margin_m)
    s, xyr, th, k = s[m] - s[m][0], xyr[m], th[m], k[m]
    z = np.zeros_like(s) if z is None else z(s)
    edges, kaps, (th0, x0, y0) = C.fit_section(s, xyr, th, k, min_len_m=150.0)
    segs = C.build_segments(s, edges, kaps, z, np.full(len(s), 65.0))
    c, sn = math.cos(-th0), math.sin(-th0)
    local = (xyr - np.array([x0, y0])) @ np.array([[c, sn], [-sn, c]])
    return s, segs, C.fit_error(local, segs)


class TestGeometryRecovery:
    def test_noisy_source_is_rebuilt_within_osm_accuracy(self):
        _, segs, err = _convert(_noisy_source())
        assert err["p95_m"] < 1.5 and err["max_m"] < 3.0 and err["end_gap_m"] < 3.0, err

    def test_total_heading_change_is_exact(self):
        _, segs, _ = _convert(_noisy_source(seed=1))
        net = sum((1 if g["direction"] == "left" else -1) * g["angle_deg"] for g in segs if g["type"] == "arc")
        assert net == pytest.approx(90.0 - 45.0, abs=1.0)

    def test_the_known_radii_are_recovered(self):
        _, segs, _ = _convert(_noisy_source(seed=2))
        arcs = [g for g in segs if g["type"] == "arc" and g["angle_deg"] > 5.0]
        left = [g["radius"] for g in arcs if g["direction"] == "left"]; right = [g["radius"] for g in arcs if g["direction"] == "right"]
        # the heading smoothing spreads each κ step over its window: the body of each arc reads its radius within 10 %
        assert left and min(abs(r - 500.0) / 500.0 for r in left) < 0.10
        assert right and min(abs(r - 800.0) / 800.0 for r in right) < 0.10

    def test_a_gentle_sweeper_is_not_pinned_straight(self):
        """I-79 nb km 38–42 has R 3.5–10 km sweepers; pinning pieces below the straight CLASS (R > 5 km) to κ = 0 left 13 m of drift. Only an arc
        gentler than the writable maximum (MAX_ARC_RADIUS_M) is a straight."""
        global KNOWN
        saved = KNOWN
        try:
            KNOWN = [{"type": "straight", "length": 600.0}, {"type": "arc", "radius": 6000.0, "angle_deg": 12.0, "direction": "left"},
                     {"type": "straight", "length": 400.0}, {"type": "arc", "radius": 9000.0, "angle_deg": 6.0, "direction": "right"},
                     {"type": "straight", "length": 600.0}]
            _, segs, err = _convert(_noisy_source(seed=7))
        finally:
            KNOWN = saved
        arcs = [g for g in segs if g["type"] == "arc" and g["angle_deg"] > 2.0]
        assert err["shape_p95_m"] < 2.0 and err["shape_max_m"] < 3.5, err
        assert any(abs(g["radius"] - 6000.0) / 6000.0 < 0.2 for g in arcs if g["direction"] == "left")

    def test_no_arc_is_too_large_for_float32_and_none_is_degenerate(self):
        _, segs, _ = _convert(_noisy_source(seed=3))
        assert all(g["radius"] <= C.MAX_ARC_RADIUS_M for g in segs if g["type"] == "arc")
        assert all((g.get("length", 1.0) > 0.5) for g in segs)


class TestElevation:
    def test_grade_pieces_recover_a_climb_and_a_descent(self):
        s = np.arange(0.0, 1500.0, 5.0)
        z = np.piecewise(s, [s < 500, (s >= 500) & (s < 900), s >= 900],
                         [lambda x: 0.0 * x, lambda x: 0.04 * (x - 500), lambda x: 16.0 - 0.03 * (x - 900)])
        gp = C.grade_pieces(s, z)
        mid = lambda a: next(g for g0, g1, g in gp if g0 <= a < g1)
        assert mid(250) == pytest.approx(0.0, abs=0.003)
        assert mid(700) == pytest.approx(0.04, abs=0.003)
        assert mid(1200) == pytest.approx(-0.03, abs=0.003)

    def test_a_bridge_deck_replaces_the_valley_floor(self):
        s = np.arange(0.0, 400.0, 5.0)
        z = np.where((s > 150) & (s < 250), 100.0 - 30.0, 100.0)          # a 30 m valley under the deck
        bridge = (s >= 145) & (s <= 255)
        zc = C.bridge_corrected_elevation(s, z, bridge)
        assert np.allclose(zc, 100.0)

    def test_an_overpass_deck_and_an_early_bridge_tag_are_removed_from_the_profile(self):
        s = np.arange(0.0, 2000.0, 25.0)
        z = 300.0 + 0.02 * s                                                  # a steady 2 % climb
        z_dem = z.copy()
        z_dem[(s > 600) & (s < 700)] -= 20.0                                  # a valley under a deck whose OSM tag starts 75 m late
        z_dem[(s > 1300) & (s < 1340)] += 7.0                                 # an overpass deck above the road, untagged
        bridge = (s >= 675) & (s <= 760)
        zr = C.robust_profile(s, z_dem, bridge)
        assert np.max(np.abs(zr - z)) < 0.5

    def test_segments_carry_the_grade(self):
        _, segs, _ = _convert(_noisy_source(seed=4), z=lambda s: 0.02 * s)
        assert all(g["grade"] == pytest.approx(0.02, abs=0.002) for g in segs)


class TestSourceChaining:
    def test_one_carriageway_is_followed_by_shared_nodes_and_the_other_ignored(self):
        def way(i, nodes, lats, lon=-80.0):
            return {"type": "way", "id": i, "nodes": nodes, "tags": {"lanes": "2", "maxspeed": "70 mph"},
                    "geometry": [{"lat": la, "lon": lon} for la in lats]}
        nb = [way(1, [1, 2, 3], [40.0, 40.001, 40.002]), way(2, [3, 4], [40.002, 40.003]), way(3, [4, 5, 6], [40.003, 40.004, 40.005])]
        sb = [way(9, [16, 15], [40.005, 40.0005], lon=-80.0003),          # the opposite carriageway, ~25 m west
              way(8, [6, 7], [40.005, 40.004])]                           # a crossover that shares the end node and turns back: never followed
        latlon, tags = C.chain_carriageway(sb + nb[::-1], "north")
        assert latlon[:, 0].tolist() == [40.0, 40.001, 40.002, 40.003, 40.004, 40.005]
        assert {t["_way_id"] for t in tags} == {1, 2, 3}

    def test_maxspeed_parsing(self):
        assert C.parse_mph("70 mph") == 70.0 and C.parse_mph("55 mph;65 mph") == 55.0 and C.parse_mph(None) == 65.0 and C.parse_mph("fast") == 65.0


class TestWrittenYaml:
    def test_the_yaml_uses_only_the_existing_vocabulary_and_validates(self, tmp_path):
        _, segs, _ = _convert(_noisy_source(seed=5), z=lambda s: 0.01 * s)
        cfg = {"name": "t", "road_width": 7.2, "lanes": 2, "lane_width_m": 3.6, "ego_lane": 1, "lane_change_permitted": True,
               "lane_line_width": 0.2, "sample_spacing": 1.0, "loop": False, "start_distance": 10.0, "speed_limit_mph": 65.0, "segments": segs}
        p = tmp_path / "t.yml"; p.write_text(yaml.safe_dump(cfg, sort_keys=False))
        back = yaml.safe_load(p.read_text())
        allowed = {"type", "length", "radius", "angle_deg", "direction", "grade", "speed_limit_mph"}
        assert all(set(g) <= allowed for g in back["segments"])
        assert validate_track_geometry(back) == []
        lay = lane_layout(back)
        assert lay.lanes == 2 and lay.ego_lane == 1 and lay.lane_change_permitted


class TestCommittedCorridors:
    """Every generated section under tracks/corridors/ validates, says it is generated, and carries the ODbL attribution."""

    FILES = sorted(__import__("glob").glob("tracks/corridors/*.yml"))

    def test_there_is_at_least_one(self):
        assert self.FILES

    @pytest.mark.parametrize("path", FILES)
    def test_each_section_validates_and_is_attributed(self, path):
        text = open(path).read()
        assert "GENERATED by tools/tracks/osm_corridor_to_track.py" in text and "© OpenStreetMap contributors, ODbL" in text
        cfg = yaml.safe_load(text)
        assert validate_track_geometry(cfg) == [] and cfg["loop"] is False
        allowed = {"type", "length", "radius", "angle_deg", "direction", "grade", "speed_limit_mph"}
        assert all(set(g) <= allowed for g in cfg["segments"])
        assert all(g["radius"] <= C.MAX_ARC_RADIUS_M for g in cfg["segments"] if g["type"] == "arc")


class TestTheMapIsTheLaunchedFile:
    """2026-11-20: the orchestrator found its map by NAME in tracks/ and tracks/scenarios/ only, so the first corridor run drove 4.5 km with the odometer
    at 0.0 (no map). The launched --track-yaml is now the map; every existing track and scenario resolves the same file as before."""

    @pytest.mark.parametrize("path", sorted(__import__("glob").glob("tracks/*.yml") + __import__("glob").glob("tracks/scenarios/*.yml")))
    def test_every_existing_launch_resolves_the_same_file(self, path):
        from pathlib import Path
        from av_stack.orchestrator import resolve_track_map_path
        stem = Path(path).stem
        assert resolve_track_map_path(stem, path).resolve() == resolve_track_map_path(stem, None).resolve() == Path(path).resolve()

    def test_a_corridor_section_resolves_only_through_its_path(self):
        from pathlib import Path
        from av_stack.orchestrator import resolve_track_map_path
        p = TestCommittedCorridors.FILES[0]
        assert resolve_track_map_path(Path(p).stem, None) is None
        assert resolve_track_map_path(Path(p).stem, p) == Path(p)

    def test_the_stack_builds_the_corridor_map(self):
        """The full constructor (dead bridge URL, no recording): the profile the odometer and every map lookup index is loaded."""
        import logging
        from av_stack.orchestrator import AVStack
        logging.disable(logging.WARNING)
        p = TestCommittedCorridors.FILES[0]
        st = AVStack(bridge_url="http://127.0.0.1:9", record_data=False, track_yaml_path=p)
        assert st._track_profile_loaded and st._reference_entry_track_total_length_m > 4000


class TestRankMetrics:
    def test_longest_run(self):
        s = np.arange(0.0, 100.0, 10.0)
        assert C.longest_run_m(s, np.array([0, 1, 1, 1, 0, 1, 1, 0, 0, 0], bool)) == 20.0
        assert C.longest_run_m(s, np.zeros(10, bool)) == 0.0 and C.longest_run_m(s, np.ones(10, bool)) == 90.0
        assert C.longest_run_m(s, np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1], bool)) == 20.0     # a run that reaches the end
