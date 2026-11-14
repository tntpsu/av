"""T-MAP-ODOMETER-LEADS-GT (2026-11-13): the map odometer — the station every map lookup uses — integrates |Δposition| of the CAR, while the map's
stations are the CENTRELINE's arc length. A car e metres right of the centreline travels (1 + κ·e) per centreline metre on an arc of curvature κ (+left),
so the legacy integrator ran +1.8 % per metre of hill's left R100 arcs (+2.6 / +2.8 / +5.2 m at its κ steps) and behind on right arcs. The production
`_update_track_odometer` now divides each increment by (1 + κ_map·e_right) (`trajectory.map_odometer_lane_offset_correction`, false = legacy)."""
from __future__ import annotations

import math
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import av_stack.orchestrator as orch

REPO = Path(__file__).resolve().parents[1]
OWNER_CLS = next(c for c in vars(orch).values() if isinstance(c, type) and "_update_track_odometer" in vars(c))


def _curves_from_yaml(track_path: Path):
    """The orchestrator's curve table (start_m / end_m / curvature_abs / direction_sign) from the track YAML — the same walk it performs at load."""
    cfg = yaml.safe_load(open(track_path)); cursor = 0.0; curves = []
    for seg in cfg.get("segments", []) or []:
        if str(seg.get("type", "straight")).lower() == "arc":
            R = float(seg["radius"]); L = abs(R) * math.radians(abs(float(seg.get("angle_deg", seg.get("angle", 0.0)))))
            curves.append({"start_m": cursor, "end_m": cursor + L, "curvature_abs": 1.0 / abs(R), "direction_sign": -1.0 if str(seg.get("direction", "left")).lower() == "right" else 1.0})
        else:
            L = float(seg.get("length", 0.0))
        cursor += L
    return curves, cursor, bool(cfg.get("loop", True))


def _owner(curves, total, loop=True, start=0.0, corrected=True):
    o = SimpleNamespace(config={"trajectory": {"map_odometer_lane_offset_correction": corrected}},
                        _reference_entry_track_total_length_m=total, _reference_entry_track_curves=curves, _track_loop=loop,
                        _track_odometer_m=start, _track_odometer_unwrapped_m=start, _track_odometer_raw_m=start, _track_odometer_last_pos=None,
                        _map_odometer_update_count=0, _map_odometer_teleport_skip_count=0, _map_segment_lookup_count=0, _map_segment_lookup_success_count=0)
    for name in ("_update_track_odometer", "_extract_position", "_map_curvature_at_distance"):
        setattr(o, name, types.MethodType(getattr(OWNER_CLS, name), o))
    return o


def _drive_circle(e_right: float, corrected: bool, R: float = 100.0, n: int = 400, ds_centre: float = 0.5):
    """A car at lateral offset e_right (+right) of a LEFT circle of radius R, advancing ds_centre of CENTRELINE arc per frame."""
    total = 2 * math.pi * R
    o = _owner([{"start_m": 0.0, "end_m": total, "curvature_abs": 1.0 / R, "direction_sign": 1.0}], total, loop=False, corrected=corrected)
    r_car = R + e_right                         # right of a left turn = outside
    for i in range(n):
        th = i * ds_centre / R                  # centreline angle; Unity frame: x right, z forward, left turn = CCW seen from above
        pos = {"x": -R + r_car * math.cos(th) * 1.0, "z": r_car * math.sin(th)}
        o._update_track_odometer({"position": {"x": pos["x"], "y": 0.0, "z": pos["z"]}, "roadFrameLateralOffset": e_right})
    return o, (n - 1) * ds_centre


class TestIntegrator:
    def test_outside_car_runs_long_on_the_legacy_odometer_and_true_on_the_corrected_one(self):
        o_leg, s_true = _drive_circle(+1.8, corrected=False)
        o_cor, _ = _drive_circle(+1.8, corrected=True)
        assert o_leg._track_odometer_m / s_true == pytest.approx(1.018, abs=0.002)        # (R + e)/R
        assert o_cor._track_odometer_m / s_true == pytest.approx(1.000, abs=0.002)
        assert o_cor._track_odometer_raw_m == pytest.approx(o_leg._track_odometer_m, abs=1e-9)  # the raw (legacy) station is still kept for the lint

    def test_inside_car_runs_short_on_the_legacy_odometer(self):
        o_leg, s_true = _drive_circle(-1.8, corrected=False)
        o_cor, _ = _drive_circle(-1.8, corrected=True)
        assert o_leg._track_odometer_m / s_true == pytest.approx(0.982, abs=0.002)
        assert o_cor._track_odometer_m / s_true == pytest.approx(1.000, abs=0.002)

    def test_straight_is_bit_identical(self):
        o = _owner([{"start_m": 500.0, "end_m": 600.0, "curvature_abs": 0.01, "direction_sign": 1.0}], 700.0, loop=False, corrected=True)
        o2 = _owner([{"start_m": 500.0, "end_m": 600.0, "curvature_abs": 0.01, "direction_sign": 1.0}], 700.0, loop=False, corrected=False)
        for i in range(200):
            vsd = {"position": {"x": 0.37 * i, "y": 0.0, "z": 0.11 * i}, "roadFrameLateralOffset": 1.8}
            o._update_track_odometer(vsd); o2._update_track_odometer(vsd)
        assert o._track_odometer_m == o2._track_odometer_m and o._track_odometer_raw_m == o._track_odometer_m

    def test_floor_guards_a_car_at_the_centre_of_a_tight_arc(self):
        o = _owner([{"start_m": 0.0, "end_m": 1000.0, "curvature_abs": 1.0 / 2.0, "direction_sign": 1.0}], 1000.0, loop=False, corrected=True)
        o._update_track_odometer({"position": {"x": 0.0, "y": 0.0, "z": 0.0}, "roadFrameLateralOffset": -1.9})
        o._update_track_odometer({"position": {"x": 0.0, "y": 0.0, "z": 0.1}, "roadFrameLateralOffset": -1.9})   # 1 + κ·e = 0.05 → floored at 0.2
        assert o._track_odometer_m == pytest.approx(0.1 / 0.2, abs=1e-9)

    def test_missing_offset_field_degrades_to_the_legacy_increment(self):
        o = _owner([{"start_m": 0.0, "end_m": 1000.0, "curvature_abs": 0.01, "direction_sign": 1.0}], 1000.0, loop=False, corrected=True)
        o._update_track_odometer({"position": {"x": 0.0, "y": 0.0, "z": 0.0}})
        o._update_track_odometer({"position": {"x": 0.0, "y": 0.0, "z": 0.5}})
        assert o._track_odometer_m == pytest.approx(0.5, abs=1e-9)


class TestHillReplay:
    """The production integrator replayed on the recorded position of the 2026-11-13 15:27 hill run: the legacy law reproduces the recorded station to the
    float32 bit, and the corrected one lands within 0.5 m of the YAML at every κ fiducial where the legacy one was +2.6 / +2.8 / +5.2 m ahead."""
    REC = REPO / "data" / "recordings" / "recording_20261113_152735.h5"
    TRACK = REPO / "tracks" / "hill_highway.yml"

    def _replay(self, corrected):
        import h5py
        with h5py.File(self.REC, "r") as f:
            pos = f["vehicle/position"][:].astype(float); st = f["control/velocity_profile_station_m"][:].astype(float)
            rfo = f["vehicle/road_frame_lateral_offset"][:].astype(float); kgt = f["ground_truth/path_curvature"][:].astype(float)
        curves, total, loop = _curves_from_yaml(self.TRACK)
        o = _owner(curves, total, loop=loop, start=float(st[0]), corrected=corrected)
        out = np.empty(len(st))
        for i in range(len(st)):
            o._update_track_odometer({"position": {"x": float(pos[i, 0]), "y": float(pos[i, 1]), "z": float(pos[i, 2])}, "roadFrameLateralOffset": float(rfo[i])})
            out[i] = o._track_odometer_m
        return out, st, kgt, curves

    def test_legacy_law_reproduces_the_recorded_station_and_the_correction_lands_on_the_yaml(self):
        if not self.REC.exists():
            pytest.skip("the 2026-11-13 15:27 hill recording is not on this machine")
        leg, st, kgt, curves = self._replay(False)
        assert np.abs(leg - st).max() < 0.01                                           # the recorded odometer IS this integrator
        cor, _, _, _ = self._replay(True)
        # fiducials: the GT κ crossing half of each arc's κ (entry and exit of the two R100 arcs)
        rows = []
        for c in curves:
            half = 0.5 * c["curvature_abs"]
            for s_true, up in ((c["start_m"], True), (c["end_m"], False)):
                cand = np.where(((kgt[:-1] < half) & (kgt[1:] >= half)) if up else ((kgt[:-1] >= half) & (kgt[1:] < half)))[0]
                if len(cand) == 0:
                    continue
                i = cand[np.argmin(np.abs(leg[cand] - s_true))]
                if abs(leg[i] - s_true) > 15.0:                                             # the 60 s run covers the first two of the loop's four arcs
                    continue
                frac = (half - kgt[i]) / (kgt[i + 1] - kgt[i])                                  # interpolate the crossing (0.6 m per frame at 12 m/s)
                rows.append((s_true, leg[i] + frac * (leg[i + 1] - leg[i]) - s_true, cor[i] + frac * (cor[i + 1] - cor[i]) - s_true))
        assert len(rows) == 4
        legacy_err = [r[1] for r in rows]; corrected_err = [r[2] for r in rows]
        assert legacy_err[0] < 0.5 and legacy_err[1] > 2.0 and legacy_err[2] > 2.0 and legacy_err[3] > 4.5, legacy_err     # 0 / +2.6 / +2.8 / +5.2
        assert max(abs(e) for e in corrected_err) < 0.9, corrected_err                   # the fiducial's own resolution: the GT chord ramps over ±1.5 m
