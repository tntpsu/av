#!/usr/bin/env python3
"""Offline replay of Unity's ground-truth STATION (T-TRAFFIC-STATION-QUANTISED-1M, 2026-11-16).

`GroundTruthReporter.FindClosestPointOnOval` returns the station of the NEAREST pre-sampled path point (`sample_spacing`, 1 m; hairpin 0.5 m) — no projection
onto the segment. Every station derived from it is quantised to the spacing: traffic gaps move in 1 m steps, and the ego's road heading (the centred tangent
at that station) is a staircase of κ·spacing on every arc, i.e. a ±κ·spacing/2 sawtooth in `heading_delta_deg` / `course_delta_deg`.

This tool rebuilds the centre-line as `TrackBuilder.cs` does (`gt_path_curvature_replay.build_path`) and replays the station two ways from the recorded
`vehicle/position`:

  * `nearest_sample`      — the legacy function; must reproduce the recorded `vehicle/road_heading_deg` (that validates the replay as Unity's algorithm).
  * `segment_projection`  — the plan-view foot on the two segments adjacent to the nearest sample, station interpolated (the Frenet projection).

Usage:

    python3 tools/gt_station_replay.py <recording.h5>              # ego: validation + per-arc sawtooth / steering table
    python3 tools/gt_station_replay.py <recording.h5> --traffic    # traffic gaps: quantisation residual vs integrated closing speed
    python3 tools/gt_station_replay.py --sweep tracks/*.yml        # per-arc heading residual by station mode and centred-tangent half-window
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
from gt_path_curvature_replay import SAMPLE_DISTANCE_M, PathCurvature, build_path  # noqa: E402

STATION_MODES = ("nearest_sample", "segment_projection")
HALF_WINDOW_MODES = ("legacy", "spacing_half")
CURVATURE_DIRECTION_MODES = ("segment", "centred_tangent")


class StationReplay:
    def __init__(self, path: Dict[str, np.ndarray], spacing: float = 1.0, loop: bool = False):
        self.P, self.D = path["points"], path["distances"]
        self.total = float(self.D[-1])
        self.spacing = float(spacing)
        self.closed = bool(loop) and float(np.linalg.norm(self.P[0] - self.P[-1])) < 0.5 * self.spacing

    def nearest_index(self, pos: np.ndarray) -> np.ndarray:
        out = np.empty(len(pos), dtype=int)
        for a in range(0, len(pos), 512):
            d = pos[a:a + 512, None, :] - self.P[None, :, :]
            out[a:a + 512] = np.argmin(np.einsum("ijk,ijk->ij", d, d), axis=1)
        return out

    def _foot(self, pos: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        A, B, p = self.P[a][:, [0, 2]], self.P[b][:, [0, 2]], pos[:, [0, 2]]
        ab = B - A
        den = np.einsum("ij,ij->i", ab, ab)
        u = np.clip(np.where(den > 1e-12, np.einsum("ij,ij->i", p - A, ab) / np.maximum(den, 1e-12), 0.0), 0.0, 1.0)
        f = A + u[:, None] * ab
        return np.einsum("ij,ij->i", p - f, p - f), self.D[a] + u * (self.D[b] - self.D[a])

    def station(self, pos: np.ndarray, mode: str = "segment_projection") -> np.ndarray:
        i = self.nearest_index(pos)
        if mode == "nearest_sample":
            return self.D[i].copy()
        n = len(self.P)
        if self.closed:
            pa, pb = np.where(i == 0, n - 2, i - 1), np.where(i == 0, n - 1, i)
            na, nb = np.where(i == n - 1, 0, i), np.where(i == n - 1, 1, i + 1)
        else:
            pa, pb = np.clip(i - 1, 0, n - 2), np.clip(i, 1, n - 1)
            na, nb = np.clip(i, 0, n - 2), np.clip(i + 1, 1, n - 1)
        d_prev, s_prev = self._foot(pos, pa, pb)
        d_next, s_next = self._foot(pos, na, nb)
        s = np.where(d_prev <= d_next, s_prev, s_next)
        return np.mod(s, self.total) if self.closed else s

    def point_at(self, s: np.ndarray) -> np.ndarray:
        d = np.mod(np.asarray(s, dtype=float), self.total)
        i = np.clip(np.searchsorted(self.D, d, side="left"), 1, len(self.D) - 1)
        d0, d1 = self.D[i - 1], self.D[i]
        t = np.where(d1 > d0, (d - d0) / np.maximum(d1 - d0, 1e-12), 0.0)
        return self.P[i - 1] + t[:, None] * (self.P[i] - self.P[i - 1])

    def half_window(self, mode: str) -> float:
        return 0.5 * self.spacing if mode == "spacing_half" else float(np.clip(self.total * 0.001, 0.1, 0.5))

    def road_frame(self, pos: np.ndarray, s: np.ndarray, half_window: str = "legacy") -> Tuple[np.ndarray, np.ndarray]:
        """GetRoadFrameMetrics with `roadHeadingCenteredTangent`: (road heading deg in [0, 360), lateral offset m, +right)."""
        h = self.half_window(half_window)
        c = self.point_at(s + h) - self.point_at(s - h)
        c[:, 1] = 0.0
        c /= np.maximum(np.linalg.norm(c, axis=1), 1e-9)[:, None]
        heading = np.mod(np.degrees(np.arctan2(c[:, 0], c[:, 2])), 360.0)
        right = np.stack([c[:, 2], np.zeros(len(c)), -c[:, 0]], axis=1)
        return heading, np.einsum("ij,ij->i", pos - self.point_at(s), right)

    def heading_at(self, s: np.ndarray, half_window: str = "spacing_half") -> np.ndarray:
        h = self.half_window(half_window)
        c = self.point_at(np.asarray(s, dtype=float) + h) - self.point_at(np.asarray(s, dtype=float) - h)
        return np.degrees(np.arctan2(c[:, 0], c[:, 2]))

    def path_curvature(self, s: np.ndarray, direction: str = "segment", half_window: str = "spacing_half") -> np.ndarray:
        """GetPathCurvature (plan view, +left): heading change between station ± 1.5 m over 3.0 m. `segment` = the piecewise-constant
        GetOvalDirection (legacy); `centred_tangent` = the centred chord at each end (continuous in the station)."""
        s = np.asarray(s, dtype=float)
        if direction == "segment":
            pc = getattr(self, "_pc", None) or PathCurvature({"points": self.P, "distances": self.D})
            self._pc = pc
            return np.array([pc.kappa(float(x), "horizontal") for x in s])
        d = _wrap_deg(self.heading_at(s + SAMPLE_DISTANCE_M, half_window) - self.heading_at(s - SAMPLE_DISTANCE_M, half_window))
        return -np.radians(d) / (2.0 * SAMPLE_DISTANCE_M)


def _wrap_deg(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def _high_pass(x: np.ndarray, n: int = 9) -> np.ndarray:
    return x - np.convolve(x, np.ones(n) / n, "same")


def track_yaml_for(track_id: Optional[str]) -> Optional[Path]:
    root = REPO / "tracks"
    for d in [root] + sorted(x for x in root.iterdir() if x.is_dir()):      # scenarios/, corridors/ and whatever directory comes next
        p = d / f"{track_id}.yml"
        if track_id and p.is_file():
            return p
    return None


def replay_for_track(track_yaml: Path) -> StationReplay:
    track = yaml.safe_load(open(track_yaml))
    return StationReplay(build_path(track), spacing=float(track.get("sample_spacing", 1.0) or 1.0), loop=bool(track.get("loop", False)))


def constant_curvature_stretches(kappa: np.ndarray, speed: np.ndarray, min_frames: int = 60, trim: int = 10) -> List[np.ndarray]:
    ok = (np.abs(kappa) > 1.5e-3) & (speed > 2.0)
    ok[1:] &= np.abs(np.diff(kappa)) < 5e-4
    idx = np.flatnonzero(ok)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []
    return [r[trim:-trim] for r in runs if len(r) >= min_frames + 2 * trim]


def ego_report(recording: str, track_yaml: Optional[str] = None, half_window: str = "spacing_half") -> dict:
    import h5py

    with h5py.File(recording, "r") as f:
        v, meta = f["vehicle"], json.loads(f.attrs.get("metadata", "{}"))
        tid = (meta.get("recording_provenance") or {}).get("track_id")
        n = min(len(v["position"]), len(v["road_heading_deg"]), len(f["control/steering"]), len(f["ground_truth/path_curvature"]))
        pos = v["position"][:n].astype(float)
        rec_heading, rec_offset = v["road_heading_deg"][:n].astype(float), v["road_frame_lateral_offset"][:n].astype(float)
        steer, speed, kappa = f["control/steering"][:n].astype(float), v["speed"][:n].astype(float), f["ground_truth/path_curvature"][:n].astype(float)
    yml = Path(track_yaml) if track_yaml else track_yaml_for(tid)
    if yml is None:
        raise SystemExit(f"no track YAML for track_id={tid!r}; pass --track")
    rp = replay_for_track(yml)
    s_leg, s_con = rp.station(pos, "nearest_sample"), rp.station(pos, "segment_projection")
    h_leg, e_leg = rp.road_frame(pos, s_leg, "legacy")
    h_con, e_con = rp.road_frame(pos, s_con, half_window)
    moving = speed > 2.0
    saw = _wrap_deg(h_leg - h_con)
    k_leg = rp.path_curvature(s_leg, "segment")
    k_seg, k_ct = rp.path_curvature(s_con, "segment"), rp.path_curvature(s_con, "centred_tangent", half_window)
    hf_steer = _high_pass(steer)
    rows = []
    for r in constant_curvature_stretches(kappa, speed):
        k_gt = float(np.median(kappa[r]))
        ds = np.diff(s_con[r])
        fwd = np.abs(ds) < 5.0
        if fwd.sum() < 10 or abs(ds[fwd].sum()) < 1.0:
            continue
        k = -float(np.radians(_wrap_deg(np.diff(h_con[r]))[fwd].sum()) / ds[fwd].sum())      # +left, as the GT field
        if abs(k) < 1e-4:
            continue
        st = np.abs(_wrap_deg(np.diff(rec_heading[r])))
        step = math.degrees(abs(k)) * rp.spacing
        x, y = saw[r] - saw[r].mean(), hf_steer[r]
        gain = float(x @ y / max(x @ x, 1e-12))
        rows.append({
            "t_frames": (int(r[0]), int(r[-1])), "kappa": k, "radius_m": 1.0 / abs(k), "gt_kappa_over_path_kappa": abs(k_gt) / abs(k),
            "speed_mps": float(speed[r].mean()),
            "rec_step_zero_frac": float((st < 0.02 * step).mean()), "rec_step_spacing_frac": float((np.abs(st - step) < 0.1 * step).mean()),
            "replay_vs_recorded_heading_max_deg": float(np.abs(_wrap_deg(h_leg[r] - rec_heading[r])).max()),
            "sawtooth_std_deg": float(x.std()), "sawtooth_predicted_std_deg": step / math.sqrt(12.0), "sawtooth_p2p_deg": float(np.ptp(saw[r])),
            "corr_sawtooth_hf_steer": [float(np.corrcoef(x[:len(x) - lag], y[lag:])[0, 1]) for lag in range(3)],
            "steer_per_deg": gain, "hf_steer_std": float(y.std()), "hf_steer_explained_frac": float(1.0 - np.var(y - gain * x) / max(np.var(y), 1e-12)),
            "kappa_ratio": {name: (float(np.median(kk[r]) / k), float(np.min(kk[r] / k)), float(np.max(kk[r] / k)))
                            for name, kk in (("recorded", kappa), ("legacy_replay", k_leg), ("continuous/segment", k_seg), ("continuous/centred_tangent", k_ct))},
            "offset_legacy_minus_continuous_mean_mm": float(1000.0 * (e_leg[r] - e_con[r]).mean()),
            "offset_legacy_minus_continuous_max_mm": float(1000.0 * np.abs(e_leg[r] - e_con[r]).max()),
        })
    return {
        "recording": Path(recording).name, "track_id": tid, "track_yaml": str(yml), "spacing_m": rp.spacing, "half_window": half_window,
        "half_window_legacy_m": rp.half_window("legacy"), "half_window_m": rp.half_window(half_window), "n_frames": int(n),
        "validation": {
            "heading_max_abs_deg": float(np.abs(_wrap_deg(h_leg - rec_heading))[moving].max()),
            "heading_p99_abs_deg": float(np.percentile(np.abs(_wrap_deg(h_leg - rec_heading))[moving], 99)),
            "heading_exact_frac": float((np.abs(_wrap_deg(h_leg - rec_heading))[moving] < 0.01).mean()),
            "offset_max_abs_m": float(np.abs(e_leg - rec_offset)[moving].max()),
            "offset_p99_abs_m": float(np.percentile(np.abs(e_leg - rec_offset)[moving], 99)),
            "kappa_p99_abs": float(np.percentile(np.abs(k_leg - kappa)[moving], 99)), "kappa_exact_frac": float((np.abs(k_leg - kappa)[moving] < 2e-4).mean()),
        },
        "stretches": rows, "station_legacy_m": s_leg, "station_continuous_m": s_con, "sawtooth_deg": saw,
    }


def _runs(valid: np.ndarray, gap: np.ndarray, min_frames: int = 40) -> List[np.ndarray]:
    ok = valid.copy()
    ok[1:] &= np.abs(np.diff(gap)) < 2.5
    idx = np.flatnonzero(ok)
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []
    return [r for r in runs if len(r) >= min_frames]


def _gap_residual(gap: np.ndarray, closing: np.ndarray, t: np.ndarray, spacing: float) -> Optional[dict]:
    """Quantised gap vs the integral of the recorded closing speed. The integral drifts (lane offset on arcs), so the residual is high-passed over ~1 s."""
    rows = []
    for r in _runs(gap >= 0.0, gap):
        dt = np.diff(t[r])
        integ = np.concatenate([[0.0], np.cumsum(0.5 * (closing[r][1:] + closing[r][:-1]) * dt)])
        res = _high_pass(gap[r] - integ, n=min(len(r) // 2 * 2 - 1, 25))[12:-12]
        st, cd = np.abs(np.diff(gap[r])), np.abs(closing[r][1:] * dt)
        if len(res) >= 16:
            rows.append((len(r), res, st, cd))
    if not rows:
        return None
    res, st, cd = (np.concatenate([x[k] for x in rows]) for k in (1, 2, 3))
    return {"frames": int(sum(x[0] for x in rows)), "runs": len(rows), "residual_std_m": float(res.std()), "residual_predicted_std_m": spacing / math.sqrt(6.0),
            "step_zero_frac": float((st < 0.02 * spacing).mean()), "step_spacing_frac": float((np.abs(st - spacing) < 0.1 * spacing).mean()),
            "closing_dt_p95_m": float(np.percentile(cd, 95))}


def spacing_for_track(track_id: Optional[str]) -> float:
    yml = track_yaml_for(track_id)
    return float((yaml.safe_load(open(yml)) or {}).get("sample_spacing", 1.0) or 1.0) if yml else 1.0


_PLAN_VIEW_EXCESS: Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray]] = {}


def plan_view_excess_m(track_id: Optional[str], station_3d_m: float) -> float:
    """Unity's station is the 3-D path length; the map and the stack's odometer are plan-view. The 3-D length minus the plan-view length from the
    track's start to `station_3d_m`, summed over the rebuilt centre-line's own samples (not the stack's per-segment grade table, which it checks):
    0.95 m at 2971 m of i79_nb_km37_rolling, 0.01 m at its file start. 0 on a flat track, without the track's YAML, or for an off-path station."""
    yml = track_yaml_for(track_id)
    try:
        s = float(station_3d_m)
    except (TypeError, ValueError):
        return 0.0
    if yml is None or not math.isfinite(s) or s <= 0.0:
        return 0.0
    key = (str(yml), yml.stat().st_mtime)
    if key not in _PLAN_VIEW_EXCESS:
        r = replay_for_track(yml)
        step = np.diff(r.P, axis=0)
        _PLAN_VIEW_EXCESS[key] = (r.D, np.concatenate([[0.0], np.cumsum(np.linalg.norm(step, axis=1) - np.linalg.norm(step[:, [0, 2]], axis=1))]))
    stations, excess = _PLAN_VIEW_EXCESS[key]
    return float(np.interp(s, stations, excess))


def heading_staircase(road_heading_deg: np.ndarray, kappa: np.ndarray, speed: np.ndarray, t: np.ndarray, spacing: float) -> Optional[dict]:
    """The ego staircase from recorded fields alone: on constant-κ stretches the road heading must turn by κ·v·dt every frame. The nearest-vertex
    station holds it for 1 − v·dt/spacing of the frames and then steps κ·spacing. Frames with v·dt ≥ 0.8·spacing are left out (both stations step there)."""
    frames = zero = 0
    for r in constant_curvature_stretches(kappa, speed):
        dt = np.diff(t[r])
        expected = np.degrees(np.abs(kappa[r][1:]) * speed[r][1:] * dt)
        step = np.abs(_wrap_deg(np.diff(road_heading_deg[r])))
        m = (dt > 0.0) & (speed[r][1:] * dt < 0.8 * spacing) & (expected > 1e-3)
        frames += int(m.sum()); zero += int((step[m] < 0.1 * expected[m]).sum())
    return {"frames": frames, "step_zero_frac": zero / frames} if frames >= 100 else None


def station_hold_frac(station: np.ndarray, speed: np.ndarray, t: np.ndarray, spacing: float) -> Optional[float]:
    """Share of moving frames on which the recorded station did not advance: 1 − v·dt/spacing for the nearest-vertex station, ≈ 0 for the projection.
    (Not "the station is a whole multiple of the spacing": on an arc the vertex stations are cumulative CHORDS, 608.95 m after 59 arc vertices.)"""
    dt = np.diff(t)
    m = (speed[1:] > 2.0) & (dt > 0.0) & (speed[1:] * dt < 0.8 * spacing) & (station[1:] >= 0.0) & (station[:-1] >= 0.0)
    return float((np.abs(np.diff(station))[m] < 1e-3).mean()) if m.sum() >= 100 else None


def traffic_gaps(v, spacing: float) -> Dict[str, dict]:
    """Per gap series (lane table leader / follower per lane, each reactive actor's leader gap): the residual against the integrated closing speed.
    `v` is the recording's `vehicle` group. Empty when the recording has no lane traffic table."""
    if "lane_traffic_leader_gap_m" not in v:
        return {}
    t, ego = v["unity_time"][:].astype(float), v["speed"][:].astype(float)
    lead_gap, lead_v = v["lane_traffic_leader_gap_m"][:].astype(float), v["lane_traffic_leader_speed_mps"][:].astype(float)
    fol_gap, fol_v = v["lane_traffic_follower_gap_m"][:].astype(float), v["lane_traffic_follower_speed_mps"][:].astype(float)
    act = {k: v[k][:].astype(float) for k in ("traffic_actor_leader_gap_m", "traffic_actor_leader_kind", "traffic_actor_speed_mps", "traffic_actor_idm_accel_mps2")
           if k in v}
    if not {"traffic_actor_leader_gap_m", "traffic_actor_leader_kind", "traffic_actor_speed_mps"} <= set(act):
        act = {}
    out: Dict[str, dict] = {}
    for lane in range(lead_gap.shape[1]):
        for name, gap, closing in (("leader", lead_gap[:, lane], lead_v[:, lane] - ego), ("follower", fol_gap[:, lane], ego - fol_v[:, lane])):
            r = _gap_residual(gap, closing, t, spacing)
            if r:
                out[f"lane{lane}_{name}"] = r
    if act:
        gap, kind, spd = act["traffic_actor_leader_gap_m"], act["traffic_actor_leader_kind"], act["traffic_actor_speed_mps"]
        for i in range(gap.shape[1]):
            for k, label in ((2.0, "ego"), (1.0, "actor")):
                g = np.where(kind[:, i] == k, gap[:, i], -1.0)
                leaders = [ego] if k == 2.0 else [spd[:, j] for j in range(spd.shape[1]) if j != i and (spd[:, j] >= 0.0).any()]
                best = None
                for lv in leaders:
                    r = _gap_residual(g, lv - spd[:, i], t, spacing)
                    if r and (best is None or r["residual_std_m"] < best["residual_std_m"]):
                        best = r
                if best:
                    if "traffic_actor_idm_accel_mps2" in act:
                        m = kind[:, i] == k
                        da = np.abs(np.diff(act["traffic_actor_idm_accel_mps2"][:, i]))[m[1:] & m[:-1]]
                        best["idm_accel_step_p95_mps2"] = float(np.percentile(da, 95)) if len(da) else float("nan")
                    out[f"actor{i}_led_by_{label}"] = best
    return out


def traffic_report(recording: str) -> dict:
    import h5py

    with h5py.File(recording, "r") as f:
        tid = (json.loads(f.attrs.get("metadata", "{}")).get("recording_provenance") or {}).get("track_id")
        if "lane_traffic_leader_gap_m" not in f["vehicle"]:
            raise SystemExit("no lane traffic table in this recording (pre-2026-11-14 player or no traffic)")
        spacing = spacing_for_track(tid)
        arm = int(np.median(f["vehicle/gt_station_projection_traffic"][:])) if "gt_station_projection_traffic" in f["vehicle"] else None
        gaps = traffic_gaps(f["vehicle"], spacing)
    return {"recording": Path(recording).name, "track_id": tid, "spacing_m": spacing, "traffic_station_arm": arm, "gaps": gaps}


def sweep(track_yaml: str, step: float = 0.05) -> dict:
    """Heading residual on every arc of a track for a car on the centre-line: station mode × centred-tangent half-window, detrended per arc."""
    track = yaml.safe_load(open(track_yaml))
    rp = replay_for_track(Path(track_yaml))
    segs = track.get("segments") or (track.get("track") or {}).get("segments") or []
    rows, s0 = [], 0.0
    for sg in segs:
        if sg.get("type") == "straight":
            s0 += float(sg["length"])
            continue
        R, arc = float(sg["radius"]), float(sg["radius"]) * math.radians(abs(float(sg["angle_deg"])))
        chord_scale = (2.0 * R * math.sin(rp.spacing / (2.0 * R))) / rp.spacing
        a, b = s0 * 1.0 + 3.0, s0 + arc * chord_scale - 3.0
        s0 += arc * chord_scale
        if b - a < 5.0:
            continue
        S = np.arange(a, b, step)
        pos = rp.point_at(S)
        row = {"radius_m": R, "direction": sg.get("direction"), "station_m": (a, b), "kappa_spacing_deg": math.degrees(rp.spacing / R)}
        for sm in STATION_MODES:
            st = rp.station(pos, sm)
            for hw in HALF_WINDOW_MODES:
                h = np.unwrap(np.radians(rp.road_frame(pos, st, hw)[0]))
                res = np.degrees(h - np.polyval(np.polyfit(S, h, 1), S))
                row[f"{sm}/{hw}"] = {"std_deg": float(res.std()), "p2p_deg": float(np.ptp(res))}
        rows.append(row)
    return {"track": Path(track_yaml).stem, "spacing_m": rp.spacing, "length_m": rp.total, "half_window_legacy_m": rp.half_window("legacy"),
            "half_window_spacing_half_m": rp.half_window("spacing_half"), "arcs": rows}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="recording(s), or track YAMLs with --sweep")
    ap.add_argument("--track", help="track YAML (default: from the recording's track_id)")
    ap.add_argument("--traffic", action="store_true", help="traffic gap quantisation residual")
    ap.add_argument("--sweep", action="store_true", help="per-arc heading residual by station mode and half-window (inputs = track YAMLs)")
    ap.add_argument("--half-window", choices=HALF_WINDOW_MODES, default="spacing_half", help="centred-tangent half-window of the continuous arm")
    a = ap.parse_args(argv)
    for p in a.inputs:
        if a.sweep:
            r = sweep(p)
            print(f"{r['track']}: {r['length_m']:.0f} m, spacing {r['spacing_m']} m, half-window legacy {r['half_window_legacy_m']:.2f} / spacing_half "
                  f"{r['half_window_spacing_half_m']:.2f} m — heading residual p2p (deg) per arc")
            for row in r["arcs"]:
                cells = "  ".join(f"{k} {row[k]['p2p_deg']:.4f}" for k in (f"{s}/{h}" for s in STATION_MODES for h in HALF_WINDOW_MODES))
                print(f"  R{row['radius_m']:<5.0f} {str(row['direction'])[:1]} @ {row['station_m'][0]:6.0f} m  κ·spacing {row['kappa_spacing_deg']:.3f}°  {cells}")
        elif a.traffic:
            r = traffic_report(p)
            arm = {None: "absent (legacy player)", 0: "0 nearest vertex", 1: "1 segment projection"}[r["traffic_station_arm"]]
            print(f"{r['recording']}  track={r['track_id']}  spacing {r['spacing_m']} m  traffic station arm {arm} — gap vs integrated closing speed")
            for k, g in r["gaps"].items():
                extra = f"  IDM |Δa| p95 {g['idm_accel_step_p95_mps2']:.2f} m/s²" if "idm_accel_step_p95_mps2" in g else ""
                print(f"  {k:24s} {g['frames']:5d} fr  step 0: {g['step_zero_frac']:.0%}  step = spacing: {g['step_spacing_frac']:.0%}  (closing·dt p95 "
                      f"{g['closing_dt_p95_m']:.3f} m)  residual std {g['residual_std_m']:.3f} m (two uniform ends: {g['residual_predicted_std_m']:.3f}){extra}")
        else:
            r = ego_report(p, a.track, a.half_window)
            va = r["validation"]
            print(f"{r['recording']}  track={r['track_id']}  spacing {r['spacing_m']} m  half-window {r['half_window_legacy_m']:.2f} → {r['half_window_m']:.2f} m")
            print(f"  replay vs recorded (legacy arm, moving frames): road heading |Δ| p99 {va['heading_p99_abs_deg']:.4f}° max {va['heading_max_abs_deg']:.4f}° "
                  f"(exact on {va['heading_exact_frac']:.1%}); lateral offset |Δ| p99 {va['offset_p99_abs_m'] * 1000:.1f} mm max {va['offset_max_abs_m'] * 1000:.1f} mm; "
                  f"path κ |Δ| p99 {va['kappa_p99_abs']:.5f} (within 2e-4 on {va['kappa_exact_frac']:.1%})")
            for s in r["stretches"]:
                c = s["corr_sawtooth_hf_steer"]
                print(f"  R{s['radius_m']:<5.0f} (κ_GT/κ_path {s['gt_kappa_over_path_kappa']:.2f}) v {s['speed_mps']:4.1f}  frames {s['t_frames'][0]}–{s['t_frames'][1]}: recorded step 0 {s['rec_step_zero_frac']:.0%} / "
                      f"κ·spacing {s['rec_step_spacing_frac']:.0%}; sawtooth std {s['sawtooth_std_deg']:.3f}° (pred {s['sawtooth_predicted_std_deg']:.3f}) p2p "
                      f"{s['sawtooth_p2p_deg']:.2f}°; corr(sawtooth, HF steer) lag 0/1/2 {c[0]:+.2f} {c[1]:+.2f} {c[2]:+.2f}; steer/deg {s['steer_per_deg']:+.4f}, "
                      f"explains {s['hf_steer_explained_frac']:.0%} of HF steer (std {s['hf_steer_std']:.4f}); offset Δ mean {s['offset_legacy_minus_continuous_mean_mm']:+.1f} "
                      f"max {s['offset_legacy_minus_continuous_max_mm']:.1f} mm")
                print("         path κ ÷ centre-line κ, median [min, max]: " + "  ".join(f"{k} {m:.3f} [{lo:.3f}, {hi:.3f}]" for k, (m, lo, hi) in s["kappa_ratio"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
