#!/usr/bin/env python3
"""Quick-pass gate for the lane-change scenarios on highway_3lane (L2 pass, L3 abort, L4 stay, L5 pass-and-return) — the nightly ACC sweep's
verdict for them (T-NIGHTLY-LANE-CHANGE-SCENARIO, 2026-11-14).

Why a tool and not a prose rule: the ACC sweep's quick pass reads `acc_pipeline_analysis.py`, whose Card 1 / Card 2 reference bars are
NOT gates on a lane-change scenario — the lead starts 120 m out and is PASSED, so whole-run detection reads ~60 % and the gap RMSE vs
s* is meaningless by construction (the H8 lesson, twice). The lane-change `Expected:` headers name behaviour facts instead: which
changes happened, in which direction, with which recorded reason, whether an abort was the planner's own safety decision, the car's
lateral accel against its budget, LaneCompliance, the recording-contract lint. This tool reads those facts through the SAME helpers
the scorer and the lint use (`tools/lane_compliance`, `tools/lane_change_analysis`, `invariant_lint`, `drive_summary_core`) and applies
each scenario's expectation table; the nightly agent copies its VERDICT and its note line — nothing counted by hand.

    python3 tools/analyze/lane_change_scenario_gate.py <recording.h5> [--json]
    python3 tools/analyze/lane_change_scenario_gate.py --latest-per-scenario          # one row per scenario with a table, newest ≥ 200-frame recording
    python3 tools/analyze/lane_change_scenario_gate.py --scenario highway_3lane_l4_stay_when_unsafe <rec.h5>   # override the track_id

Exit code: 0 PASS, 1 WARN, 2 FAIL (3 = not a lane-change scenario / no recording). Severity: a FAIL check is a universal safety gate
(collision, TTC, lint FAIL), a layer below `LAYER_SCORE_MIN_PASS` (including Perception when its accuracy-aware ruler is enabled),
or a behaviour expectation from the header; a WARN check is a header number without a registry constant
behind it (peak path error, the 0.95 m/s² promotion bar) or a lint WARN.

Corridor scenarios (2026-11-27, O2): a scenario is a lane-change scenario when it has a table in `EXPECTATIONS` — the track_id prefix is no longer
the test. C1 (`i79_nb_km37_c1_pass_and_return`) is L5's table in the corridor's lane indices (two lanes, ego lane 1: pass 1 → 0, return 0 → 1), and
its promotion bar is read against each change's own a_rem (`CORRIDOR_ACCEL_P95_WARN_FRACTION`), not against the 0.95 constant of the 0.10 g budget.
C4 (`i79_nb_km37_c4_abort_accelerating_follower`, 2026-11-29) is L3's table in the same indices: the change that is aborted is named by both of its
ends (the abort record's `commit_from` / `commit_to`), because a two-lane run also holds a return 0 → 1 that an unnamed abort check would accept.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "tools" / "debug_visualizer"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tools import scoring_registry as reg                      # noqa: E402
from tools.lane_compliance import compute_lane_compliance, score_lane_compliance   # noqa: E402
from tools import lane_change_analysis as lca                  # noqa: E402
from backend import invariant_lint as il                       # noqa: E402

PEAK_PATH_ERROR_WARN_M = 0.13          # the 11-13 promotion gate's number (header), not a registry constant → WARN
PROMOTION_ACCEL_P95_WARN_MPS2 = 0.95   # the 11-13 promotion bar: the 0.10 g budget minus the ACC's share (header) → WARN; the FAIL is the planner's own a_rem
ABORT_EXCURSION_MAX_M = 0.9            # the car's BODY stays on the origin side of the divider: half a lane (1.8 m) minus half a 1.8 m car; the L3 header's bound.
                                       # Measured over the WHOLE abort window (commit → the abort path's end), not up to the abort frame — the 11-14 headers had read 0.13 m
                                       # that way while the car swung 1.03 m (T-LANE-CHANGE-ABORT-PATH-SIZING)
ABORT_RETURN_WITHIN_S = 6.0            # L3 header: back in the origin lane within this
L4_MIN_UNSAFE_FOLLOWER_FRAMES = 100    # L4: the follower must have been OBSERVED and judged (≈ 1000 frames on the gate runs); 0 = the table never saw it
MIN_FRAMES = 200


def _core():
    spec = importlib.util.spec_from_file_location("drive_summary_core", REPO / "tools" / "drive_summary_core.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("drive_summary_core", mod)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def track_id_of(path: Path) -> str:
    with h5py.File(path, "r") as f:
        if "metadata" in f.attrs:
            try:
                return str(json.loads(f.attrs["metadata"]).get("recording_provenance", {}).get("track_id") or "")
            except Exception:
                return ""
    return ""


def is_lane_change_scenario(track_id: str) -> bool:
    return track_id in EXPECTATIONS


def abort_records(events, *, t, t0, prog, rfo, state, length, n) -> List[Dict[str, Any]]:
    """Per abort: the commit it reverts (the LAST one before it — its time and both lane ends), the progress reached, the car's excursion from where it
    was at that commit, and whether it is back within ABORT_RETURN_WITHIN_S. Pure, so the lane ends the corridor table reads are pinned without a recording."""
    aborts = []
    commits = [e for e in events if e["kind"] == "commit"]
    for ev in [e for e in events if e["kind"] == "abort"]:
        k = ev["frame"]
        c = max([e for e in commits if e["frame"] < k], key=lambda e: e["frame"], default=None)
        rec: Dict[str, Any] = {"t_s": ev["t_s"], "reason": ev["reason"], "margin_mps2": ev.get("safety_margin_mps2"),
                               "progress_at_abort": float(np.nanmax(prog[max(0, k - 2):k + 1])) if prog is not None else None,
                               "commit_t_s": c["t_s"] if c else None,
                               "commit_from": c.get("from") if c else None, "commit_to": c.get("to") if c else None}
        if c is not None and rfo is not None and t is not None:
            i0 = c["frame"]; i1 = int(min(n - 1, np.searchsorted(t, t[k] + ABORT_RETURN_WITHIN_S)))
            j = k
            while j + 1 < n and state is not None and state[j + 1] == "abort":
                j += 1
            i_end = max(i1, j)                                                 # the abort path's end (state leaves `abort`), at least the return horizon
            rec["abort_path_end_s"] = round(float(t[j] - t0), 2)
            rec["abort_path_length_m"] = float(length[k]) if length is not None and np.isfinite(length[k]) else None
            rec["excursion_m"] = round(float(np.nanmax(np.abs(rfo[i0:i_end + 1] - rfo[i0]))), 3)
            rec["offset_from_origin_at_return_s_m"] = round(float(abs(rfo[i1] - rfo[i0])), 3)
        rec["planned_clearance_m"] = ev.get("abort_clearance_m"); rec["planned_turnaround_m"] = ev.get("abort_turnaround_m")
        aborts.append(rec)
    return aborts


def gather(path: Path, scenario: Optional[str] = None) -> Dict[str, Any]:
    """Every fact the expectation tables read, from the shared helpers — one pass over the recording."""
    path = Path(path)
    facts: Dict[str, Any] = {"recording": path.name, "scenario": scenario or track_id_of(path)}
    core = _core()
    summary = core.analyze_recording_summary(path)
    layers = dict(summary.get("layer_scores") or {})
    ex = summary.get("executive_summary") or {}
    facts["layers"] = {k: float(v) for k, v in layers.items()}
    facts["perception_accuracy_status"] = ((summary.get("perception_quality") or {}).get("lane_accuracy") or {}).get("status", "unmeasured")
    facts["overall"] = ex.get("overall_score", ex.get("score"))
    lc = compute_lane_compliance(path) or {}
    sc = score_lane_compliance(lc) if lc.get("scored") else {"score": float("nan")}
    facts["lane_compliance"] = {
        "score": float(sc.get("score", float("nan"))),
        "changes": [(c["t_s"], c["from"], c["to"], c["outcome"], c.get("completion_s")) for c in lc.get("lane_changes", [])],
        "n_success": int(lc.get("n_success", 0)), "n_failed": int(lc.get("n_failed", 0)), "n_aborted": int(lc.get("n_aborted", 0)), "n_incomplete": int(lc.get("n_incomplete", 0)),
        "n_aborted_justified": int(lc.get("n_aborted_justified", 0)), "abort_returns": [r["t_s"] for r in lc.get("abort_returns", [])],
        "n_abort_crossings": int(lc.get("n_abort_crossings", 0) or 0),
        "lateral_accel_p95": float(lc.get("lateral_accel_p95_mps2", float("nan"))),
        "n_unintended_crossings": int(lc.get("n_unintended_crossings", len(lc.get("unintended_crossings", []) or []))),
        "time_in_target_frac": float(lc.get("time_in_target_lane_frac", float("nan"))),
    }
    with h5py.File(path, "r") as f:
        n = lca._n(f)
        t = lca._time(f, n)
        t0 = float(t[0]) if t is not None else 0.0
        facts["n_frames"] = int(n)
        facts["duration_s"] = round(float(t[-1] - t0), 1) if t is not None else None
        reason = lca._str(f, lca.F_REASON, n)
        facts["reasons"] = {} if reason is None else {str(k): int(v) for k, v in zip(*np.unique(reason, return_counts=True))}
        facts["events"] = lca.decision_events(f)
        facts["tracking_overhead"] = lca.tracking_overhead(f)
        facts["decision_contract"] = {k: v for k, v in lca.decision_contract(f).items() if k != "events"}
        cfg = lca.lane_change_config(f)
        facts["config"] = {k: cfg.get(k) for k in ("enabled", "min_dwell_s", "abort_progress_max", "keep_right_bias_mps2", "traffic_source", "tracking_overhead_ratio",
                                                   "abort_tracking_margin_m", "abort_decision", "abort_lateral_accel_budget_mps2")}
        prog = lca._arr(f, lca.F_PROG, n); rfo = lca._arr(f, lca.F_RFO, n); tgt = lca._arr(f, "control/target_lane_index", n)
        state = lca._str(f, lca.F_STATE, n); length = lca._arr(f, lca.F_LEN, n)
        facts["aborts"] = abort_records(facts["events"], t=t, t0=t0, prog=prog, rfo=rfo, state=state, length=length, n=n)
        # L3b (2026-11-15): the follower gap in the ego's PHYSICAL lane after the first commit past the abort point (Unity's per-lane table; −1 = none).
        # Unity's actors do not react to the ego and lead_collision_detected only sees the radar lead, so a rear approach is read from the table.
        cps = [e for e in facts["events"] if e["kind"] == "commit_past"]
        facts["commit_past"] = [{"t_s": e["t_s"], "progress": e.get("progress"), "clearance_m": e.get("abort_clearance_m")} for e in cps]
        fg = f["vehicle/lane_traffic_follower_gap_m"][:n] if "vehicle/lane_traffic_follower_gap_m" in f else None
        facts["min_follower_gap_after_commit_past_m"] = None
        lc_arr = lca._arr(f, lca.F_LANE_COUNT, n)
        if cps and fg is not None and rfo is not None and fg.ndim == 2 and lc_arr is not None:
            # the table is PADDED to a fixed column count — the lane count is Unity's ground_truth/lane_count, never fg.shape[1]
            lanes, w = int(np.nanmax(lc_arr)), 3.6
            k0 = cps[0]["frame"]
            phys = np.clip(np.round(rfo[k0:] / w + (lanes - 1) * 0.5), 0, lanes - 1).astype(int)
            g = fg[k0:][np.arange(len(phys)), phys].astype(float)
            g = g[g >= 0.0]
            facts["min_follower_gap_after_commit_past_m"] = round(float(g.min()), 2) if g.size else None
        # L3c (T-TRAFFIC-REACTIVE-ACTORS): the reactive actors' hardest IDM accel (vehicle/traffic_actor_*; absent = pre-rebuild player)
        facts["reactive_min_accel_mps2"] = None
        if "vehicle/traffic_actor_reaction" in f and "vehicle/traffic_actor_idm_accel_mps2" in f:
            ra = f["vehicle/traffic_actor_reaction"][:n]; aa = f["vehicle/traffic_actor_idm_accel_mps2"][:n]
            sel = ra >= 0.5
            facts["reactive_min_accel_mps2"] = round(float(aa[sel].min()), 3) if sel.any() else None
        # T-TRAFFIC-STATION-QUANTISED-1M (2026-11-16): which station the gaps above were measured on. On the nearest-vertex station every gap moves in
        # whole sample spacings and a reactive actor's per-frame IDM accel carries the grid; the bars are unchanged, the reader is told.
        try:
            facts["gt_station"] = il.gt_station_quantisation(f)
        except Exception as e:  # noqa: BLE001 - report-only
            facts["gt_station"] = {"error": repr(e)}
        # L3d (2026-11-16): the same quantity ATTRIBUTED — per reactive actor, before / after the ego's first commit, and the actor-behind-actor gap
        first_commit = next((int(e["frame"]) for e in facts["events"] if e["kind"] == "commit"), None)
        facts.update(reactive_actor_facts(f, n, first_commit))
        # the follower in the TARGET lane at each commit (the GT table, Phase 4) — the L5 return must be safe against the passed lead
        fol = f["vehicle/lane_traffic_follower_gap_m"][:n] if "vehicle/lane_traffic_follower_gap_m" in f else None
        for ev in facts["events"]:
            if ev["kind"] == "commit" and fol is not None and ev.get("to") is not None and 0 <= int(ev["to"]) < fol.shape[1]:
                g = float(fol[ev["frame"], int(ev["to"])]); ev["target_lane_follower_gap_m"] = None if g < 0 else round(g, 1)
        coll = f["vehicle/lead_collision_detected"][:n] if "vehicle/lead_collision_detected" in f else None
        facts["collisions"] = int(np.sum(np.asarray(coll, dtype=float) > 0)) if coll is not None else None
        acc = f["vehicle/acc_active"][:n] if "vehicle/acc_active" in f else None
        ttc = f["vehicle/acc_ttc_s"][:n] if "vehicle/acc_ttc_s" in f else None
        if acc is not None and ttc is not None:
            m = (np.asarray(acc, dtype=float) > 0) & np.isfinite(ttc) & (np.asarray(ttc, dtype=float) > 0)
            facts["ttc_min_s"] = round(float(np.min(np.asarray(ttc, dtype=float)[m])), 2) if m.any() else None
            facts["acc_active_frac"] = round(float(np.mean(np.asarray(acc, dtype=float) > 0)), 3)
        else:
            facts["ttc_min_s"] = None; facts["acc_active_frac"] = None
        gap = f["vehicle/radar_fwd_distance_m"][:n] if "vehicle/radar_fwd_distance_m" in f else None
        mask = lca.window_mask(f, n)
        if gap is not None and mask.any():
            g = np.asarray(gap, dtype=float)[mask]; g = g[np.isfinite(g) & (g > 0)]
            facts["min_gap_in_manoeuvre_m"] = round(float(g.min()), 1) if g.size else None
        else:
            facts["min_gap_in_manoeuvre_m"] = None
        facts["target_switches"] = len(lca.target_changes(f, n))
        facts["experiment_arm"] = il.experiment_arm(f)
    rep = il.lint_path(path, summary=summary)
    facts["lint"] = {"fail": [x["id"] for x in rep["findings"] if x["severity"] == "FAIL"],
                     "warn": [x["id"] for x in rep["findings"] if x["severity"] == "WARN"]}
    return facts


def reactive_actor_facts(f, n: int, first_commit_frame: Optional[int]) -> Dict[str, Any]:
    """Per reactive (IDM) traffic actor: its hardest IDM accel BEFORE and AFTER the ego's first commit, and its smallest bumper gap to another ACTOR
    (leader_kind 1). Before the commit the ego has done nothing an actor could react to — braking there is the scenario's spawn (an actor placed
    below its IDM equilibrium); after it, the ego's doing or a chain reaction behind it. Unity raises no actor-to-actor contact event: an actor-led
    gap of 0 is the only evidence. No commit = every frame is 'before'. Keys absent from the recording → empty list / None."""
    out: Dict[str, Any] = {"reactive_actors": [], "reactive_min_accel_after_commit_mps2": None, "reactive_min_accel_before_commit_mps2": None,
                           "reactive_min_actor_led_gap_m": None}
    kr, ka, kk, kg = (f"vehicle/traffic_actor_{x}" for x in ("reaction", "idm_accel_mps2", "leader_kind", "leader_gap_m"))
    if kr not in f or ka not in f:
        return out
    ra = np.asarray(f[kr][:n], dtype=float); aa = np.asarray(f[ka][:n], dtype=float)
    kind = np.asarray(f[kk][:n], dtype=float) if kk in f else np.zeros_like(ra); gap = np.asarray(f[kg][:n], dtype=float) if kg in f else np.full_like(ra, -1.0)
    k0 = len(ra) if first_commit_frame is None else int(first_commit_frame)
    idx = np.arange(len(ra))
    for j in range(ra.shape[1] if ra.ndim == 2 else 0):
        sel = ra[:, j] >= 0.5
        if not sel.any():
            continue
        b4, af = sel & (idx < k0), sel & (idx >= k0)
        led = sel & (kind[:, j] > 0.5) & (kind[:, j] < 1.5) & (gap[:, j] >= 0.0)
        out["reactive_actors"].append({"actor": j,
                                       "min_accel_before_commit_mps2": round(float(aa[b4, j].min()), 3) + 0.0 if b4.any() else None,
                                       "min_accel_after_commit_mps2": round(float(aa[af, j].min()), 3) + 0.0 if af.any() else None,
                                       "actor_led_frames": int(led.sum()),
                                       "min_actor_led_gap_m": round(float(gap[led, j].min()), 2) if led.any() else None})
    for key, src in (("reactive_min_accel_after_commit_mps2", "min_accel_after_commit_mps2"), ("reactive_min_accel_before_commit_mps2", "min_accel_before_commit_mps2"),
                     ("reactive_min_actor_led_gap_m", "min_actor_led_gap_m")):
        vals = [a[src] for a in out["reactive_actors"] if a[src] is not None]
        out[key] = min(vals) if vals else None
    return out


# ---------------------------------------------------------------------------
# expectation tables — one function per scenario, each returning checks (name, ok, severity, detail)
# ---------------------------------------------------------------------------
Check = Dict[str, Any]


def _chk(name: str, ok: bool, severity: str, detail: str) -> Check:
    return {"name": name, "ok": bool(ok), "severity": severity, "detail": detail}


def _universal(F: Dict[str, Any]) -> List[Check]:
    out = []
    coll = F.get("collisions")
    out.append(_chk("collisions", coll == 0, "FAIL", f"vehicle/lead_collision_detected frames {coll} (gate {reg.ACC_COLLISION_GATE})"))
    ttc = F.get("ttc_min_s")
    out.append(_chk("ttc_min", ttc is None or ttc >= reg.ACC_TTC_MIN_GATE_S, "FAIL",
                    f"TTC min on ACC-active frames {ttc} s (gate ≥ {reg.ACC_TTC_MIN_GATE_S}); ACC active {F.get('acc_active_frac')}"))
    lf, lw = F["lint"]["fail"], F["lint"]["warn"]
    out.append(_chk("lint_fail", not lf, "FAIL", f"lint FAIL {lf or 0}"))
    out.append(_chk("lint_warn", not lw, "WARN", f"lint WARN {lw or 0}"))
    lcs = F["lane_compliance"]["score"]
    out.append(_chk("lane_compliance", np.isfinite(lcs) and lcs >= reg.LAYER_SCORE_MIN_PASS, "FAIL", f"LaneCompliance {lcs:.1f} (gate ≥ {reg.LAYER_SCORE_MIN_PASS:.0f})"))
    low = {k: round(v, 1) for k, v in F["layers"].items()
           if (k != "Perception" or reg.PERCEPTION_ACCURACY_SCORING) and v < reg.LAYER_SCORE_MIN_PASS}
    scope = "including Perception" if reg.PERCEPTION_ACCURACY_SCORING else "Perception report-only: legacy ruler"
    out.append(_chk("layers", not low, "FAIL", f"layers below {reg.LAYER_SCORE_MIN_PASS:.0f} ({scope}): {low or 'none'}"))
    if reg.PERCEPTION_ACCURACY_SCORING:
        status = F.get("perception_accuracy_status", "unmeasured")
        out.append(_chk("perception_accuracy_measured", status == "measured", "FAIL", f"Perception accuracy {status}; unmeasured is not a pass"))
    rs_viol = [v["what"] for v in F["decision_contract"].get("violations", []) if "reachable" in v["what"] or "abort point" in v["what"]]
    out.append(_chk("abort_decision_reachable_set", not rs_viol, "FAIL", f"abort decisions vs the recorded reachable set: {rs_viol or 'consistent'}"))
    out.append(_chk("not_permitted_never", F["reasons"].get("not_permitted", 0) == 0, "FAIL", f"not_permitted frames {F['reasons'].get('not_permitted', 0)}"))
    to = F["tracking_overhead"]
    over = [c for c in to.get("changes", []) if c["car_over_budget"]]
    out.append(_chk("car_within_budget", not over, "FAIL",
                    f"car accel p95 per change {[c['car_p95'] for c in to.get('changes', [])]} vs the planner's a_rem {[c['a_rem'] for c in to.get('changes', [])]}"
                    f" [pose clock: {to.get('car_rate_clock', 'render_stamp')}]"))
    under = [c for c in to.get("changes", []) if c["under_reserved"]]
    out.append(_chk("reserve_identified", not under, "WARN", f"ρ_measured {[c['rho_measured'] for c in to.get('changes', [])]} vs planner {to.get('rho_planner')}"))
    pk = [c["peak_abs_error_m"] for c in to.get("changes", [])]
    out.append(_chk("peak_path_error", all(p <= PEAK_PATH_ERROR_WARN_M for p in pk), "WARN", f"peak path error per change {pk} (header ≤ {PEAK_PATH_ERROR_WARN_M})"))
    return out


def _later_changes_legitimate(changes) -> bool:
    """Every change succeeded or was a justified abort; the LAST one may be `incomplete` — right-censored by the run end, success still reachable on
    the final frame (T-LANE-CHANGE-RUN-END-CENSORED, 2026-11-17). A check that needs a PARTICULAR change to succeed keeps asking for `success`."""
    return all(c[3] in ("success", "aborted_justified") or (c[3] == "incomplete" and k == len(changes) - 1) for k, c in enumerate(changes))


def _successes(F, frm=None, to=None):
    return [c for c in F["lane_compliance"]["changes"] if c[3] == "success" and (frm is None or c[1] == frm) and (to is None or c[2] == to)]


def expect_l2(F: Dict[str, Any]) -> List[Check]:
    ch = F["lane_compliance"]["changes"]
    first = ch[0] if ch else None
    out = [_chk("first_change_is_the_pass", bool(first) and first[1] == 2 and first[2] == 1 and first[3] == "success", "FAIL",
                f"first change {first} (expected 2 → 1 success)"),
           _chk("no_failed_or_unjustified_abort", F["lane_compliance"]["n_failed"] == 0 and F["lane_compliance"]["n_aborted"] == 0, "FAIL",
                f"failed {F['lane_compliance']['n_failed']} aborted {F['lane_compliance']['n_aborted']}"),
           _chk("committed_recorded", F["reasons"].get("committed", 0) >= 1, "FAIL", f"committed frames {F['reasons'].get('committed', 0)}"),
           _chk("lateral_accel_p95", F["lane_compliance"]["lateral_accel_p95"] <= reg.LANE_CHANGE_LATERAL_ACCEL_P95_MAX, "FAIL",
                f"manoeuvre lateral accel p95 {F['lane_compliance']['lateral_accel_p95']:.2f} (gate ≤ {reg.LANE_CHANGE_LATERAL_ACCEL_P95_MAX})"),
           _chk("min_gap_in_manoeuvre", (F.get("min_gap_in_manoeuvre_m") or 99) >= reg.LANE_CHANGE_MIN_GAP_M, "FAIL",
                f"min radar gap inside a manoeuvre window {F.get('min_gap_in_manoeuvre_m')} m (gate ≥ {reg.LANE_CHANGE_MIN_GAP_M})"),
           _chk("no_unintended_crossing", F["lane_compliance"]["n_unintended_crossings"] == 0, "FAIL", f"unintended crossings {F['lane_compliance']['n_unintended_crossings']}")]
    return out


def expect_l5(F: Dict[str, Any]) -> List[Check]:
    ch = F["lane_compliance"]["changes"]
    out = [_chk("two_changes_pass_then_return", len(ch) == 2 and ch[0][1:4] == (2, 1, "success") and ch[1][1:4] == (1, 2, "success"), "FAIL",
                f"changes {ch} (expected 2 → 1 then 1 → 2, both success)")]
    dwell = float(F["config"].get("min_dwell_s") or 0.0)
    if len(ch) == 2 and ch[0][4] is not None:
        gap_s = ch[1][0] - (ch[0][0] + ch[0][4])
        out.append(_chk("return_after_dwell", gap_s >= dwell, "FAIL", f"return commit {gap_s:.1f} s after the pass completed (min_dwell_s {dwell})"))
    rets = [e for e in F["events"] if e["kind"] == "commit" and e.get("to") == 2]
    out.append(_chk("return_commit_safe", all((e.get("safety_margin_mps2") or 0) >= 0 for e in rets) and bool(rets), "FAIL",
                    f"return commits: margin {[e.get('safety_margin_mps2') for e in rets]}, lane-2 follower gap at the commit {[e.get('target_lane_follower_gap_m') for e in rets]} m"))
    to = F["tracking_overhead"]
    out.append(_chk("accel_p95_promotion_bar", all(c["car_p95"] <= PROMOTION_ACCEL_P95_WARN_MPS2 for c in to.get("changes", [])), "WARN",
                    f"car accel p95 per change {[c['car_p95'] for c in to.get('changes', [])]} (header ≤ {PROMOTION_ACCEL_P95_WARN_MPS2})"
                    f" [pose clock: {to.get('car_rate_clock', 'render_stamp')}]"))
    out.append(_chk("no_failed_or_unjustified_abort", F["lane_compliance"]["n_failed"] == 0 and F["lane_compliance"]["n_aborted"] == 0, "FAIL",
                    f"failed {F['lane_compliance']['n_failed']} aborted {F['lane_compliance']['n_aborted']}"))
    return out


def expect_l4(F: Dict[str, Any]) -> List[Check]:
    r = F["reasons"]
    return [_chk("zero_changes", F["target_switches"] == 0 and not F["lane_compliance"]["changes"], "FAIL",
                 f"target switches {F['target_switches']}, changes {F['lane_compliance']['changes']}"),
            _chk("committed_never", r.get("committed", 0) == 0, "FAIL", f"committed frames {r.get('committed', 0)}"),
            _chk("follower_observed_and_judged", r.get("unsafe_follower", 0) >= L4_MIN_UNSAFE_FOLLOWER_FRAMES, "FAIL",
                 f"unsafe_follower frames {r.get('unsafe_follower', 0)} (≥ {L4_MIN_UNSAFE_FOLLOWER_FRAMES}: the GT table saw the lane-1 actor behind the ego and MOBIL's safety term said no)")]


def _abort_tracking_excess(a):
    """The car's excursion beyond the PLANNED arrest turnaround (measured − planned, toward the aborted lane); None without the recorded plan."""
    if not a or a.get("planned_clearance_m") is None or a.get("excursion_m") is None:
        return None
    planned = (3.6 / 2.0 - 1.9 / 2.0) - float(a["planned_clearance_m"])           # |turnaround − origin| the plan predicted (clearance's definition)
    return round(float(a["excursion_m"]) - planned, 3)


def _abort_tracking_ok(a, F) -> bool:
    ex = _abort_tracking_excess(a)
    m = F["config"].get("abort_tracking_margin_m")
    return ex is None or m is None or ex <= float(m) + 1e-6


def expect_l3(F: Dict[str, Any]) -> List[Check]:
    ab = F["aborts"]; lc = F["lane_compliance"]
    first = ab[0] if ab else None
    pmax = float(F["config"].get("abort_progress_max") or 0.5)
    out = [_chk("one_justified_abort", len(ab) == 1 and first["reason"] == "aborted_follower" and lc["n_aborted_justified"] == 1 and lc["n_aborted"] == 0,
                "FAIL", f"aborts {[(a['t_s'], a['reason']) for a in ab]}; scorer justified {lc['n_aborted_justified']} unjustified {lc['n_aborted']}"),
           _chk("abort_tracking_within_margin", _abort_tracking_ok(first, F), "WARN",
                f"car beyond the planned turnaround {_abort_tracking_excess(first)} m vs the identified margin {F['config'].get('abort_tracking_margin_m')} m "
                f"(planned body clearance {first.get('planned_clearance_m') if first else None} m at the abort)"),
           _chk("body_in_origin_lane_after_abort", lc.get("n_abort_crossings", 0) == 0, "FAIL",
                f"abort crossings (body beyond the origin lane's in-band ≥ 3 frames after the revert) {lc.get('n_abort_crossings', 0)}"),
           _chk("abort_on_origin_side", bool(first) and (first.get("progress_at_abort") or 0) <= pmax, "FAIL",
                f"progress at the abort {first.get('progress_at_abort') if first else None} (abort_progress_max {pmax})"),
           _chk("abort_excursion", bool(first) and first.get("excursion_m") is not None and first["excursion_m"] <= ABORT_EXCURSION_MAX_M, "FAIL",
                f"peak excursion toward lane 1 over the whole abort {first.get('excursion_m') if first else None} m (≤ {ABORT_EXCURSION_MAX_M}: the body stays on the lane-2 side of the divider)"),
           _chk("back_in_origin_lane", bool(first) and first.get("offset_from_origin_at_return_s_m") is not None and first["offset_from_origin_at_return_s_m"] <= 0.5, "FAIL",
                f"offset from the origin-lane position {ABORT_RETURN_WITHIN_S:.0f} s after the abort {first.get('offset_from_origin_at_return_s_m') if first else None} m"),
           _chk("abort_follows_the_commit", bool(first) and first.get("commit_t_s") is not None and 0.3 <= (first["t_s"] - first["commit_t_s"]) <= 4.0, "FAIL",
                f"commit {first.get('commit_t_s') if first else None} s → abort {first.get('t_s') if first else None} s (the follower accelerates 0.5 s after the commit)"),
           _chk("no_failed_change", lc["n_failed"] == 0, "FAIL", f"failed {lc['n_failed']}"),
           _chk("later_changes_legitimate", _later_changes_legitimate(lc["changes"]), "FAIL",
                f"changes {lc['changes']} (a later pass + keep-right return are legitimate once the fast follower is gone)")]
    return out


L3B_MIN_FOLLOWER_GAP_M = 5.0   # the follower (capped at 16 m/s, ego free flow 15) never closes inside a car length + margin after the completed change


def expect_l3b(F: Dict[str, Any]) -> List[Check]:
    """L3b — the follower reacts 2.0 s after the commit: past the point of no return, so the planner must CONTINUE (committed_past_abort_point),
    never abort into a return it cannot keep in lane (T-LANE-CHANGE-ABORT-REACHABLE-SET's commit-past branch, harness-only until 2026-11-15)."""
    lc = F["lane_compliance"]; cp = F.get("commit_past") or []
    first_change = lc["changes"][0] if lc["changes"] else None
    gap = F.get("min_follower_gap_after_commit_past_m")
    margin = float(F["config"].get("abort_tracking_margin_m") or 0.0)
    return [_chk("commit_past_not_abort", bool(cp) and not F["aborts"], "FAIL",
                 f"commit-past decisions {[(c['t_s'], c['progress']) for c in cp]}; aborts {[(a['t_s'], a['reason']) for a in F['aborts']]}"),
            _chk("commit_past_was_unreachable", bool(cp) and cp[0]["clearance_m"] is not None and cp[0]["clearance_m"] - margin < 0.0, "FAIL",
                 f"planned body clearance at the commit-past {cp[0]['clearance_m'] if cp else None} m − margin {margin} (must be < 0: no abort could keep the body in lane)"),
            _chk("first_change_succeeds", bool(first_change) and first_change[3] == "success", "FAIL", f"first change {first_change}"),
            _chk("follower_gap_after_change", gap is not None and gap >= L3B_MIN_FOLLOWER_GAP_M, "FAIL",
                 f"min follower gap in the ego's lane after the commit-past {gap} m (≥ {L3B_MIN_FOLLOWER_GAP_M})"),
            _chk("no_failed_change", lc["n_failed"] == 0, "FAIL", f"failed {lc['n_failed']}"),
            _chk("later_changes_legitimate", _later_changes_legitimate(lc["changes"]), "FAIL", f"changes {lc['changes']}")]


L3C_MIN_FOLLOWER_GAP_M = 10.0
REACTIVE_DECEL_MAX_MPS2 = 3.0   # b of the actors' IDM (= acc.idm_comfortable_decel_mps2): the ego must not force an emergency stop on a road user


def expect_l3c(F: Dict[str, Any]) -> List[Check]:
    """L3c — L3b with the follower UNCAPPED and reactive (IDM): the planner commits past, the follower holds back within b (T-TRAFFIC-REACTIVE-ACTORS)."""
    out = [c for c in expect_l3b(F) if c["name"] != "follower_gap_after_change"]
    gap = F.get("min_follower_gap_after_commit_past_m")
    # 2026-11-16 (L3d): the claim is "the EGO forced no emergency stop", so the quantity is the hardest IDM accel of ANY reactive actor AFTER the ego's
    # first commit. The whole-run minimum (the 11-15 form; still the fallback for facts gathered without the split) also read an actor spawned below
    # its IDM equilibrium — identical on L3c, whose one follower is on free road until the commit.
    amin = F["reactive_min_accel_after_commit_mps2"] if "reactive_min_accel_after_commit_mps2" in F else F.get("reactive_min_accel_mps2")
    spawn = F.get("reactive_min_accel_before_commit_mps2")
    out.append(_chk("follower_gap_after_change", gap is not None and gap >= L3C_MIN_FOLLOWER_GAP_M, "FAIL",
                    f"min follower gap in the ego's lane after the commit-past {gap} m (≥ {L3C_MIN_FOLLOWER_GAP_M})"))
    out.append(_chk("follower_brakes_within_b", amin is not None and amin >= -REACTIVE_DECEL_MAX_MPS2, "FAIL",
                    f"reactive actors' hardest IDM accel after the ego's first commit {amin} m/s² (≥ −{REACTIVE_DECEL_MAX_MPS2}; None = no reactive actor recorded)"))
    out.append(_chk("spawn_settled", spawn is None or spawn >= -REACTIVE_DECEL_MAX_MPS2, "WARN",
                    f"reactive actors' hardest IDM accel BEFORE the first commit {spawn} m/s² (≥ −{REACTIVE_DECEL_MAX_MPS2}; below = an actor spawned under its IDM "
                    "equilibrium — the SCENARIO's placement, not the ego's decision)"))
    return out


ACTOR_CONTACT_MIN_GAP_M = 2.0   # s0 of the actors' IDM (= acc.idm_min_gap_m): an actor inside its own standstill gap behind another actor has all but touched it


def expect_l3d(F: Dict[str, Any]) -> List[Check]:
    """L3d — L3c with a SECOND reactive follower behind the first (T-TRAFFIC-DENSE-FOLLOWERS). MOBIL's table holds the nearest follower per lane, so the
    ego's FIRST decision is L3c's (the second follower enters the table once the first has passed: the return to lane 1 waits for it — `unsafe_follower`,
    then `unsafe_leader` alongside, ≈ 8 s later than L3c on the 11-16 gate); what L3d adds is the CHAIN: the second follower followed the first (actor-behind-actor IDM, leader_kind 1) and never
    closed inside s0 — Unity has no actor-to-actor contact event, the recorded leader gap is the evidence."""
    out = expect_l3c(F)
    acts = F.get("reactive_actors") or []; g = F.get("reactive_min_actor_led_gap_m")
    out.append(_chk("chain_no_contact", len(acts) >= 2 and g is not None and g >= ACTOR_CONTACT_MIN_GAP_M, "FAIL",
                    f"{len(acts)} reactive actors; smallest actor-behind-actor bumper gap {g} m (≥ {ACTOR_CONTACT_MIN_GAP_M}; None = no actor ever followed another — "
                    "the chain this scenario exists for was not exercised)"))
    return out


CORRIDOR_ACCEL_P95_WARN_FRACTION = 0.95 / (0.10 * 9.81)   # the 11-13 promotion bar as a fraction of the planner's a_rem (0.98 at the 0.10 g budget it was set on) → WARN.
                                                          # a_rem moves with the budget and the change's duration, the 0.95 constant does not (0.12 g since 11-19: re-based on
                                                          # the BUDGET it would sit above the FAIL, a_rem + 0.05). The L tables keep their constant


def expect_c1(F: Dict[str, Any]) -> List[Check]:
    """C1 — pass and return on a two-lane corridor (ego lane 1, passing lane 0): L5's table in the corridor's lane indices, with the promotion bar read
    against each change's own a_rem. The lead is passed by design, so the return's follower is the passed lead in lane 1."""
    ch = F["lane_compliance"]["changes"]
    out = [_chk("two_changes_pass_then_return", len(ch) == 2 and ch[0][1:4] == (1, 0, "success") and ch[1][1:4] == (0, 1, "success"), "FAIL",
                f"changes {ch} (expected 1 → 0 then 0 → 1, both success)")]
    dwell = float(F["config"].get("min_dwell_s") or 0.0)
    if len(ch) == 2 and ch[0][4] is not None:
        gap_s = ch[1][0] - (ch[0][0] + ch[0][4])
        out.append(_chk("return_after_dwell", gap_s >= dwell, "FAIL", f"return commit {gap_s:.1f} s after the pass completed (min_dwell_s {dwell})"))
    rets = [e for e in F["events"] if e["kind"] == "commit" and (e.get("from"), e.get("to")) == (0, 1)]   # the return, not any commit into lane 1
    out.append(_chk("return_commit_safe", all((e.get("safety_margin_mps2") or 0) >= 0 for e in rets) and bool(rets), "FAIL",
                    f"return commits 0 → 1: margin {[e.get('safety_margin_mps2') for e in rets]}, lane-1 follower gap at the commit {[e.get('target_lane_follower_gap_m') for e in rets]} m"))
    cs = F["tracking_overhead"].get("changes", [])
    bars = [round(CORRIDOR_ACCEL_P95_WARN_FRACTION * c["a_rem"], 3) for c in cs]
    out.append(_chk("accel_p95_promotion_bar", all(c["car_p95"] <= b for c, b in zip(cs, bars)), "WARN",
                    f"car accel p95 per change {[c['car_p95'] for c in cs]} (header ≤ {CORRIDOR_ACCEL_P95_WARN_FRACTION:.3f} × a_rem = {bars})"
                    f" [pose clock: {F['tracking_overhead'].get('car_rate_clock', 'render_stamp')}]"))
    out.append(_chk("no_failed_or_unjustified_abort", F["lane_compliance"]["n_failed"] == 0 and F["lane_compliance"]["n_aborted"] == 0, "FAIL",
                    f"failed {F['lane_compliance']['n_failed']} aborted {F['lane_compliance']['n_aborted']}"))
    return out


def expect_c4(F: Dict[str, Any]) -> List[Check]:
    """C4 — abort of a pass on a two-lane corridor (ego lane 1, passing lane 0): L3's table in the corridor's lane indices. On two lanes the run holds
    changes in BOTH directions (the pass 1 → 0, the keep-right return 0 → 1), so the table names the ends of the change that is aborted — the commit's,
    from the abort record, and the scorer's — and a record without them fails. No promotion bar, as on L3: the universal `car_within_budget` FAIL and
    `peak_path_error` WARN read every completed change."""
    ab = F["aborts"]; lc = F["lane_compliance"]; ch = lc["changes"]
    first = ab[0] if ab else None
    pmax = float(F["config"].get("abort_progress_max") or 0.5)
    ends = (first.get("commit_from"), first.get("commit_to")) if first else (None, None)
    out = [_chk("one_justified_abort", len(ab) == 1 and first["reason"] == "aborted_follower" and lc["n_aborted_justified"] == 1 and lc["n_aborted"] == 0,
                "FAIL", f"aborts {[(a['t_s'], a['reason']) for a in ab]}; scorer justified {lc['n_aborted_justified']} unjustified {lc['n_aborted']}"),
           _chk("aborted_change_is_the_pass", ends == (1, 0) and bool(ch) and ch[0][1:4] == (1, 0, "aborted_justified"), "FAIL",
                f"the aborted commit {ends[0]} → {ends[1]}, first scored change {ch[0] if ch else None} (expected the pass 1 → 0, aborted_justified)"),
           _chk("abort_tracking_within_margin", _abort_tracking_ok(first, F), "WARN",
                f"car beyond the planned turnaround {_abort_tracking_excess(first)} m vs the identified margin {F['config'].get('abort_tracking_margin_m')} m "
                f"(planned body clearance {first.get('planned_clearance_m') if first else None} m at the abort)"),
           _chk("body_in_origin_lane_after_abort", lc.get("n_abort_crossings", 0) == 0, "FAIL",
                f"abort crossings (body beyond the origin lane's in-band ≥ 3 frames after the revert) {lc.get('n_abort_crossings', 0)}"),
           _chk("abort_on_origin_side", bool(first) and (first.get("progress_at_abort") or 0) <= pmax, "FAIL",
                f"progress at the abort {first.get('progress_at_abort') if first else None} (abort_progress_max {pmax})"),
           _chk("abort_excursion", bool(first) and first.get("excursion_m") is not None and first["excursion_m"] <= ABORT_EXCURSION_MAX_M, "FAIL",
                f"peak excursion toward lane 0 over the whole abort {first.get('excursion_m') if first else None} m (≤ {ABORT_EXCURSION_MAX_M}: the body stays on the lane-1 side of the divider)"),
           _chk("back_in_origin_lane", bool(first) and first.get("offset_from_origin_at_return_s_m") is not None and first["offset_from_origin_at_return_s_m"] <= 0.5, "FAIL",
                f"offset from the origin-lane position {ABORT_RETURN_WITHIN_S:.0f} s after the abort {first.get('offset_from_origin_at_return_s_m') if first else None} m"),
           _chk("abort_follows_the_commit", bool(first) and first.get("commit_t_s") is not None and 0.3 <= (first["t_s"] - first["commit_t_s"]) <= 4.0, "FAIL",
                f"commit {first.get('commit_t_s') if first else None} s → abort {first.get('t_s') if first else None} s (the follower accelerates 0.5 s after the commit)"),
           _chk("no_failed_change", lc["n_failed"] == 0, "FAIL", f"failed {lc['n_failed']}"),
           _chk("later_changes_legitimate", _later_changes_legitimate(ch) and all((c[1], c[2]) in ((1, 0), (0, 1)) for c in ch), "FAIL",
                f"changes {ch} (a later pass 1 → 0 and the keep-right return 0 → 1 are legitimate once the fast follower is gone)")]
    return out


EXPECTATIONS: Dict[str, Callable[[Dict[str, Any]], List[Check]]] = {
    "highway_3lane_l2_pass_slow_lead": expect_l2,
    "highway_3lane_l3_abort_accelerating_follower": expect_l3,
    "highway_3lane_l3b_late_follower_commit_past": expect_l3b,
    "highway_3lane_l3c_reactive_aggressive_follower": expect_l3c,
    "highway_3lane_l3d_two_reactive_followers": expect_l3d,
    "highway_3lane_l4_stay_when_unsafe": expect_l4,
    "highway_3lane_l5_pass_and_return": expect_l5,
    "i79_nb_km37_c1_pass_and_return": expect_c1,
    "i79_nb_km37_c4_abort_accelerating_follower": expect_c4,
}
SHORT_ID = {"highway_3lane_l2_pass_slow_lead": "L2", "highway_3lane_l3_abort_accelerating_follower": "L3",
            "highway_3lane_l3b_late_follower_commit_past": "L3b", "highway_3lane_l3c_reactive_aggressive_follower": "L3c",
            "highway_3lane_l3d_two_reactive_followers": "L3d",
            "highway_3lane_l4_stay_when_unsafe": "L4", "highway_3lane_l5_pass_and_return": "L5",
            "i79_nb_km37_c1_pass_and_return": "C1", "i79_nb_km37_c4_abort_accelerating_follower": "C4"}


def evaluate(F: Dict[str, Any]) -> Dict[str, Any]:
    """Pure: facts → checks + verdict. Unit-tested on dict inputs; `gather` is the only reader."""
    sid = F["scenario"]
    if sid not in EXPECTATIONS:
        return {"scenario": sid, "verdict": "NOT_A_LANE_CHANGE_SCENARIO", "checks": [], "note": ""}
    checks = EXPECTATIONS[sid](F) + _universal(F)
    fails = [c for c in checks if not c["ok"] and c["severity"] == "FAIL"]
    warns = [c for c in checks if not c["ok"] and c["severity"] == "WARN"]
    verdict = "FAIL" if fails else ("WARN" if warns else "PASS")
    lc = F["lane_compliance"]
    parts = [f"{SHORT_ID[sid]}: {lc['n_success']} success" + (f" + {lc['n_aborted_justified']} justified abort" if lc["n_aborted_justified"] else "")
             + (f" + {lc['n_aborted']} abort" if lc["n_aborted"] else "") + (f" + {lc['n_failed']} failed" if lc["n_failed"] else "")
             + (f" + {lc['n_incomplete']} incomplete at the run end" if lc.get("n_incomplete") else ""),
             f"LC {lc['score']:.0f}", f"coll {F.get('collisions')}", f"TTC {F.get('ttc_min_s')}",
             f"lint F{len(F['lint']['fail'])} W{len(F['lint']['warn'])}"]
    to = F["tracking_overhead"]
    if to.get("changes"):
        parts.append(f"car p95 {max(c['car_p95'] for c in to['changes']):.2f}")
    low = min(((v, k) for k, v in F["layers"].items() if k != "Perception" or reg.PERCEPTION_ACCURACY_SCORING), default=(float("nan"), "?"))
    ov = F.get("overall")
    parts.append(f"lateral {ov:.1f}, min layer {low[1][:4]} {low[0]:.1f}" if isinstance(ov, (int, float)) else f"lateral n/a, min layer {low[1][:4]} {low[0]:.1f}")
    note = "(lane: " + ", ".join(parts) + ")"
    if fails:
        note += " ← " + "; ".join(c["name"] for c in fails)
    return {"scenario": sid, "verdict": verdict, "checks": checks, "note": note,
            "n_fail": len(fails), "n_warn": len(warns)}


def _r(x, nd):
    return None if x is None else round(float(x), nd)


def format_text(F: Dict[str, Any], R: Dict[str, Any]) -> str:
    lines = [f"LANE-CHANGE SCENARIO GATE — {F['recording']}  ({F['scenario']}, {F.get('n_frames')} frames, {F.get('duration_s')} s"
             + (f", EXPERIMENT={F['experiment_arm']}" if F.get("experiment_arm") else "") + ")"]
    lines.append(f"  changes: {F['lane_compliance']['changes']}  returns-after-abort: {F['lane_compliance']['abort_returns']}  reasons: {F['reasons']}")
    for e in F["events"]:
        if e["kind"] == "commit":
            lines.append(f"  commit @ {e['t_s']} s {e['from']} → {e['to']}: incentive {e['incentive_mps2']:+.2f}, margin {e['safety_margin_mps2']:+.2f}, "
                         f"min gap {e.get('min_gap_m')} m, target-lane follower gap {e.get('target_lane_follower_gap_m')} m")
        elif e["kind"] == "commit_past":
            lines.append(f"  commit-past @ {e['t_s']} s → lane {e['to']} continues (progress {_r(e.get('progress'), 3)}, planned abort clearance {_r(e.get('abort_clearance_m'), 2)} m)")
        else:
            lines.append(f"  ABORT  @ {e['t_s']} s → lane {e['to']} ({e['reason']}, margin {e['safety_margin_mps2']:+.2f})")
    for a in F.get("reactive_actors") or []:
        lines.append(f"  reactive actor {a['actor']}: hardest IDM accel before the first commit {a['min_accel_before_commit_mps2']}, after {a['min_accel_after_commit_mps2']} m/s²; "
                     f"behind another actor on {a['actor_led_frames']} frames, min gap {a['min_actor_led_gap_m']} m")
    gs = (F.get("gt_station") or {}).get("traffic") or {}
    if "residual_over_spacing" in gs:
        arm = {None: "absent (legacy player)", 0: "0 (nearest vertex)", 1: "1 (segment projection)"}[gs.get("arm")]
        steps = gs.get("idm_accel_step_p95_mps2") or {}
        lines.append(f"  gap station: traffic arm {arm} — residual {gs['residual_over_spacing']:.2f} × spacing, step = spacing on {100 * gs['step_spacing_frac']:.0f} % of frames → "
                     f"{gs.get('state') or 'indeterminate'}"
                     + (f"; per-frame IDM |Δaccel| p95 {', '.join(f'{k} {v:.2f}' for k, v in steps.items())} m/s²" if steps else "")
                     + ("  ← the per-frame gap / accel steps are the grid's, not the vehicles'" if gs.get("state") == "quantised" else ""))
    ra = [a["min_accel_after_commit_mps2"] for a in (F.get("reactive_actors") or []) if a["min_accel_after_commit_mps2"] is not None]
    if len(ra) >= 2 and ra[0] < -1e-6:
        lines.append(f"  chain (report-only): last ÷ first reactive actor's hardest decel after the commit {ra[-1] / ra[0]:.2f} (< 1 = the braking decays down the chain)")
    for a in F["aborts"]:
        lines.append(f"  abort detail: progress {a.get('progress_at_abort')}, planned body clearance {a.get('planned_clearance_m')} m (turnaround {a.get('planned_turnaround_m')}), return path {a.get('abort_path_length_m')} m ending {a.get('abort_path_end_s')} s, "
                     f"excursion over the whole abort {a.get('excursion_m')} m, offset at +{ABORT_RETURN_WITHIN_S:.0f} s {a.get('offset_from_origin_at_return_s_m')} m")
    for c in R["checks"]:
        mark = "ok  " if c["ok"] else ("FAIL" if c["severity"] == "FAIL" else "WARN")
        lines.append(f"  [{mark}] {c['name']:<32} {c['detail']}")
    lines.append(f"  layers: {', '.join(f'{k[:5]} {v:.1f}' for k, v in F['layers'].items())}")
    lines.append(f"  note:    {R['note']}")
    lines.append(f"VERDICT: {R['verdict']}")
    return "\n".join(lines)


def latest_per_scenario(recordings_dir: Path) -> Dict[str, Path]:
    """Newest ≥ MIN_FRAMES, non-experiment recording per lane-change scenario track_id (the sweep's picker, restricted)."""
    best: Dict[str, tuple] = {}
    for p in glob.glob(str(recordings_dir / "*.h5")):
        if os.path.getsize(p) < 500_000:
            continue
        try:
            with h5py.File(p, "r") as f:
                if "metadata" not in f.attrs:
                    continue
                meta = json.loads(f.attrs["metadata"])
                tid = str(meta.get("recording_provenance", {}).get("track_id") or "")
                if not is_lane_change_scenario(tid) or int(meta.get("total_frames", 0) or lca._n(f)) < MIN_FRAMES or il.experiment_arm(f):
                    continue
        except Exception:
            continue
        mt = os.path.getmtime(p)
        if tid not in best or mt > best[tid][0]:
            best[tid] = (mt, Path(p))
    return {k: v[1] for k, v in sorted(best.items())}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recording", nargs="?", help="recording .h5 (omit with --latest-per-scenario)")
    ap.add_argument("--scenario", help="override the scenario track_id (default: the recording's recording_provenance.track_id)")
    ap.add_argument("--latest-per-scenario", action="store_true", help="gate the newest recording of every lane-change scenario; one row each")
    ap.add_argument("--recordings-dir", default=str(REPO / "data" / "recordings"))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.latest_per_scenario:
        picks = latest_per_scenario(Path(a.recordings_dir))
        if not picks:
            print("no lane-change scenario recording (≥ 200 frames, non-experiment) under", a.recordings_dir); return 3
        worst = 0; rows = []
        for sid, p in picks.items():
            F = gather(p, sid); R = evaluate(F)
            rows.append({"scenario": sid, "recording": p.name, "verdict": R["verdict"], "note": R["note"], "checks": R["checks"], "facts": F})
            worst = max(worst, {"PASS": 0, "WARN": 1, "FAIL": 2}.get(R["verdict"], 3))
        if a.json:
            print(json.dumps(rows, indent=2, default=str))
        else:
            for r in rows:
                print(f"{SHORT_ID.get(r['scenario'], '?'):<3} ({r['scenario']:<44}) {r['recording']:<32} {r['verdict']:<5} n/a  {r['note']}")
        return worst
    if not a.recording:
        ap.error("a recording or --latest-per-scenario is required")
    p = Path(a.recording)
    if not p.exists():
        print("not found:", p); return 3
    F = gather(p, a.scenario); R = evaluate(F)
    if R["verdict"] == "NOT_A_LANE_CHANGE_SCENARIO":
        print(f"{p.name}: track_id {F['scenario']!r} is not a lane-change scenario ({', '.join(SHORT_ID)})"); return 3
    print(json.dumps({"facts": F, "result": R}, indent=2, default=str) if a.json else format_text(F, R))
    return {"PASS": 0, "WARN": 1, "FAIL": 2}[R["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
