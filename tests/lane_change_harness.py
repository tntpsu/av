"""Lane-change closed-loop harness (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12) — no Unity.

Closes BOTH loops around the production behaviour layer on a straight N-lane road:
  * longitudinal — the ACC harness's point-mass plant with the production ACCController + LongitudinalController
    (tests/acc_closedloop_harness.py), fed by Unity's lane-association rule (a lead in the car's PHYSICAL lane or in the TARGET lane
    counts as same-lane during a change — AVBridge.cs Phase 3);
  * lateral — the sign-contract plant in Unity's measured frame (tests/test_lateral_sign_contract.py::UnityFramePlant) driven through
    the production VehicleController, with the lane-change reference PATH applied exactly as the orchestrator applies it: offset into the
    at-car cross-track, heading into both heading keys, curvature into the at-car κ and the horizon (av_stack/lane_change_reference.apply_to_reference);
  * behaviour — behavior.lane_change.LaneChangePlanner on a LaneTraffic view built from N scripted actors (exact gaps), the planner's
    free-flow speed and the previous frame's regime.

The trace is written as a synthetic HDF5 recording in the LaneCompliance / Phase 3 field set so the REAL scorer
(tools/lane_compliance.compute_lane_compliance) and the real lint checks (lane_change_reference_replay, lane_change_decision_contract)
grade the harness run. Direction only (the plant has no sideslip and the road is straight); Unity certifies.

Scenarios: L1 scripted change (planner off), L2 pass a slow lead (MOBIL decides), L3 abort on an accelerating adjacent follower,
L4 stay when unsafe. Lanes are 0 = left … N−1 = right; offsets +right.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path as FsPath
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np

from av_stack.config import load_config
from av_stack.lane_change_reference import G_MPS2, LaneChangePath, apply_to_reference, duration_from_budget, length_from_budget
from av_stack.lane_model import lane_center_offset
from behavior.lane_change import LaneChangeConfig, LaneChangeObservation, LaneChangePlanner, LaneTraffic, free_flow_speed
from control.pid_controller import VehicleController
from control.radar_sensor import ForwardRadarSensor
from control.speed_governor import build_speed_governor, free_flow_target_speed
from tests.acc_closedloop_harness import (_ACC_OWNER_INACTIVE_STATES, ACC_DT_PRODUCTION_S, COLLISION_OVERRIDE_RANGE_M,
                                          RADAR_RANGE_OFFSET_MEASURED_M, PointMassPlant, build_acc_controller,
                                          build_longitudinal_controller)
from tests.test_lateral_sign_contract import FRAME_DT, Path, UnityFramePlant, _plant_for, make_plant
from trajectory.velocity_profiler import VelocityProfiler, VelocityProfilerConfig
from types import SimpleNamespace
import av_stack.orchestrator as _orch

# The orchestrator class that owns `_lmpc_heading_error_rad` (called unbound on a SimpleNamespace owner, the pattern of tests/test_lmpc_heading_source.py).
_HEADING_OWNER_CLS = next(c for c in vars(_orch).values() if isinstance(c, type) and "_lmpc_heading_error_rad" in vars(c))
UNITY_SLIP_SCALE_2026_11_13 = 1.10   # measured body slip per unit PATH κ ÷ the 2026-11-13 constants on the 06:xx lane-change gate at 14.5 m/s (1.07–1.14; the
#   manoeuvre's own residual: κ_car/κ_path 1.26 and β lagging κ_path 0.2 s on a 4.7 s transient — the settled 15.0 m/s road arcs read 0.99). Was 1.35
#   against the 11-11 pair, which itself under-read every LMPC arc 12–28 % (T-LMPC-SLIP-MODEL-REFIT-HIGH-SPEED). Re-measure after any plant change.

REPO = FsPath(__file__).resolve().parents[1]
LMPC = 1


@dataclass
class ActorProfile:
    """A scripted actor speed v(t): hold `speed`, then from `accel_at_s` change at `accel` toward `v_end` (v_end = None → unbounded)."""
    speed: float
    accel_at_s: float = float("inf")
    accel: float = 0.0
    v_end: Optional[float] = None

    def speed_at(self, t: float) -> float:
        if t < self.accel_at_s or self.accel == 0.0:
            return self.speed
        v = self.speed + self.accel * (t - self.accel_at_s)
        if self.v_end is not None:
            v = min(v, self.v_end) if self.accel > 0 else max(v, self.v_end)
        return max(0.0, v)


@dataclass
class StopGoProfile:
    """Unity's `stop_go` speed profile (SpeedProfiler.cs): v(t) = top · ½ · (1 − cos 2πt / T) — 0 at t = 0, `top_speed` at T / 2, 0 again at T."""
    top_speed: float
    period_s: float
    accel: float = 0.0                    # ActorProfile's field (a reactive actor's IDM a_max override); a stop-and-go lead is scripted

    def speed_at(self, t: float) -> float:
        phase = (t % self.period_s) / self.period_s
        return max(0.0, self.top_speed * 0.5 * (1.0 - math.cos(2.0 * math.pi * phase)))


@dataclass
class Actor:
    lane: int
    start_gap_m: float                 # bumper gap vs the ego at t = 0: + ahead, − behind
    profile: ActorProfile
    station: float = 0.0               # bumper gap vs the ego (+ ahead), integrated
    prev_station: float = 0.0          # last frame's — a sign change from − in the ego's lane = a rear contact
    reaction: str = "scripted"         # 2026-11-15 T-TRAFFIC-REACTIVE-ACTORS: "idm" = car-following with the profile as the DESIRED speed (Unity's twin)
    idm_max_accel_mps2: float = -1.0   # < 0 = the profile's accel when it accelerates, else the ACC block's
    v: float = float("nan")            # an IDM actor's speed state
    min_idm_accel: float = 0.0
    # 2026-11-16 (L3d): what Unity records per actor (vehicle/traffic_actor_*) + the attribution split the gate reads — a reactive actor's hardest IDM
    # accel BEFORE the ego's first commit is the scenario's spawn, AFTER it the ego's doing or a chain reaction behind it
    last_idm_accel: float = 0.0
    leader_gap: float = -1.0                  # bumper gap to the leader, −1 = free road
    leader_kind: int = 0                      # 0 free road / 1 another actor / 2 the ego
    min_idm_accel_before_commit: float = 0.0
    min_idm_accel_after_commit: float = 0.0
    min_actor_led_gap: float = float("inf")


@dataclass
class LaneChangeTrace:
    cols: Dict[str, List] = field(default_factory=lambda: {k: [] for k in (
        "t", "speed", "rfo", "y_ref", "e_ref", "d_origin", "target", "physical", "state", "reason", "incentive", "margin", "progress", "duration",
        "kappa_ref", "heading_ref", "steering", "regime", "lmpc_fallback", "acc_active", "acc_state", "owner", "radar_gap", "lead_lane", "min_actor_gap",
        "throttle", "brake", "collided", "station", "length", "abort_clearance", "abort_turnaround", "rear_gap",
        "in_lane_predicted", "lt_lead_gap", "lt_lead_speed", "lt_desired_schema", "lt_lead_desired", "lt_fol_gap", "lt_fol_speed", "lt_fol_desired")})          # 2026-12-02: the in-time guard's prediction; Unity's per-lane leader table (centre-to-centre, −1 none)
    lanes: int = 3
    lane_width_m: float = 3.6
    origin_lane: int = 2
    permitted: bool = True
    behavior_cfg: Dict = field(default_factory=dict)
    mpc_snapshot: Dict = field(default_factory=dict)   # the trajectory.mpc keys the lint / slip tooling read (2026-11-13)
    acc_cfg: Dict = field(default_factory=dict)        # 2026-12-02: the acc block the planner's IDM was built from — the in-time prediction replay rebuilds it from the snapshot
    budget_g: float = 0.10

    def col(self, k: str) -> np.ndarray:
        return np.asarray(self.cols[k])

    def commits(self) -> List[int]:
        r = self.col("reason")
        return [int(i) for i in np.where(r == "committed")[0]]

    def aborts(self) -> List[int]:
        r = self.col("reason")
        return [int(i) for i in np.where(np.char.startswith(r.astype(str), "aborted"))[0]]

    def final_target(self) -> int:
        return int(self.col("target")[-1])

    def max_abs_tracking_error(self, after_s: float = 2.0) -> float:
        t = self.col("t"); e = self.col("e_ref")
        return float(np.max(np.abs(e[t > after_s]))) if np.any(t > after_s) else float("nan")

    def write_h5(self, path: FsPath) -> FsPath:
        """The LaneCompliance / Phase 3 field set — enough for compute_lane_compliance, the lint checks and the PhilViz consumers."""
        n = len(self.cols["t"]); t = self.col("t"); w = self.lane_width_m; N = self.lanes
        tgt = self.col("target").astype(np.int32); rfo = self.col("rfo")
        c_tgt = np.array([lane_center_offset(int(i), N, w) for i in tgt]); c_ego = np.full(n, lane_center_offset(self.origin_lane, N, w))
        src = np.where(self.col("state") == "changing", "lane_change_profile", np.where(self.col("state") == "abort", "lane_change_profile", "lane_model"))
        with h5py.File(path, "w") as f:
            f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": "harness_lane_change"}, "total_frames": n})
            f.create_dataset("vehicle/unity_time", data=t); f.create_dataset("vehicle/timestamps", data=t)
            f.create_dataset("vehicle/speed", data=self.col("speed").astype(np.float32))
            if "final_target" in self.cols and len(self.cols["final_target"]) == n:      # the commanded speed after the ACC resolves (`gov['target_speed_final']`)
                f.create_dataset("control/target_speed_final", data=self.col("final_target").astype(np.float32))
            f.create_dataset("vehicle/road_frame_lateral_offset", data=rfo.astype(np.float32))
            f.create_dataset("vehicle/radar_fwd_distance_m", data=self.col("radar_gap").astype(np.float32))
            f.create_dataset("vehicle/acc_active", data=self.col("acc_active").astype(np.float32))
            f.create_dataset("vehicle/lead_collision_detected", data=self.col("collided").astype(np.int8))
            _slip = self.col("body_slip_deg").astype(np.float32) if "body_slip_deg" in self.cols and len(self.cols["body_slip_deg"]) == n else np.zeros(n, dtype=np.float32)
            f.create_dataset("vehicle/heading_delta_deg", data=_slip)          # body − road on a straight road = the body slip (course 0 in the trace's frame)
            f.create_dataset("vehicle/body_slip_deg", data=_slip)
            f.create_dataset("vehicle/course_delta_deg", data=np.zeros(n, dtype=np.float32))
            for _k in ("slip_steady_rad", "slip_kappa_ref", "heading_state_rad", "slip_lp_rad"):
                if _k in self.cols and len(self.cols[_k]) == n:
                    f.create_dataset({"slip_steady_rad": "control/mpc_heading_slip_steady_rad", "slip_kappa_ref": "control/mpc_heading_slip_kappa_ref", "slip_lp_rad": "control/mpc_heading_slip_lp_rad",
                                      "heading_state_rad": "control/mpc_heading_state_rad"}[_k], data=self.col(_k).astype(np.float32))
            f.create_dataset("ground_truth/selected_lane_index", data=tgt)
            f.create_dataset("ground_truth/ego_lane_index", data=np.full(n, self.origin_lane, dtype=np.int32))
            f.create_dataset("ground_truth/selected_lane_center_offset_road_frame", data=c_tgt.astype(np.float32))
            f.create_dataset("ground_truth/ego_lane_center_offset_road_frame", data=c_ego.astype(np.float32))
            f.create_dataset("ground_truth/selected_lane_cross_track_road_frame_at_car", data=(rfo - c_tgt).astype(np.float32))
            f.create_dataset("ground_truth/left_lane_line_x", data=np.full(n, -w / 2, dtype=np.float32))
            f.create_dataset("ground_truth/right_lane_line_x", data=np.full(n, w / 2, dtype=np.float32))
            f.create_dataset("ground_truth/lane_count", data=np.full(n, N, dtype=np.int8))
            f.create_dataset("ground_truth/lane_width_m", data=np.full(n, w, dtype=np.float32))
            f.create_dataset("ground_truth/lane_change_permitted", data=np.full(n, int(self.permitted), dtype=np.int8))
            f.create_dataset("ground_truth/path_curvature", data=np.zeros(n, dtype=np.float32))
            f.create_dataset("control/curvature_map_abs", data=np.zeros(n, dtype=np.float32))          # a straight road (the slip tool's arc finder reads it)
            f.create_dataset("control/target_lane_index", data=tgt.astype(np.int8))
            f.create_dataset("control/lane_reference_source", data=np.array(src, dtype="S16"))
            f.create_dataset("control/lane_reference_cross_track_m", data=self.col("e_ref").astype(np.float32))
            f.create_dataset("control/lane_reference_offset_m", data=self.col("y_ref").astype(np.float32))
            f.create_dataset("control/lane_change_state", data=np.array(self.col("state"), dtype="S16"))
            f.create_dataset("control/lane_change_reason", data=np.array(self.col("reason"), dtype="S32"))
            f.create_dataset("control/lane_change_incentive_mps2", data=self.col("incentive").astype(np.float32))
            f.create_dataset("control/lane_change_safety_margin_mps2", data=self.col("margin").astype(np.float32))
            f.create_dataset("control/lane_change_progress", data=self.col("progress").astype(np.float32))
            f.create_dataset("control/lane_change_duration_s", data=self.col("duration").astype(np.float32))
            f.create_dataset("control/lane_change_length_m", data=self.col("length").astype(np.float32))
            f.create_dataset("control/lane_change_abort_clearance_m", data=self.col("abort_clearance").astype(np.float32))
            f.create_dataset("control/lane_change_abort_turnaround_m", data=self.col("abort_turnaround").astype(np.float32))
            f.create_dataset("control/lane_change_in_lane_predicted_s", data=self.col("in_lane_predicted").astype(np.float32))
            f.create_dataset("vehicle/lane_traffic_leader_gap_m", data=np.array(self.cols["lt_lead_gap"], dtype=np.float32).reshape(-1, 4))
            f.create_dataset("vehicle/lane_traffic_leader_speed_mps", data=np.array(self.cols["lt_lead_speed"], dtype=np.float32).reshape(-1, 4))
            f.create_dataset("vehicle/lane_traffic_desired_speed_schema", data=np.array(self.cols["lt_desired_schema"], dtype=np.int32))
            for name, key in [("leader_desired_speed_mps", "lt_lead_desired"), ("follower_gap_m", "lt_fol_gap"),
                              ("follower_speed_mps", "lt_fol_speed"), ("follower_desired_speed_mps", "lt_fol_desired")]:
                f.create_dataset("vehicle/lane_traffic_" + name, data=np.array(self.cols[key], dtype=np.float32).reshape(-1, 4))
            f.create_dataset("control/lane_change_station_m", data=self.col("station").astype(np.float32))
            f.create_dataset("control/lane_change_curvature_ref", data=self.col("kappa_ref").astype(np.float32))
            f.create_dataset("control/regime", data=self.col("regime").astype(np.int8))
            f.create_dataset("control/final_longitudinal_owner_code", data=np.array(self.col("owner"), dtype="S32"))
            f.create_dataset("control/lateral_error", data=self.col("e_ref").astype(np.float32))
            f.create_dataset("control/steering", data=self.col("steering").astype(np.float32))
            f.create_dataset("control/throttle", data=self.col("throttle").astype(np.float32))
            f.create_dataset("control/brake", data=self.col("brake").astype(np.float32))
            snap = {"behavior": {"lane_change": dict(self.behavior_cfg)}, "acc": dict(self.acc_cfg), "trajectory": {"lateral_accel_budget_g": self.budget_g, "lane_reference_source": "lane_model",
                                                                                       "mpc": dict(self.mpc_snapshot)},
                    "track": {"lanes": N, "lane_width_m": w, "ego_lane": self.origin_lane, "lane_change_permitted": self.permitted}}
            f.create_dataset("meta/runtime_config_json", (1,), dtype=h5py.string_dtype(), data=[json.dumps(snap)])
            rows = getattr(self, "actor_rows", None)
            if rows and rows[0]:                                         # Unity's per-actor block: (n, 4) columns, −1 = no actor in the slot
                arr = np.full((n, TRAFFIC_ACTOR_SLOTS, 6), -1.0, dtype=np.float32)
                arr[:, :min(len(rows[0]), TRAFFIC_ACTOR_SLOTS), :] = np.asarray(rows, dtype=np.float32)[:n, :TRAFFIC_ACTOR_SLOTS, :]
                for k, name in enumerate(("reaction", "speed_mps", "desired_speed_mps", "idm_accel_mps2", "leader_gap_m", "leader_kind")):
                    f.create_dataset(f"vehicle/traffic_actor_{name}", data=arr[:, :, k])
        return path


def _harness_cfg(overlay: str = "config/acc_highway.yaml", behavior_overrides: Optional[Dict] = None) -> dict:
    """The merged production config for the scenario overlay (ego v0 15 on the highway) with the sign-contract's lateral set-up
    (actuator-augmented QP on, one solver) and the behaviour layer's overrides."""
    cfg = copy.deepcopy(load_config(str(REPO / overlay)))
    # This renderless regression plant supplies GT state, not camera images.
    cfg["trajectory"]["lane_reference_source"] = "lane_model"
    cfg["trajectory"]["mpc"]["mpc_actuator_model_enabled"] = True
    cfg["trajectory"]["mpc"]["mpc_actuator_speed_gate_mps"] = 0.0
    cfg.setdefault("behavior", {}).setdefault("lane_change", {})
    # Phase 4 (2026-11-14): the harness L2 is the PASS. The production keep-right bias (0.5) would add the return (scenario L5) inside every 40–45 s L2
    # run and move every "exactly one change" pin; the harness therefore runs SYMMETRIC MOBIL unless a test passes `keep_right_bias_mps2` explicitly.
    cfg["behavior"]["lane_change"]["keep_right_bias_mps2"] = 0.0
    cfg["behavior"]["lane_change"].update(behavior_overrides or {})
    return cfg


EGO_HALF_WIDTH_HARNESS_M = 0.95   # safety.car_width / 2 — the ego leads an actor once its BODY overlaps the actor's lane (Unity AVBridge.UpdateReactiveTrafficLeaders)
ACTOR_LENGTH_M = 4.5
TRAFFIC_ACTOR_SLOTS = 4           # the recorder's per-actor column count (vehicle/traffic_actor_*)
# A reactive actor's IDM = the BASE config's acc IDM block (T, s0, b; a = the profile's accel or 2.0) — the same defaults as Unity's LeadVehicleConfig
# (TrackConfig.cs); tests/test_traffic_reactive_actors.py pins harness == base YAML == C#.
from types import SimpleNamespace as _NS
ACTOR_IDM = _NS(time_headway_s=1.5, min_gap_m=2.0, comfortable_decel_mps2=3.0, max_accel_mps2=2.0)


def _gt_relative_station(station: float, u_ego: float, q: float) -> float:
    """An actor's station relative to the ego as Unity's ground truth reports it. q > 0 = the legacy nearest-path-sample station: BOTH ends snap to the
    sample grid separately (T-TRAFFIC-STATION-QUANTISED-1M — every gap steps by 0 or q per frame); 0 = the continuous projection."""
    if q <= 0.0:
        return station
    return round((u_ego + station) / q) * q - round(u_ego / q) * q


def _actor_idm_step(a: "Actor", actors, t: float, dt: float, v_ego: float, rfo_ego: float, lanes: int, lane_width_m: float, acc_idm,
                    u_ego: float = 0.0, station_quantisation_m: float = 0.0) -> float:
    """One IDM step of a reactive actor (2026-11-15): the production `idm_acceleration` with the scripted profile as v0(t); leader = the nearest vehicle
    ahead in its lane — another actor, or the ego once its body overlaps the lane."""
    _s = lambda x: _gt_relative_station(x, u_ego, station_quantisation_m)
    from types import SimpleNamespace
    from control.acc_controller import idm_acceleration
    v0 = max(a.profile.speed_at(t), 0.1)
    if not math.isfinite(a.v):
        a.v = a.profile.speed_at(0.0)
    gap, dv, kind = 1e9, 0.0, 0
    if _s(a.station) < 0.0 and abs(rfo_ego - lane_center_offset(a.lane, lanes, lane_width_m)) < 0.5 * lane_width_m + EGO_HALF_WIDTH_HARNESS_M:
        gap, dv, kind = -_s(a.station), a.v - v_ego, 2
    for o in actors:
        if o is a or o.lane != a.lane or _s(o.station) <= _s(a.station):
            continue
        g = _s(o.station) - _s(a.station) - ACTOR_LENGTH_M
        if g < gap:
            gap, dv, kind = g, a.v - (o.v if o.reaction == "idm" else o.profile.speed_at(t)), 1
    a_max = a.idm_max_accel_mps2 if a.idm_max_accel_mps2 > 0 else (a.profile.accel if a.profile.accel > 0 else acc_idm.max_accel_mps2)
    p = SimpleNamespace(max_accel_mps2=a_max, comfortable_decel_mps2=acc_idm.comfortable_decel_mps2, min_gap_m=acc_idm.min_gap_m, time_headway_s=acc_idm.time_headway_s)
    acc_a = idm_acceleration(p, a.v, v0, gap, dv)
    a.min_idm_accel = min(a.min_idm_accel, acc_a)
    a.last_idm_accel = acc_a; a.leader_kind = kind; a.leader_gap = max(0.0, gap) if kind else -1.0
    if kind == 1:
        a.min_actor_led_gap = min(a.min_actor_led_gap, a.leader_gap)
    return max(0.0, a.v + acc_a * dt)


def run_scenario(*, actors: Sequence[Actor] = (), lanes: int = 3, lane_width_m: float = 3.6, origin_lane: int = 2, permitted: bool = True,
                 ego_speed0: float = 15.0, duration_s: float = 40.0, dt: float = FRAME_DT, cfg: Optional[dict] = None,
                 behavior_overrides: Optional[Dict] = None, scripted_change: Optional[Tuple[float, int]] = None,
                 planner_enabled: bool = True, planner_start_s: float = 12.0, body_slip: bool = False,
                 slip_scale: float = UNITY_SLIP_SCALE_2026_11_13, plant: str = "kinematic", station_quantisation_m: float = 0.0,
                 free_flow_chain: str = "constant", legacy_profile_lead_speed: bool = False) -> LaneChangeTrace:
    """`station_quantisation_m` (T-TRAFFIC-STATION-QUANTISED-1M, 2026-11-16): > 0 = Unity's legacy ground-truth station (the nearest path sample, 1.0 m)
    in MOBIL's lane table and the reactive actors' leader gaps; the radar range (a SphereCast in Unity) stays continuous. 0 = exact gaps.

    `planner_start_s`: the behaviour layer is stepped only after this time (the LaneCompliance scorer excludes the first 10 s; Unity's
    launch takes about as long), so a harness change is scored.

    `body_slip` (T-LMPC-SLIP-MODEL-ON-REFERENCE-CURVATURE, 2026-11-13): the Unity mechanism the kinematic plant lacks. The plant's heading
    IS its course; Unity's body sits a steady sideslip β = κ_car·(a − b·v²) off it on an arc (the production constants, × `slip_scale`:
    the 11-12 gate measured 1.35× the fit at 14.5 m/s). With body_slip the harness hands the controller Unity's fields (`headingDeltaDeg`
    = course + β, `courseDeltaDeg` = course, `groundTruthPathCurvature` = the ROAD's κ, 0 here) and forms the LMPC heading state with
    the ORCHESTRATOR's own helper, so `mpc_heading_slip_curvature_source` is exercised exactly as in the stack: `road_gt` subtracts
    nothing on a straight road (the 11-12 gate's 0.19–0.35 m κ-proportional offset), `reference` subtracts β_ss(κ_road + κ_path, v).
    body_slip=False is the 11-12 harness bit-for-bit.

    `free_flow_chain` (T-LC-DESIGN-SPEED-RAMPING, 2026-11-26): `constant` = the harness as it was — the cruise target is the planner's free-flow
    speed, the ACC's free-flow target and the governor-owned speed reference on every frame. `production` = the orchestrator's chain: the real
    SpeedGovernor (its jerk-limited planner ramp) reading a straight-road VelocityProfiler profile that is REBUILT AROUND THE LEAD on every
    ACC-active frame, exactly as `_pf_apply_acc_override` does it (constraint station = odometer + filtered gap, constraint speed = the
    orchestrator's own line, looked up one frame later). The governor's target is then the planner-owned reference and the ACC's free-flow
    target; the lane-change planner's free-flow speed is `behavior.lane_change.free_flow_speed` of it and the lead-free target under the BASE
    profile (`free_flow_speed_source`: `governor_reference` = the legacy contract, the governor's target itself). Not modelled: the
    stale-perception speed hold (no perception here). `legacy_profile_lead_speed=True` is test-only: it preserves the incorrect ego-plus-closing-rate profile for dated historical reproductions, never current production parity."""
    cfg = cfg or _harness_cfg(behavior_overrides={"enabled": planner_enabled, **(behavior_overrides or {})})
    acc_cfg = cfg.get("acc", {}); lon_cfg = cfg.get("control", {}).get("longitudinal", {})
    v0_free = float(cfg["trajectory"].get("target_speed", 15.0))
    detection_range = float(acc_cfg.get("detection_range_m", 60.0))
    routing_enabled = bool(lon_cfg.get("acc_idm_accel_routing_enabled", False)); routing_shadow = bool(lon_cfg.get("acc_idm_accel_routing_shadow_mode", True))

    acc = build_acc_controller(cfg); lon = build_longitudinal_controller(cfg); plant_lon = PointMassPlant()
    sensor = ForwardRadarSensor(gap_alpha=float(acc_cfg.get("gap_alpha", 0.30)), rate_alpha=float(acc_cfg.get("rate_alpha", 0.20)),
                                range_offset_m=float(acc_cfg.get("radar_range_offset_m", 0.0)))
    vc = VehicleController(full_config=cfg)
    vc.longitudinal_controller.max_speed = float(cfg.get("safety", {}).get("max_speed", 10.0))   # the orchestrator's source: it is the QP's hard v ≤ v_max row
    plant_lat = make_plant(cfg, Path(0.0), ego_speed0, plant=plant)       # 2026-11-13: kinematic (11-08 plant) or dynamic (the sideslip bicycle)
    if plant == "dynamic":
        body_slip = True                                                 # the plant's own β replaces the steady model below
    planner = LaneChangePlanner(LaneChangeConfig.from_config(cfg))
    budget = planner.cfg.lateral_accel_budget_mps2
    if free_flow_chain not in ("constant", "production"):
        raise ValueError(f"free_flow_chain: {free_flow_chain!r}")
    chain = free_flow_chain == "production"
    governor = profiler = base_profile = profile = None
    if chain:
        traj_cfg = cfg["trajectory"]; vp_cfg = traj_cfg.get("velocity_profiler", {}) or {}
        governor = build_speed_governor(traj_cfg, traj_cfg.get("speed_planner", {}))
        profiler = VelocityProfiler(VelocityProfilerConfig(
            a_lat_max_mps2=planner.cfg.lateral_accel_budget_mps2, a_lon_accel_mps2=float(vp_cfg.get("a_lon_accel_mps2", 2.0)),
            a_lon_brake_mps2=float(vp_cfg.get("a_lon_brake_mps2", 1.8)), v_max_mps=v0_free,
            min_speed_mps=float((traj_cfg.get("speed_governor", {}) or {}).get("comfort_governor_min_speed", 3.0)), sample_spacing_m=1.0))
        base_profile = profiler.build_profile(curves=[], total_length_m=v0_free * duration_s + detection_range + 50.0, is_loop=False)
        profile = base_profile

    actors = [Actor(a.lane, a.start_gap_m, a.profile, a.start_gap_m, a.start_gap_m, a.reaction, a.idm_max_accel_mps2) for a in actors]
    trace = LaneChangeTrace(lanes=lanes, lane_width_m=lane_width_m, origin_lane=origin_lane, permitted=permitted,
                            behavior_cfg={k: v for k, v in cfg["behavior"]["lane_change"].items()}, budget_g=planner.cfg.lateral_accel_budget_g,
                            acc_cfg={k: v for k, v in (cfg.get("acc") or {}).items() if isinstance(v, (int, float, str, bool)) or v is None},
                            mpc_snapshot={k: cfg["trajectory"]["mpc"].get(k) for k in ("mpc_heading_error_source", "mpc_heading_slip_filter_tau_s", "mpc_heading_slip_steady_model",
                                                                                    "mpc_heading_slip_steady_a_m", "mpc_heading_slip_steady_b_s2", "mpc_heading_slip_curvature_source")})
    trace.actors = actors; trace.actor_rows = []; first_commit_seen = False
    acc_idm = ACTOR_IDM                                                  # reactive actors: the BASE acc IDM block (a background driver, not the ego's overlay)
    c_origin = lane_center_offset(origin_lane, lanes, lane_width_m)
    target = origin_lane; path: Optional[LaneChangePath] = None; scripted_done = False
    v = float(ego_speed0); t = 0.0; u = 0.0; last_regime = LMPC; collided = False
    n_frames = int(round(duration_s / dt))
    mpc_cfg = cfg["trajectory"]["mpc"]
    slip_a = float(mpc_cfg.get("mpc_heading_slip_steady_a_m", 1.647)); slip_b = float(mpc_cfg.get("mpc_heading_slip_steady_b_s2", 0.02034))
    heading_owner = SimpleNamespace(config=cfg, _lane_change_path=None, _lane_change_u=None, _lane_change_u_time=float("nan"))
    for _k in ("free_flow", "gov_target", "profile_speed", "final_target"):
        trace.cols.setdefault(_k, [])
    c_init = trace.cols; c_init.setdefault("body_slip_deg", []); c_init.setdefault("slip_steady_rad", []); c_init.setdefault("slip_kappa_ref", []); c_init.setdefault("heading_state_rad", []); c_init.setdefault("slip_lp_rad", [])
    for i in range(n_frames):
        # ── actors and the traffic view (exact gaps) ─────────────────────────────────────────────────────────────
        traffic = LaneTraffic()
        observed_desired = all(a.reaction == "idm" for a in actors)
        for a in actors:
            # 2026-11-16: an IDM actor's ACTUAL speed — Unity's lane table reports `TrackWaypointFollower.CurrentSpeed`. The profile (its DESIRED speed)
            # made a reactive follower look exactly like a scripted one to MOBIL (commit-past at the same frame, progress 0.323 at accel 8); with the
            # actual speed it is 0.8 s / +0.10 later (0.423) — Unity's L3b → L3c moved +1.3 s / +0.13 (0.42 → 0.555–0.572).
            traffic.add(a.lane, _gt_relative_station(a.station, u, station_quantisation_m), a.v if (a.reaction == "idm" and math.isfinite(a.v)) else a.profile.speed_at(t),
                        desired_speed_mps=a.profile.speed_at(t) if observed_desired else None)
        state, ref = plant_lat.observe()
        d_origin = float(ref["gt_cross_track_road_frame_at_car_m"])          # car offset vs the ORIGIN lane centre, +right
        rfo = c_origin + d_origin
        physical = int(min(max(round(rfo / lane_width_m + (lanes - 1) * 0.5), 0), lanes - 1))
        # ── speed governor: the profile as the PREVIOUS frame's ACC override left it (the orchestrator's order) ───
        gov_target = v0_free; profile_speed = float("nan")
        if chain:
            profile_speed = float(profiler.lookup_speed(profile, u))
            gov_target = float(governor.compute_target_speed(track_speed_limit=v0_free, curvature=0.0, preview_curvature=None,
                                                             perception_horizon_m=float(cfg["trajectory"].get("lookahead_distance", 20.0)),
                                                             current_speed=v, timestamp=t, profile_speed=profile_speed, profile_shadow_mode=False).target_speed)
        v0_planner = free_flow_speed(planner.cfg, gov_target,
                                     free_flow_target_speed(cfg["trajectory"], v0_free, float(profiler.lookup_speed(base_profile, u))) if chain else None)
        # ── behaviour ────────────────────────────────────────────────────────────────────────────────────────────
        decision = None
        if scripted_change is not None and not scripted_done and t >= scripted_change[0]:
            to = int(scripted_change[1])
            L = length_from_budget(lane_width_m, planner.cfg.path_accel_budget_mps2(budget), v)   # 2026-11-13: the same split the planner applies
            path = LaneChangePath.minimum_jerk(u, lane_center_offset(target, lanes, lane_width_m), lane_center_offset(to, lanes, lane_width_m), L, target, to, design_speed_mps=v, t0=t)
            target = to; scripted_done = True
        if planner.cfg.enabled and t >= planner_start_s:
            obs = LaneChangeObservation(t=t, station_m=u, speed_mps=v, free_flow_speed_mps=v0_planner, lane_count=lanes, lane_width_m=lane_width_m,
                                        physical_lane=physical, current_target=target, traffic=traffic, permitted=permitted,
                                        regime_is_lmpc=(last_regime == LMPC), kappa_horizon=None)
            decision = planner.step(obs)
            target = int(decision.target_lane); path = decision.path
        # ── the reference path → every lateral quantity, as the orchestrator applies it ──────────────────────────
        y_ref = float(path.offset(u)) if path is not None and path.active(u) else lane_center_offset(target, lanes, lane_width_m)
        e_ref = rfo - y_ref
        hdg = path.heading_rad(u) if path is not None and path.active(u) else 0.0
        ref["gt_cross_track_road_frame_at_car_m"] = e_ref
        ref["gt_cross_track_m"] = e_ref
        beta_right = 0.0; slip_steady = float("nan"); slip_kappa = float("nan"); heading_state = float("nan"); slip_lp = float("nan")
        if body_slip:
            # Unity's body heading = course + β (β in the heading's +right convention, κ_car +left: the identified bicycle form's sign).
            if plant == "dynamic":
                beta_right = math.radians(float(state["body_slip_deg"]))          # the bicycle's own sideslip (steady + transient)
                course_right = float(ref["gt_heading_error_rad"]) - beta_right    # the base observe() reports the BODY heading error
            else:
                kappa_car = float(plant_lat.yaw_rate_ccw) / max(v, 0.5)
                beta_right = float(slip_scale) * kappa_car * (slip_a - slip_b * v * v)
                course_right = float(ref["gt_heading_error_rad"])
            vsd = {"headingDeltaDeg": math.degrees(course_right + beta_right), "courseDeltaDeg": math.degrees(course_right),
                   "groundTruthPathCurvature": 0.0, "unityTime": t, "speed": v, "angularVelocity": {"y": float(state.get("angular_velocity_y", 0.0))}}
            heading_owner._lane_change_path = path; heading_owner._lane_change_u = u; heading_owner._lane_change_u_time = t
            heading_state = float(_HEADING_OWNER_CLS._lmpc_heading_error_rad(heading_owner, vsd, v))
            slip_steady = float(getattr(heading_owner, "_lmpc_slip_steady_rad", float("nan"))); slip_kappa = float(getattr(heading_owner, "_lmpc_slip_kappa_ref", float("nan"))); slip_lp = float(getattr(heading_owner, "_lmpc_slip_lp_rad", float("nan")))
            ref["gt_heading_error_rad"] = course_right + beta_right - hdg          # the body heading relative to the path (Stanley / scorer)
            ref["lmpc_heading_error_rad"] = heading_state                          # the orchestrator helper's state (both LMPC writers)
        else:
            ref["gt_heading_error_rad"] = float(ref["gt_heading_error_rad"]) - hdg
            ref["lmpc_heading_error_rad"] = ref["gt_heading_error_rad"]
        kappa_ref = apply_to_reference(ref, path, u)
        state["speed"] = v; ref["velocity"] = v
        out = vc.compute_control(state, ref, return_metadata=True, dt=dt)
        cmd = float(out["steering"])
        vc.update_last_steering_norm(cmd)                      # 2026-11-13: commit the sent command like the orchestrator
        last_regime = int(out.get("regime", LMPC))
        # ── radar: Unity's association — nearest actor ahead in {physical, target} ───────────────────────────────
        lead = None
        for a in actors:
            if a.station >= 0.0 and a.lane in (physical, target) and (lead is None or a.station < lead.station):
                lead = a
        if lead is not None and lead.station <= 0.0:
            collided = True
        # 2026-11-15: a follower in the ego's lane closing from BEHIND (bumper gap − → 0) is a collision too — the rule above only saw actors ahead,
        # so the late-follower test's collided == 0 was vacuous for the threat it is about
        rear_gap = max((a.station for a in actors if a.lane == physical and a.station < 0.0), default=float("-inf"))
        if any(a.lane == physical and a.prev_station < 0.0 <= a.station for a in actors):
            collided = True
        if collided:
            raw = {"radar_fwd_detected": True, "radar_fwd_distance_m": COLLISION_OVERRIDE_RANGE_M, "radar_fwd_range_rate_mps": 0.0, "radar_fwd_snr": 9.0}
        elif lead is not None and lead.station + RADAR_RANGE_OFFSET_MEASURED_M <= detection_range:
            raw = {"radar_fwd_detected": True, "radar_fwd_distance_m": lead.station + RADAR_RANGE_OFFSET_MEASURED_M,
                   "radar_fwd_range_rate_mps": v - lead.profile.speed_at(t), "radar_fwd_snr": 1.0}
        else:
            raw = {"radar_fwd_detected": False, "radar_fwd_distance_m": 0.0, "radar_fwd_range_rate_mps": 0.0, "radar_fwd_snr": 0.0}
        reading = sensor.read_frame(raw)
        acc_out = acc.compute_target_speed(ego_speed=v, free_flow_target=gov_target, reading=reading, dt=ACC_DT_PRODUCTION_S)
        acc_state = acc_out.state.value
        final_target = gov_target; owner = "speed_governor"
        if acc_state not in _ACC_OWNER_INACTIVE_STATES or acc_out.request_estop:
            final_target = min(gov_target, max(0.0, acc_out.target_speed)); owner = "acc"
        if chain:
            # `_pf_apply_acc_override`: the lead as a constraint on the base profile, with the orchestrator's own lead-speed line
            if acc_state not in _ACC_OWNER_INACTIVE_STATES and reading.detected and reading.gap_m > 0:
                lead_speed = max(0.0, v + reading.range_rate_mps) if legacy_profile_lead_speed else acc_out.lead_speed_estimate_mps
                profile = profiler.rebuild_with_constraint(base_profile, u + reading.gap_m, lead_speed)
            else:
                profile = base_profile
        if acc_out.request_estop:
            final_target = 0.0; owner = "acc_ttc_estop"
        route_idm = routing_enabled and not routing_shadow and bool(acc_out.acc_active) and acc_out.idm_accel_mps2 < 0.0
        throttle, brake = lon.compute_control(current_speed=v, reference_velocity=final_target, dt=dt,
                                              reference_accel=acc_out.idm_accel_mps2 if route_idm else 0.0, current_curvature=0.0,
                                              min_speed_floor=None, grade_rad=0.0, acc_state_code=acc_state, idm_accel_mps2=acc_out.idm_accel_mps2)
        # ── record ───────────────────────────────────────────────────────────────────────────────────────────────
        c = trace.cols
        c["t"].append(t); c["speed"].append(v); c["rfo"].append(rfo); c["y_ref"].append(y_ref); c["e_ref"].append(e_ref); c["d_origin"].append(d_origin)
        c["target"].append(target); c["physical"].append(physical)
        c["state"].append(decision.state if decision else ("changing" if path is not None and path.active(u) else "keep"))
        c["reason"].append(decision.reason if decision else ("scripted" if path is not None and path.active(u) else "disabled"))
        c["incentive"].append(decision.incentive_mps2 if decision else float("nan")); c["margin"].append(decision.safety_margin_mps2 if decision else float("nan"))
        c["progress"].append(decision.progress if decision else (path.progress(u) if path is not None else float("nan")))
        c["duration"].append(decision.duration_s if decision else (path.duration_s if path is not None else float("nan")))
        c["length"].append(path.length_m if path is not None else float("nan")); c["station"].append(u)
        c["abort_clearance"].append(getattr(decision, "abort_clearance_m", float("nan")) if decision else float("nan")); c["abort_turnaround"].append(getattr(decision, "abort_turnaround_m", float("nan")) if decision else float("nan"))
        c["in_lane_predicted"].append(getattr(decision, "in_lane_predicted_s", float("nan")) if decision else float("nan"))
        _off = float(((cfg.get("acc") or {}) if isinstance(cfg, dict) else {}).get("radar_range_offset_m", 4.43) or 4.43)
        _lg = [-1.0] * 4; _ls = [-1.0] * 4
        for _lane, _nb in traffic.leaders.items():                      # the table the orchestrator reads (LaneTraffic.from_gt_lane_table), for the replay
            if 0 <= int(_lane) < 4:
                _lg[int(_lane)] = float(_nb.gap_m) + _off; _ls[int(_lane)] = float(_nb.speed_mps)
        c["lt_lead_gap"].append(_lg); c["lt_lead_speed"].append(_ls)
        _ld = [-1.0] * 4; _fg = [-1.0] * 4; _fs = [-1.0] * 4; _fd = [-1.0] * 4
        for _lane, _nb in traffic.leaders.items():
            if 0 <= int(_lane) < 4 and _nb.desired_speed_mps is not None:
                _ld[int(_lane)] = _nb.desired_speed_mps
        for _lane, _nb in traffic.followers.items():
            if 0 <= int(_lane) < 4:
                _fg[int(_lane)] = _nb.gap_m + _off; _fs[int(_lane)] = _nb.speed_mps
                if _nb.desired_speed_mps is not None: _fd[int(_lane)] = _nb.desired_speed_mps
        c["lt_desired_schema"].append(1 if observed_desired else 0)
        c["lt_lead_desired"].append(_ld); c["lt_fol_gap"].append(_fg)
        c["lt_fol_speed"].append(_fs); c["lt_fol_desired"].append(_fd)
        c["kappa_ref"].append(kappa_ref); c["heading_ref"].append(hdg); c["steering"].append(cmd); c["regime"].append(last_regime)
        c["lmpc_fallback"].append(1 if out.get("mpc_fallback_active", False) else 0)
        c["acc_active"].append(float(acc_out.acc_active)); c["acc_state"].append(acc_state); c["owner"].append(owner)
        c["radar_gap"].append(float(raw["radar_fwd_distance_m"])); c["lead_lane"].append(lead.lane if lead is not None else -1)
        c["min_actor_gap"].append(min((abs(a.station) for a in actors), default=float("nan")))
        c["throttle"].append(throttle); c["brake"].append(brake); c["collided"].append(1 if collided else 0); c["rear_gap"].append(-rear_gap)
        c["free_flow"].append(v0_planner); c["gov_target"].append(gov_target); c["profile_speed"].append(profile_speed); c["final_target"].append(final_target)
        c["body_slip_deg"].append(math.degrees(beta_right)); c["slip_steady_rad"].append(slip_steady); c["slip_kappa_ref"].append(slip_kappa); c["heading_state_rad"].append(heading_state); c["slip_lp_rad"].append(slip_lp)
        # ── plants ───────────────────────────────────────────────────────────────────────────────────────────────
        plant_lat.speed = v
        plant_lat.step(cmd, dt)
        v_next = plant_lon.step(v, throttle, brake, 0.0, dt)
        first_commit_seen = first_commit_seen or (decision is not None and decision.reason == "committed")
        row = []
        for a in actors:
            a.prev_station = a.station
            if a.reaction == "idm":
                a.v = _actor_idm_step(a, actors, t, dt, v, rfo, lanes, lane_width_m, acc_idm, u, station_quantisation_m)
                if first_commit_seen:
                    a.min_idm_accel_after_commit = min(a.min_idm_accel_after_commit, a.last_idm_accel)
                else:
                    a.min_idm_accel_before_commit = min(a.min_idm_accel_before_commit, a.last_idm_accel)
                a.station += (a.v - 0.5 * (v + v_next)) * dt
                row.append((1.0, a.v, a.profile.speed_at(t), a.last_idm_accel, a.leader_gap, float(a.leader_kind)))
            else:
                a.station += (a.profile.speed_at(t) - 0.5 * (v + v_next)) * dt
                row.append((0.0, a.profile.speed_at(t), a.profile.speed_at(t), 0.0, -1.0, 0.0))
        trace.actor_rows.append(row)
        u += 0.5 * (v + v_next) * dt
        v = v_next; t += dt
    return trace


# ── scenario shortcuts ─────────────────────────────────────────────────────────────────────────────────────────────────
def run_l1_scripted(to_lane: int = 1, origin_lane: int = 2, request_at_s: float = 4.0, **kw) -> LaneChangeTrace:
    """A scripted change (behaviour off): the executor alone — the controllers track the path."""
    return run_scenario(origin_lane=origin_lane, scripted_change=(request_at_s, to_lane), planner_enabled=False, duration_s=kw.pop("duration_s", 24.0), **kw)


def run_l2_pass_slow_lead(lead_speed: float = 10.0, gap0: float = 40.0, origin_lane: int = 2, **kw) -> LaneChangeTrace:
    """A slow lead in the ego's lane, the adjacent lane free: MOBIL must commit one change and pass."""
    return run_scenario(actors=[Actor(origin_lane, gap0, ActorProfile(lead_speed))], origin_lane=origin_lane,
                        duration_s=kw.pop("duration_s", 40.0), **kw)


def run_l3_abort(lead_speed: float = 10.0, gap0: float = 40.0, follower_gap: float = -35.0, follower_accel_at_s: float = 13.5,
                 follower_speed: float = 10.0, follower_accel: float = 5.0, follower_v_end: float = 25.0, follower_reaction: str = "scripted", **kw) -> LaneChangeTrace:
    """A slow lead ahead and an adjacent-lane follower that is SAFE at the commit (35 m behind at the ego's speed) and accelerates hard half
    a second later: the change must abort while the reference is still on the origin side, and the reference must return to the origin
    lane (the planner starts at 12 s; MOBIL commits at ~13 s)."""
    return run_scenario(actors=[Actor(2, gap0, ActorProfile(lead_speed)),
                                Actor(1, follower_gap, ActorProfile(follower_speed, accel_at_s=follower_accel_at_s, accel=follower_accel, v_end=follower_v_end), reaction=follower_reaction)],
                        origin_lane=2, duration_s=kw.pop("duration_s", 36.0), **kw)


def run_l3d_two_followers(lead_speed: float = 10.0, gap0: float = 40.0, f1_gap: float = -35.0, f2_bumper_gap_m: float = 45.6, f2_speed: float = 12.0,
                          react_at_s: float = 33.0, follower_accel: float = 8.0, follower_v_end: float = 25.0, second_follower: bool = True, **kw) -> LaneChangeTrace:
    """L3d (2026-11-16): L3c with a SECOND reactive follower behind the first in the target lane. F2's desired speed (12) gives it an IDM equilibrium
    behind the 10 m/s F1 (17 / sqrt(1 − (10/12)^4) = 23.6 m bumper); it spawns `f2_bumper_gap_m` behind F1 and settles before the commit (the planner
    starts at 30 s; commit ≈ 31 s, both followers react 2 s later — Unity's `accel_on_ego_commit`). MOBIL's table holds the NEAREST follower per lane, so
    F2 never enters the ego's FIRST decision (in Unity it delays the RETURN to lane 1 by ≈ 8 s once F1 has passed — outside this run's window); what L3d
    measures here is the chain behind F1. `second_follower=False` = the one-follower twin on the same clock."""
    prof = lambda v0: ActorProfile(v0, accel_at_s=react_at_s, accel=follower_accel, v_end=follower_v_end)
    actors = [Actor(2, gap0, ActorProfile(lead_speed)), Actor(1, f1_gap, prof(lead_speed), reaction="idm")]
    if second_follower:
        actors.append(Actor(1, f1_gap - ACTOR_LENGTH_M - f2_bumper_gap_m, prof(f2_speed), reaction="idm"))
    return run_scenario(actors=actors, origin_lane=2, planner_start_s=kw.pop("planner_start_s", 30.0), duration_s=kw.pop("duration_s", 62.0), **kw)


def run_corridor_launch_behind_stop_go_lead(top_speed: float = 8.0, period_s: float = 20.0, gap0: float = 15.6, cruise_mps: float = 12.0,
                                            behavior_overrides: Optional[Dict] = None, **kw) -> LaneChangeTrace:
    """T-LC-DESIGN-SPEED-RAMPING (2026-11-26): the corridor stop-and-go probe of 2026-11-25 21:36 — a standing start on a 2-lane road (ego right,
    passing permitted, left lane free) 15.6 m of bumper gap behind a `stop_go` lead (top 8 m/s, period 20 s), cruise target 12 m/s, with the
    production free-flow chain. Unity committed at 7.0 s and 4.0 m/s on a path sized for 6.8 m/s and drove it out at 9.2 m/s."""
    cfg = _harness_cfg(behavior_overrides={"enabled": True, **(behavior_overrides or {})})
    cfg["trajectory"]["target_speed"] = float(cruise_mps)
    return run_scenario(actors=[Actor(1, gap0, StopGoProfile(top_speed, period_s))], lanes=2, origin_lane=1, ego_speed0=0.0, cfg=cfg,
                        planner_start_s=kw.pop("planner_start_s", 0.0), duration_s=kw.pop("duration_s", 30.0),
                        free_flow_chain=kw.pop("free_flow_chain", "production"), **kw)


def run_corridor_pass_behind_constant_lead(lead_speed: float = 6.3, gap0: float = 20.0, cruise_mps: float = 12.0,
                                           behavior_overrides: Optional[Dict] = None, **kw) -> LaneChangeTrace:
    """T-LC-IN-LANE-FRACTION (2026-11-26): a 2-lane road (ego right, passing permitted, left lane free), the car settled behind a lead at a
    CONSTANT speed well under the 12 m/s cruise, the planner released at 12 s (past the scorer's start-up skip). The change is sized for cruise
    (62 m), so whether it is finished inside `max_duration_s` is decided by the speed the car commits at — the in-time feasibility guard's
    question, with no lead speed change in the way. Unity 2026-11-26 14:44: committed at 6.57 m/s, in lane after 6.14 s, scored `failed`."""
    cfg = _harness_cfg(behavior_overrides={"enabled": True, **(behavior_overrides or {})})
    cfg["trajectory"]["target_speed"] = float(cruise_mps)
    return run_scenario(actors=[Actor(1, gap0, ActorProfile(lead_speed))], lanes=2, origin_lane=1, ego_speed0=float(lead_speed), cfg=cfg,
                        planner_start_s=kw.pop("planner_start_s", 12.0), duration_s=kw.pop("duration_s", 45.0),
                        free_flow_chain=kw.pop("free_flow_chain", "production"), **kw)


def run_corridor_abort_accelerating_follower(lead_speed: float = 8.0, gap0: float = 110.0, follower_rel_at_commit_m: float = -40.0,
                                             follower_accel_delay_s: float = 0.5, follower_accel: float = 8.0, follower_v_end: float = 25.0,
                                             cruise_mps: float = 12.0, ego_speed0: float = 11.0, behavior_overrides: Optional[Dict] = None,
                                             **kw) -> LaneChangeTrace:
    """C4 (2026-11-29, O2): L3's premise on the corridor's two lanes — ego in lane 1 (the right one) closing on a constant 8 m/s lead, and a lane-0
    follower that is SAFE when MOBIL commits 1 → 0 and accelerates at 8 m/s² toward 25 m/s half a second later. On the corridor overlay with the
    production keep-right bias and free-flow chain. The follower is placed by where it is AT THE COMMIT (`follower_rel_at_commit_m`, at the lead's
    speed; Unity's probe of 2026-11-27 had it 44 m behind), which takes two passes before the run that is returned: one without it (where the commit
    lands), one with it at constant speed — Unity's follower reacts to the ego's COMMIT, the harness actor to a clock, and a car in the target lane
    moves the commit, so the clock is read from that pass, never from the first. 62 s holds what Unity drove: the abort, the pass and the return."""
    cfg = _harness_cfg(overlay="config/acc_corridor.yaml", behavior_overrides={"enabled": True, "keep_right_bias_mps2": 0.5, **(behavior_overrides or {})})
    cfg["trajectory"]["target_speed"] = float(cruise_mps)
    dur = kw.pop("duration_s", 62.0); chain = kw.pop("free_flow_chain", "production"); start = kw.pop("planner_start_s", 12.0)
    run = lambda actors: run_scenario(actors=actors, lanes=2, origin_lane=1, ego_speed0=float(ego_speed0), cfg=copy.deepcopy(cfg),
                                      planner_start_s=start, duration_s=dur, free_flow_chain=chain, **kw)
    lead = lambda: Actor(1, gap0, ActorProfile(lead_speed))
    free = run([lead()])
    if not free.commits():
        return free
    t = free.col("t").astype(float); v = free.col("speed").astype(float); k = free.commits()[0]
    travelled = float(np.sum(v[:k] * np.diff(t)[:k]))
    station0 = follower_rel_at_commit_m - lead_speed * float(t[k]) + travelled
    const = run([lead(), Actor(0, station0, ActorProfile(lead_speed))])
    if not const.commits():
        return const
    react_at = float(const.col("t")[const.commits()[0]]) + follower_accel_delay_s
    return run([lead(), Actor(0, station0, ActorProfile(lead_speed, accel_at_s=react_at, accel=follower_accel, v_end=follower_v_end))])


def run_l4_stay_when_unsafe(lead_speed: float = 10.0, gap0: float = 40.0, follower_gap: float = -5.0, follower_speed: float = 10.0, **kw) -> LaneChangeTrace:
    """Incentive present (slow lead) but the adjacent lane's follower sits 12 m behind at the ego's speed for the whole run: MOBIL's safety
    criterion (the follower would have to brake harder than b) fails on every frame — no change. The ego gains ≈ 7 m on it while
    braking from 15 to 10 m/s behind the lead, so it sits ≈ 12 m behind at the commit window."""
    return run_scenario(actors=[Actor(2, gap0, ActorProfile(lead_speed)), Actor(1, follower_gap, ActorProfile(follower_speed))],
                        origin_lane=2, duration_s=kw.pop("duration_s", 30.0), **kw)


def score(trace: LaneChangeTrace, path: FsPath) -> Tuple[Dict, Dict]:
    """Write the trace and grade it with the REAL LaneCompliance scorer."""
    from tools.lane_compliance import compute_lane_compliance, score_lane_compliance
    trace.write_h5(path)
    s = compute_lane_compliance(path)
    return s, (score_lane_compliance(s) or {})


if __name__ == "__main__":   # pragma: no cover
    import sys
    tr = run_l2_pass_slow_lead()
    out = FsPath("/tmp/lane_change_l2.h5")
    s, sc = score(tr, out)
    print(f"commits {tr.commits()} aborts {tr.aborts()} final target {tr.final_target()} max |e_ref| after 2 s {tr.max_abs_tracking_error():.3f} m")
    print(f"lane compliance: {s and {k: s[k] for k in ('n_changes', 'n_success', 'n_failed', 'n_aborted', 'lateral_accel_p95_mps2', 'time_in_target_lane_frac')}} score {sc.get('score')}")
