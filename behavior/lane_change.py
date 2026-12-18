"""Lane-change decision — MOBIL on the production IDM (T-CAP-MULTILANE-HIGHWAY Phase 3, 2026-11-12).

MOBIL (Treiber & Kesting, "Minimizing Overall Braking Induced by Lane changes"): a change into lane j is wanted when

    incentive = Δa_ego + p · (Δa_new_follower + Δa_old_follower)  >  Δa_th

and safe when the new follower would not have to brake harder than b (a_new_follower_after ≥ −b) — here also the ego behind its new leader
(a_ego_after ≥ −b: no cutting in where the ego itself would have to brake). Every acceleration is the SAME IDM the ACC follows with
(`control.acc_controller.idm_acceleration`, parameters from the `acc:` block) — one car-following model for the longitudinal and the lateral
behaviour. The utility is continuous; the commit is hysteretic in TIME (the incentive must hold above Δa_th for `confirm_s`, a completed
change is followed by `min_dwell_s`), and the change can be aborted while the reference is still on the origin side (`abort_progress_max`).

Feasibility is physics: the path's duration comes from the lateral acceleration budget that remains after the road's own κ·v²
(`trajectory.lateral_accel_budget_g` — the number that already sets the curve speeds) and must fit `max_duration_s` (= the LaneCompliance
scorer's LANE_CHANGE_T_MAX_S). The ROAD decides whether changes are allowed at all (`lane_change_permitted` in the track YAML — a two-lane
two-way road never changes lanes, however slow its lead); the regime must be the LMPC at commit (Stanley has no path-curvature input).

Sensing (Phase 3): Unity reports ONE actor — the forward radar's candidate, accepted or not, with its lane, signed arc distance and speed.
`LaneTraffic.from_radar_candidate` turns it into the per-lane leader / follower view MOBIL reads; the harness builds the same view from N
scripted actors. The free-flow speed v0 is the speed the car would hold HERE with no lead — never the ACC's output (= the lead's speed,
which makes every incentive 0 by construction — found in Phase 0 on H7 / H2 / H6) and, since 2026-11-26, not the speed governor's output
either: behind a lead that output reads a velocity profile rebuilt around the lead and ramps from the launch floor, and under the
stale-perception hold it is the car's own speed (`free_flow_speed`, T-LC-DESIGN-SPEED-RAMPING).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from av_stack.lane_change_reference import G_MPS2, SPEED_FLOOR_MPS, LaneChangePath, duration_from_budget, arrest_then_return, in_lane_fraction
from av_stack.lane_model import lane_center_offset
from control.acc_controller import ACCParams, idm_acceleration

FREE_GAP_M = 1.0e6
IN_LANE_FRACTION_LEGACY = 0.58   # the 2026-11-12 constant, written as "the point where 0.9 m of 3.6 remains (progress 0.75)" — it is progress 0.6475
                                 # (1.27 m remains); the 0.75 point is 0.6406. Kept as `in_lane_fraction_source: legacy_constant` (T-LC-IN-LANE-FRACTION)
STATES = ("keep", "prepare", "changing", "abort", "cooldown")
REASONS = ("disabled", "not_permitted", "no_candidate_lane", "no_incentive", "unsafe_follower", "unsafe_leader", "infeasible_budget",
           "regime_not_lmpc", "below_min_speed", "awaiting_coordinated_candidate", "confirming", "committed", "changing", "committed_past_abort_point", "aborted_follower", "aborted_leader",
           "aborting", "cooldown", "cancelled_by_request")


@dataclass(frozen=True)
class Neighbour:
    """A vehicle ahead of or behind the ego in some lane: bumper-to-bumper gap (≥ 0; 0 = alongside / overlapping) and its road speed."""
    gap_m: float
    speed_mps: float
    # Declared current simulator IDM driver preference, never a future schedule.
    # None preserves the legacy model for unobserved/unsupported sources.
    desired_speed_mps: Optional[float] = None


@dataclass
class LaneTraffic:
    leaders: Dict[int, Neighbour] = field(default_factory=dict)      # lane → nearest vehicle ahead
    followers: Dict[int, Neighbour] = field(default_factory=dict)    # lane → nearest vehicle behind

    def leader(self, lane: int) -> Optional[Neighbour]:
        return self.leaders.get(int(lane))

    def follower(self, lane: int) -> Optional[Neighbour]:
        return self.followers.get(int(lane))

    def add(self, lane: int, signed_gap_m: float, speed_mps: float, ahead: Optional[bool] = None,
            *, desired_speed_mps: Optional[float] = None) -> None:
        """signed_gap_m: bumper gap, + ahead of the ego, − behind (`ahead` overrides the sign — an alongside actor whose clipped gap is 0 keeps
        its side). The nearest per lane and side wins."""
        lane = int(lane)
        if desired_speed_mps is not None:
            desired_speed_mps = float(desired_speed_mps)
            if not math.isfinite(desired_speed_mps) or desired_speed_mps < 0:
                raise ValueError("Finite nonnegative observed driver desired speed required")
        if ahead is None:
            ahead = signed_gap_m >= 0.0
        gap = abs(float(signed_gap_m))
        book = self.leaders if ahead else self.followers
        cur = book.get(lane)
        if cur is None or gap < cur.gap_m:
            book[lane] = Neighbour(gap, float(speed_mps), desired_speed_mps)

    @staticmethod
    def lane_from_offset(lane_offset_m: float, lane_count: int, lane_width_m: float) -> int:
        n = max(1, int(lane_count))
        i = int(round(float(lane_offset_m) / max(float(lane_width_m), 0.1) + (n - 1) * 0.5))
        return min(max(i, 0), n - 1)

    @staticmethod
    def from_radar_candidate(vsd: Mapping[str, Any], *, lane_count: int, lane_width_m: float, range_offset_m: float) -> "LaneTraffic":
        """The Phase 3 sensor view: Unity's ONE forward-radar candidate (present or not), placed by its lane index (or its road-frame lane
        offset on a player that does not report the index), ahead/behind by the signed arc distance (centre-to-centre; `range_offset_m`
        = `acc.radar_range_offset_m` converts to a bumper gap), with its road speed (`radar_fwd_target_speed_mps`; the accepted lead's
        speed = ego − range rate when the field is absent)."""
        tr = LaneTraffic()
        present = float(vsd.get("radar_fwd_candidate_present", 0.0) or 0.0) > 0.5
        if not present:
            return tr
        lane_idx = vsd.get("radar_fwd_target_lane_index")
        try:
            lane_idx = int(lane_idx) if lane_idx is not None else -1
        except (TypeError, ValueError):
            lane_idx = -1
        if lane_idx < 0:
            lane_idx = LaneTraffic.lane_from_offset(float(vsd.get("radar_fwd_target_lane_offset_m", 0.0) or 0.0), lane_count, lane_width_m)
        arc = float(vsd.get("radar_fwd_target_arc_distance_m", 0.0) or 0.0)
        speed = vsd.get("radar_fwd_target_speed_mps")
        if speed is None or not math.isfinite(float(speed)):
            ego_v = float(vsd.get("speed", 0.0) or 0.0)
            speed = ego_v - float(vsd.get("radar_fwd_range_rate_mps", 0.0) or 0.0) if float(vsd.get("radar_fwd_detected", 0.0) or 0.0) > 0.5 else ego_v
        gap = abs(arc) - float(range_offset_m)
        gap = max(0.0, gap)
        tr.add(lane_idx, gap, float(speed), ahead=(arc >= 0.0))
        return tr

    @staticmethod
    def from_gt_lane_table(vsd: Mapping[str, Any], *, range_offset_m: float) -> "LaneTraffic":
        """Phase 4 (2026-11-14): Unity's ground-truth per-lane traffic table — `gtLaneLeaderGapM[lane]` / `gtLaneFollowerGapM[lane]` (centre-to-centre
        arc gaps, −1 = none) and the matching speeds — the view MOBIL is defined on (a leader AND a follower per lane). Gaps are converted to bumper
        gaps with `range_offset_m` (the radar convention), clipped at 0."""
        tr = LaneTraffic()
        def _row(key):
            try:
                return [float(x) for x in (vsd.get(key) or [])]
            except (TypeError, ValueError):
                return []
        lg, ls, fg, fs = _row("gtLaneLeaderGapM"), _row("gtLaneLeaderSpeedMps"), _row("gtLaneFollowerGapM"), _row("gtLaneFollowerSpeedMps")
        schema = vsd.get("gtLaneDesiredSpeedSchema", 0)
        if type(schema) is not int or schema not in (0, 1):
            raise ValueError("Unsupported lane traffic desired-speed schema")
        ld, fd = _row("gtLaneLeaderDesiredSpeedMps"), _row("gtLaneFollowerDesiredSpeedMps")
        if schema == 1:
            n = len(lg)
            if not n or any(len(a) != n for a in (ls, fg, fs, ld, fd)):
                raise ValueError("Complete paired lane traffic metadata required")
            for gaps, speeds, desired in ((lg, ls, ld), (fg, fs, fd)):
                for gap, speed, preference in zip(gaps, speeds, desired):
                    if (not all(math.isfinite(x) for x in (gap, speed, preference))
                            or gap < -1 or -1 < gap < 0
                            or gap >= 0 and (speed < 0 or preference < 0)
                            or gap == -1 and (speed != -1 or preference != -1)):
                        raise ValueError("Invalid paired lane traffic desired-speed metadata")
        for lane in range(len(lg)):
            if lg[lane] >= 0.0 and lane < len(ls):
                tr.add(lane, max(0.0, lg[lane] - float(range_offset_m)), ls[lane], ahead=True,
                       desired_speed_mps=ld[lane] if schema == 1 else None)
            if lane < len(fg) and fg[lane] >= 0.0 and lane < len(fs):
                tr.add(lane, max(0.0, fg[lane] - float(range_offset_m)), fs[lane], ahead=False,
                       desired_speed_mps=fd[lane] if schema == 1 else None)
        return tr


@dataclass
class LaneChangeConfig:
    enabled: bool = False
    politeness: float = 0.3
    keep_right_bias_mps2: float = 0.0        # Phase 4 (2026-11-14): Treiber's asymmetric MOBIL — added to the incentive toward the right-most lane, subtracted toward the left; 0 = symmetric
    traffic_source: str = "gt_lane_table"    # gt_lane_table (Unity's per-lane table, Phase 4) | radar_candidate (the Phase 3 single forward candidate)
    incentive_threshold_mps2: float = 0.3
    confirm_s: float = 1.0
    min_dwell_s: float = 5.0
    max_duration_s: float = 6.0
    abort_progress_max: float = 0.5
    min_speed_ratio: float = 0.5          # commit only at v ≥ ratio·v0: below it the IDM's free term is saturated (a_free ≈ a_max) and the incentive is a launch transient
    free_flow_speed_source: str = "free_flow_profile"   # 2026-11-26 (T-LC-DESIGN-SPEED-RAMPING): free_flow_profile = v0 is the speed the unified profile settles at here with
                                                        # no lead (target ∧ BASE profile ∧ posted limit); governor_reference = the legacy reading (the governor's output)
    in_lane_fraction_source: str = "lane_geometry"      # 2026-11-26 (T-LC-IN-LANE-FRACTION): lane_geometry = the path fraction at which the body
                                                        # (car_width_m) is wholly inside the target lane, from the lane width; legacy_constant = 0.58
    lateral_accel_budget_g: float = 0.10
    # T-LANE-CHANGE-TRACKING-OVERHEAD-RESERVE (2026-11-13): the IDENTIFIED ratio of the tracking controller's lateral-acceleration overhead to the
    # path's own during a change (seven 11-13 gate runs at 14.5 m/s: car − path = +0.37…+0.55 over a path of 0.93–0.94 → 0.40–0.59, mean 0.47; the
    # overhead scales with the path's curvature). The budget is the CAR's allowance, so the path is sized for a_path = a_remaining / (1 + ρ) and the
    # car lands on the budget instead of 1.4× it. 0.0 = the legacy sizing (the path takes the whole budget, perfect tracking assumed).
    tracking_overhead_ratio: float = 0.0
    abort_path_sizing: str = "two_phase"        # 2026-11-14 (T-LANE-CHANGE-ABORT-PATH-SIZING): two_phase = arrest then return (default); budget = one quintic within the budget; full_change = legacy
    abort_lateral_accel_budget_mps2: float = 1.5   # 2026-11-14 (T-LANE-CHANGE-ABORT-REACHABLE-SET): the ARREST of an aborted change is designed to this evasive
                                                   # allowance (= the scored comfort limit LANE_CHANGE_LATERAL_ACCEL_P95_MAX); 0 = the planned change's budget (legacy)
    abort_decision: str = "reachable_set"          # reachable_set: abort iff the body can stay on the origin side (predicted clearance ≥ 0) AND progress < the ceiling;
                                                   # progress: the legacy rule (progress < abort_progress_max alone)
    car_width_m: float = 1.9                       # the ego body (safety.car_width): the reachable set keeps lane_width/2 − car_width/2 of clearance to the divider
    abort_tracking_margin_m: float = 0.15          # IDENTIFIED 2026-11-14 (gate N, 5 L3 runs): the car runs 0.10–0.14 m beyond the planned arrest turnaround (the
                                                   # controller's lag on the arrest — the position analogue of tracking_overhead_ratio); max rounded up to 0.05.
                                                   # The reachable set is the CAR's: abort iff clearance − this ≥ 0. 0 = the reference's reachable set.
    # T-LC-IN-TIME-BRAKING-LEAD (2026-12-02): the in-time feasibility guard's prediction. `commit_speed` = the in-lane distance at the commit speed held
    # constant (the legacy rule: a lead that brakes after the commit carried the in-lane time past the bar — harness stop-and-go commit 7.1 m/s, in lane
    # after 6.45 s; Unity 11-26 6.97 / 7.58 s). `idm_following` = the car driven by the production IDM behind the physical lane's lead, that lead
    # extrapolated at its filtered deceleration (held if accelerating), until it has covered the in-lane distance (`predict_in_lane_time_s`), against
    # max_duration_s less `in_time_margin_s`. The default stays `commit_speed` until the Unity A/B in both cadence regimes promotes the new rule.
    in_time_prediction: str = "commit_speed"
    in_time_margin_s: float = 0.5            # IDENTIFIED on the 55-cell harness grid of 2026-12-01: truth − prediction median +0.30, p90 +0.50, max +0.60 s (the
                                             # harness car lags the ideal IDM integration); Unity's car lags the harness by 0.5–1.1 s (11-26) — re-identify there
    lead_accel_filter_tau_s: float = 0.5     # the lead's table speed differenced over the loop's uneven frames reads ±0.1–0.15 m/s² around the truth (C2 11-30:
                                             # p5 / p95 ±1.38 vs the profile's ±1.26); a 0.5 s first-order filter follows the stop-and-go peak within 2 %, lag 0.5 s
    idm: ACCParams = field(default_factory=ACCParams)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "LaneChangeConfig":
        lc = ((cfg.get("behavior") or {}).get("lane_change") or {}) if isinstance(cfg, Mapping) else {}
        traj = (cfg.get("trajectory") or {}) if isinstance(cfg, Mapping) else {}
        acc = (cfg.get("acc") or {}) if isinstance(cfg, Mapping) else {}
        return cls(
            enabled=bool(lc.get("enabled", False)),
            politeness=float(lc.get("politeness", 0.3)),
            keep_right_bias_mps2=float(lc.get("keep_right_bias_mps2", 0.0) or 0.0),
            traffic_source=str(lc.get("traffic_source", "gt_lane_table") or "gt_lane_table"),
            incentive_threshold_mps2=float(lc.get("incentive_threshold_mps2", 0.3)),
            confirm_s=float(lc.get("confirm_s", 1.0)),
            min_dwell_s=float(lc.get("min_dwell_s", 5.0)),
            max_duration_s=float(lc.get("max_duration_s", 6.0)),
            abort_progress_max=float(lc.get("abort_progress_max", 0.5)),
            min_speed_ratio=float(lc.get("min_speed_ratio", 0.5)),
            free_flow_speed_source=str(lc.get("free_flow_speed_source", "free_flow_profile") or "free_flow_profile"),
            in_lane_fraction_source=str(lc.get("in_lane_fraction_source", "lane_geometry") or "lane_geometry"),
            lateral_accel_budget_g=float(traj.get("lateral_accel_budget_g", 0.10) or 0.10),
            tracking_overhead_ratio=max(0.0, float(lc.get("tracking_overhead_ratio", 0.0) or 0.0)),
            abort_path_sizing=str(lc.get("abort_path_sizing", "two_phase") or "two_phase"),
            abort_lateral_accel_budget_mps2=max(0.0, float(lc.get("abort_lateral_accel_budget_mps2", 1.5) or 0.0)),
            abort_decision=str(lc.get("abort_decision", "reachable_set") or "reachable_set"),
            car_width_m=float(((cfg.get("safety") or {}) if isinstance(cfg, Mapping) else {}).get("car_width", 1.9) or 1.9),
            abort_tracking_margin_m=max(0.0, float(lc.get("abort_tracking_margin_m", 0.15) or 0.0)),
            in_time_prediction=str(lc.get("in_time_prediction", "commit_speed") or "commit_speed"),
            in_time_margin_s=max(0.0, float(lc.get("in_time_margin_s", 0.5) or 0.0)),
            lead_accel_filter_tau_s=max(0.0, float(lc.get("lead_accel_filter_tau_s", 0.5) or 0.0)),
            idm=ACCParams.from_config(dict(acc)),
        )

    def path_accel_budget_mps2(self, a_remaining_mps2: float) -> float:
        """The lateral acceleration the PATH may be designed for so that the CAR (path + the identified tracking overhead) meets `a_remaining`."""
        return float(a_remaining_mps2) / (1.0 + float(self.tracking_overhead_ratio))

    @property
    def b_safe_mps2(self) -> float:
        return float(self.idm.comfortable_decel_mps2)

    @property
    def lateral_accel_budget_mps2(self) -> float:
        return float(self.lateral_accel_budget_g) * G_MPS2


@dataclass(frozen=True)
class CoordinatedTiming:
    """Same-epoch qualified motion timing for one exact from-rest candidate."""
    time_s: float
    station_m: float
    speed_mps: float
    free_flow_mps: float
    origin_lane: int
    target_lane: int
    lane_count: int
    lane_width_m: float
    length_m: float
    in_lane_upper_s: float
    qualification_sha256: str

    def matches(self, observation, length_m):
        o = observation
        return (type(self.qualification_sha256) is str
                and len(self.qualification_sha256) == 64
                and all(c in '0123456789abcdef' for c in self.qualification_sha256)
                and all(type(v) in (int,float) and math.isfinite(v) for v in (self.time_s, self.station_m,
                    self.speed_mps, self.free_flow_mps, self.lane_width_m, self.length_m, self.in_lane_upper_s))
                and all(type(v) is int for v in (self.origin_lane,self.target_lane,self.lane_count))
                and self.in_lane_upper_s > 0
                and self.lane_count == o.lane_count and self.lane_width_m == o.lane_width_m
                and self.time_s == o.t and self.station_m == o.station_m
                and self.speed_mps == o.speed_mps and self.free_flow_mps == o.free_flow_speed_mps
                and self.origin_lane == o.physical_lane == o.current_target
                and self.target_lane == o.mandatory_target_lane
                and abs(self.target_lane-self.origin_lane) == 1
                and math.isclose(self.length_m, length_m, rel_tol=0., abs_tol=1e-7))


@dataclass(frozen=True)
class LaneChangeCancellation:
    """Internal withdrawal from a trusted purpose owner, not a qualification.

    The runtime must independently validate native/camera/permission provenance
    before populating this input. This type only binds that input to the exact
    current planner state. A source hash or reason alone never proves permission.
    """
    request_id: str
    source_sha256: str
    path_sha256: str
    time_s: float
    station_m: float
    speed_mps: float
    feedback_deadline_s: float
    origin_lane: int
    active_target_lane: int
    physical_lane: int
    lane_count: int
    lane_width_m: float

    @staticmethod
    def path_digest(path):
        import hashlib,json
        if type(path) is not LaneChangePath:
            raise ValueError('Current departure path required')
        return hashlib.sha256(json.dumps(path.to_dict(),sort_keys=True,
            allow_nan=False,separators=(',',':')).encode()).hexdigest()

    def __post_init__(self):
        if not isinstance(self.request_id,str) or not self.request_id or len(self.request_id)>128:
            raise ValueError('Bounded cancellation request identity required')
        for value in (self.source_sha256,self.path_sha256):
            if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError('Exact source and departure path fingerprints required')
        if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in
               (self.time_s,self.station_m,self.speed_mps,self.feedback_deadline_s,self.lane_width_m)):
            raise ValueError('Finite current cancellation state required')
        if self.feedback_deadline_s<self.time_s or self.lane_width_m<=0:
            raise ValueError('Original current feedback deadline/geometry required')
        if (any(type(v) is not int for v in (self.origin_lane,self.active_target_lane,self.physical_lane,self.lane_count))
                or self.lane_count<2 or abs(self.active_target_lane-self.origin_lane)!=1
                or not all(0<=v<self.lane_count for v in (self.origin_lane,self.active_target_lane,self.physical_lane))):
            raise ValueError('Current adjacent departure identity required')

    def matches(self, observation, path, origin_lane):
        o=observation
        try:
            if any(type(v) not in (int,float) or not math.isfinite(v)
                   for v in (o.t,o.station_m,o.speed_mps,o.lane_width_m)):
                return False
            if any(type(v) is not int for v in (o.physical_lane,o.current_target,o.lane_count)):
                return False
            return (self.time_s==o.t and self.station_m==o.station_m and self.speed_mps==o.speed_mps
                and o.t<=self.feedback_deadline_s and o.regime_is_lmpc is True
                and self.origin_lane==origin_lane==path.from_lane
                and self.active_target_lane==o.current_target==path.to_lane
                and self.physical_lane==o.physical_lane and self.lane_count==o.lane_count
                and self.lane_width_m==o.lane_width_m and math.isfinite(path.t0) and path.t0<=o.t
                and path.active(o.station_m)
                and self.path_sha256==self.path_digest(path))
        except (ValueError,TypeError,AttributeError):
            return False


@dataclass
class LaneChangeObservation:
    t: float                              # Unity time (s)
    station_m: float                      # distance travelled (m), monotonic — the path's parameter
    speed_mps: float
    free_flow_speed_mps: float            # the speed held here with no lead (`free_flow_speed`): sizes the path, gates the commit, MOBIL's v0
    lane_count: int
    lane_width_m: float
    physical_lane: int                    # the lane the car is IN (nearest centre)
    current_target: int                   # the lane the reference is on now
    traffic: LaneTraffic
    permitted: bool = False
    regime_is_lmpc: bool = True
    kappa_horizon: Optional[Sequence[Tuple[float, float]]] = None   # (distance_m, signed κ) ahead of the car
    mandatory_target_lane: Optional[int] = None  # route purpose; never bypasses safety/budget/confirmation/abort
    coordinated_timing: Optional[CoordinatedTiming] = None
    coordinated_departure_required: bool = False  # current gap may prepare; only an exact current full pass can depart
    cancellation: Optional[LaneChangeCancellation] = None  # trusted purpose withdrawal; runtime source binding required


@dataclass
class MobilTerms:
    lane: int
    incentive_mps2: float
    delta_a_ego: float
    delta_a_new_follower: float
    delta_a_old_follower: float
    a_ego_after: float
    a_new_follower_after: float
    safe: bool
    unsafe_reason: str = ""

    @property
    def safety_margin_mps2(self) -> float:
        return float(min(self.a_new_follower_after, self.a_ego_after))   # + b_safe is added by the caller for the recorded margin


def free_flow_speed(cfg: LaneChangeConfig, governor_reference_mps: Optional[float], free_flow_target_mps: Optional[float]) -> Optional[float]:
    """The planner's v0 from the two readings the speed chain offers (T-LC-DESIGN-SPEED-RAMPING, 2026-11-26). `free_flow_target_mps` is
    `control.speed_governor.free_flow_target_speed` — None where no profile owns the speed, and the governor's reference then stands in.
    The one selection rule for the orchestrator and the harness."""
    if str(cfg.free_flow_speed_source) == "free_flow_profile" and free_flow_target_mps is not None:
        return float(free_flow_target_mps)
    return governor_reference_mps


def in_lane_path_fraction(cfg: "LaneChangeConfig", lane_width_m: float) -> float:
    """The fraction of the change's length after which the car counts as IN the target lane — the in-time feasibility guard's ruler. One rule
    for the planner and for `tools/lane_change_analysis.decision_contract`, which replays it from a recording's config snapshot."""
    if str(cfg.in_lane_fraction_source) == "legacy_constant":
        return IN_LANE_FRACTION_LEGACY
    return in_lane_fraction(lane_width_m, cfg.car_width_m)


def _idm(p: ACCParams, v: float, v0: float, leader: Optional[Neighbour]) -> float:
    if leader is None:
        return idm_acceleration(p, v, v0, FREE_GAP_M, 0.0)
    return idm_acceleration(p, v, v0, leader.gap_m, v - leader.speed_mps)


def mobil_terms(cfg: LaneChangeConfig, v: float, v0: float, from_lane: int, to_lane: int, traffic: LaneTraffic,
                car_length_m: float = 4.43) -> MobilTerms:
    """MOBIL's incentive and safety terms for the ego moving from `from_lane` to `to_lane` (Treiber & Kesting 2007, symmetric form)."""
    p = cfg.idm
    lead_c = traffic.leader(from_lane)
    lead_n = traffic.leader(to_lane)
    fol_n = traffic.follower(to_lane)
    fol_o = traffic.follower(from_lane)
    # ego
    a_c = _idm(p, v, v0, lead_c)
    a_c_new = _idm(p, v, v0, lead_n)
    # new follower: today behind lead_n (or free); after the change behind the ego
    if fol_n is not None:
        follower_v0 = fol_n.desired_speed_mps if fol_n.desired_speed_mps is not None else v0
        if lead_n is not None:
            a_n = idm_acceleration(p, fol_n.speed_mps, follower_v0, fol_n.gap_m + car_length_m + lead_n.gap_m, fol_n.speed_mps - lead_n.speed_mps)
        else:
            a_n = idm_acceleration(p, fol_n.speed_mps, follower_v0, FREE_GAP_M, 0.0)
        a_n_after = idm_acceleration(p, fol_n.speed_mps, follower_v0, fol_n.gap_m, fol_n.speed_mps - v)
    else:
        a_n = a_n_after = idm_acceleration(p, v, v0, FREE_GAP_M, 0.0)
    # old follower: today behind the ego; after the change behind lead_c (or free)
    if fol_o is not None:
        follower_v0 = fol_o.desired_speed_mps if fol_o.desired_speed_mps is not None else v0
        a_o = idm_acceleration(p, fol_o.speed_mps, follower_v0, fol_o.gap_m, fol_o.speed_mps - v)
        if lead_c is not None:
            a_o_after = idm_acceleration(p, fol_o.speed_mps, follower_v0, fol_o.gap_m + car_length_m + lead_c.gap_m, fol_o.speed_mps - lead_c.speed_mps)
        else:
            a_o_after = idm_acceleration(p, fol_o.speed_mps, follower_v0, FREE_GAP_M, 0.0)
    else:
        a_o = a_o_after = 0.0
    d_ego = a_c_new - a_c
    d_n = a_n_after - a_n
    d_o = a_o_after - a_o
    incentive = d_ego + cfg.politeness * (d_n + d_o)
    # Phase 4 (2026-11-14): the asymmetric (keep-right) form — Treiber & Kesting's Δa_bias favours the right-most lane (index N−1): + toward the right,
    # − toward the left. Bounded by physics, not tuned: it must exceed Δa_th for a free-lane return and stay below the pass incentive (+1.5 at 15 vs 10 m/s)
    # so a slow right-lane lead is never re-joined (−1.5 + bias < Δa_th). 0 = the symmetric Phase-3 form.
    if cfg.keep_right_bias_mps2 != 0.0:
        incentive += cfg.keep_right_bias_mps2 if int(to_lane) > int(from_lane) else -cfg.keep_right_bias_mps2
    safe, why = True, ""
    if fol_n is not None and a_n_after < -cfg.b_safe_mps2:
        safe, why = False, "unsafe_follower"
    elif lead_n is not None and a_c_new < -cfg.b_safe_mps2:
        safe, why = False, "unsafe_leader"
    return MobilTerms(lane=int(to_lane), incentive_mps2=float(incentive), delta_a_ego=float(d_ego), delta_a_new_follower=float(d_n),
                      delta_a_old_follower=float(d_o), a_ego_after=float(a_c_new), a_new_follower_after=float(a_n_after), safe=safe,
                      unsafe_reason=why)


def remaining_budget_mps2(cfg: LaneChangeConfig, speed_mps: float, kappa_horizon: Optional[Sequence[Tuple[float, float]]],
                          duration_guess_s: float) -> Tuple[float, float]:
    """(a_remaining, κ_max): the lateral budget left after the road's own κ·v² over the distance the change will cover."""
    a_budget = cfg.lateral_accel_budget_mps2
    v = max(float(speed_mps), 0.0)
    k_max = 0.0
    if kappa_horizon:
        reach = v * float(duration_guess_s)
        ks = [abs(float(k)) for d, k in kappa_horizon if float(d) <= reach + 1e-9 and math.isfinite(float(k))]
        if ks:
            k_max = max(ks)
    return a_budget - k_max * v * v, k_max


def change_duration_s(cfg: LaneChangeConfig, lane_width_m: float, speed_mps: float,
                      kappa_horizon: Optional[Sequence[Tuple[float, float]]]) -> Tuple[float, float]:
    """The path duration from the remaining budget (one refinement of the reach) and the remaining budget itself."""
    # 2026-11-13 (T-LANE-CHANGE-TRACKING-OVERHEAD-RESERVE): the road's κ·v² comes off the car's budget first; what is left is split between the path and
    # the controller's identified overhead — the path is designed for a_rem / (1 + ρ) so the CAR meets a_rem.
    t_straight = duration_from_budget(lane_width_m, cfg.path_accel_budget_mps2(cfg.lateral_accel_budget_mps2))
    a_rem, _ = remaining_budget_mps2(cfg, speed_mps, kappa_horizon, t_straight)
    t = duration_from_budget(lane_width_m, cfg.path_accel_budget_mps2(a_rem))
    if math.isfinite(t):
        a_rem, _ = remaining_budget_mps2(cfg, speed_mps, kappa_horizon, t)
        t = duration_from_budget(lane_width_m, cfg.path_accel_budget_mps2(a_rem))
    return t, a_rem


ABORT_T_MIN_S = 1.0          # the shortest abort path considered (one second at the design speed)


def abort_path_length_m(cfg: LaneChangeConfig, path: LaneChangePath, u: float, y_target: float, v_d: float, full_length_m: float,
                        a_remaining_mps2: float) -> float:
    """The abort path's length (T-LANE-CHANGE-ABORT-PATH-SIZING, 2026-11-14).

    `full_change` (legacy, kill-switch): the full change's budget length. A reversal that starts with the OUTGOING slope and runs the full
    80 m first carries the car ~1 m further into the lane it aborted from before bringing it back (Unity 2026-11-14 L3: the reference dipped
    0.97 m and the car 1.03 m for 2.5 s at 15 m/s — the body over the divider; harness 0.77 / 0.78): the header had read the excursion only up
    to the abort frame (0.13 m). The comment that chose it feared a SHORT fixed path (17 m → κ 0.015, steering saturated) — the right length is
    neither fixed: `budget` = the SHORTEST matched-state quintic whose peak lateral acceleration at the design speed is within the PATH budget
    a_rem / (1 + ρ), the bound the change itself is designed to. Peak accel is monotone in L for a matched-state profile (velocity reversal and
    displacement both ease with length), so a bisection between v_d·ABORT_T_MIN_S and the full length finds it; the excursion is then the
    physics of arresting the lateral velocity within the budget (ẏ²/2a ≈ 0.2 m) plus the return, and κ_peak = a_path / v_d² stays under the
    LMPC's κ range at every commit speed (0.5·v0 ≥ 7 m/s → ≤ 0.015). Falls back to the full length when even that exceeds the budget (the road's
    κ·v² ate it) — the legacy behaviour, never a sharper path."""
    if str(cfg.abort_path_sizing) != "budget" or not math.isfinite(full_length_m):
        return float(full_length_m)
    a_path = cfg.path_accel_budget_mps2(a_remaining_mps2)
    if not (a_path > 0.0):
        return float(full_length_m)
    lo = max(float(v_d) * ABORT_T_MIN_S, 1.0)
    hi = max(float(full_length_m), lo)

    def peak(L: float) -> float:
        return path.reversed_from(u, y_target, L, path.from_lane).peak_lateral_accel(v_d)

    if peak(hi) > a_path:
        return hi
    if peak(lo) <= a_path:
        return lo
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if peak(mid) <= a_path:
            hi = mid
        else:
            lo = mid
    return hi


def abort_reachable(cfg: LaneChangeConfig, path: LaneChangePath, u: float, y_origin: float, origin_lane: int, lane_width_m: float,
                    v_d: float, a_rem: float, *, t: float = float("nan")) -> Tuple[bool, float, float, Any]:
    """T-LANE-CHANGE-ABORT-REACHABLE-SET (2026-11-14): can an abort from the path's state at station u keep the car's BODY on the origin side of the
    divider? Builds the two-phase return — ARREST at the evasive budget (abort_lateral_accel_budget_mps2; 0 = the planned budget), RETURN at the
    planned budget a_rem/(1+ρ) — and reads its turnaround offset: clearance = (lane_width/2 − car_width/2) − |turnaround − origin centre|.
    Returns (reachable, clearance_m, turnaround_m, return_path). Measured 2026-11-14 on the 12.6 m/s L3 path: at progress 0.18 / 0.21 the clearance is
    +0.63 / +0.48 at 1.5 m/s² (+0.45 / +0.20 at the comfort budget), at 0.25 +0.23, at 0.30 −0.14: the point of no return is ≈ 0.27, not 0.5."""
    a_path = cfg.path_accel_budget_mps2(a_rem)
    ret = arrest_then_return(path, u, y_origin, origin_lane, a_path, v_d, a_arrest_mps2=cfg.abort_lateral_accel_budget_mps2, t=t)
    turnaround = float(ret.turnaround_offset)
    clearance = (float(lane_width_m) / 2.0 - float(cfg.car_width_m) / 2.0) - abs(turnaround - float(y_origin))
    # the CAR overshoots the planned turnaround by the controller's identified share (gate N: +0.10…+0.14 m) — the reachable set is the car's
    return bool(clearance - float(cfg.abort_tracking_margin_m) >= 0.0), float(clearance), turnaround, ret


@dataclass
class LaneChangeDecision:
    target_lane: int
    state: str
    reason: str
    incentive_mps2: float = float("nan")
    safety_margin_mps2: float = float("nan")      # min(a_new_follower_after, a_ego_after) + b_safe; ≥ 0 = safe
    duration_s: float = float("nan")              # nominal: length / design speed
    length_m: float = float("nan")
    progress: float = float("nan")
    candidate_lane: int = -1
    path: Optional[LaneChangePath] = None
    abort_clearance_m: float = float("nan")       # 2026-11-14: the reachable set's predicted body clearance to the divider at an unsafe frame (≥ 0 = an abort can keep the body in lane)
    abort_turnaround_m: float = float("nan")      # the planned turnaround offset (road frame) of the abort path evaluated at that frame
    in_lane_predicted_s: float = float("nan")     # 2026-12-02 (T-LC-IN-TIME-BRAKING-LEAD): the guard's predicted in-lane time where it was evaluated (confirming /
                                                  # committed / infeasible_budget); nan elsewhere

    cancellation_request_id: str = ""  # purpose identity; not a safety-hazard classification

    def as_record(self) -> Dict[str, Any]:
        return {"lane_change_state": self.state, "lane_change_reason": self.reason, "lane_change_incentive_mps2": self.incentive_mps2,
                "lane_change_safety_margin_mps2": self.safety_margin_mps2, "lane_change_progress": self.progress,
                "lane_change_duration_s": self.duration_s, "lane_change_length_m": self.length_m, "target_lane_index": self.target_lane,
                "lane_change_abort_clearance_m": self.abort_clearance_m, "lane_change_abort_turnaround_m": self.abort_turnaround_m,
                "lane_change_in_lane_predicted_s": self.in_lane_predicted_s}


PREDICT_DT_S = 0.05            # the in-time prediction's own integration step — independent of the loop's frame rate
PREDICT_HORIZON_S = 40.0       # a change not predicted in lane within this is never (inf)
LEAD_RESET_GAP_JUMP_M = 20.0   # a lane's leader gap that jumps by more than this between two frames is a different car: its acceleration estimate restarts


class LeadAccelerationEstimator:
    """T-LC-IN-TIME-BRAKING-LEAD (2026-12-02): a first-order filtered derivative of each lane's leader speed over the planner's own frames — the lead's
    acceleration the in-time prediction extrapolates. `tau_s` is a TIME constant (never a per-frame alpha): Unity's table speed differenced over
    the loop's uneven frames reads ±0.1–0.15 m/s² around the truth. The estimate restarts when the lane has no leader or its gap jumps
    (LEAD_RESET_GAP_JUMP_M). The harness and `tools/lane_change_analysis.decision_contract` run this same class over their frames."""

    SAMPLE_CONTRACT = "idempotent_same_native_epoch_v1"
    LEGACY_SAMPLE_CONTRACT = "duplicate_epoch_reset_v0"

    def __init__(self, tau_s: float, *, sample_contract: str = SAMPLE_CONTRACT):
        if sample_contract not in (self.SAMPLE_CONTRACT, self.LEGACY_SAMPLE_CONTRACT):
            raise ValueError("Unknown lead-acceleration sample contract")
        self.sample_contract = sample_contract
        self.tau_s = max(0.0, float(tau_s))
        self._state: Dict[int, Tuple[float, float, float, float]] = {}      # lane → (t, leader speed, leader gap, filtered acceleration)

    def update(self, t: float, traffic: LaneTraffic) -> None:
        seen = set()
        for lane, nb in traffic.leaders.items():
            lane = int(lane); seen.add(lane); prev = self._state.get(lane)
            if prev is None or t < prev[0] or abs(float(nb.gap_m) - prev[2]) > LEAD_RESET_GAP_JUMP_M:
                self._state[lane] = (float(t), float(nb.speed_mps), float(nb.gap_m), 0.0)
                continue
            if t == prev[0]:
                if self.sample_contract == self.LEGACY_SAMPLE_CONTRACT:
                    self._state[lane] = (float(t), float(nb.speed_mps), float(nb.gap_m), 0.0)
                # Re-reading one native sensor packet adds no time or evidence.
                # Keep its braking estimate: resetting to zero makes the in-time
                # guard optimistically treat a braking lead as constant-speed.
                continue
            dt = float(t) - prev[0]
            raw = (float(nb.speed_mps) - prev[1]) / dt
            k = dt / (self.tau_s + dt) if self.tau_s > 0.0 else 1.0
            self._state[lane] = (float(t), float(nb.speed_mps), float(nb.gap_m), prev[3] + k * (raw - prev[3]))
        for lane in [l for l in self._state if l not in seen]:
            del self._state[lane]

    def accel(self, lane: int) -> float:
        st = self._state.get(int(lane))
        return float(st[3]) if st is not None else 0.0


def predict_in_lane_time_s(cfg: LaneChangeConfig, lane_width_m: float, length_m: float, ego_speed_mps: float, free_flow_speed_mps: float,
                           leader: Optional[Neighbour], leader_accel_mps2: float = 0.0, dt: float = PREDICT_DT_S) -> float:
    """T-LC-IN-TIME-BRAKING-LEAD (2026-12-02): the time for the car to cover a change's in-lane distance — `in_lane_path_fraction × length` — when it is
    driven by the production IDM behind the physical lane's lead for the whole of it (the ACC holds that lead until the body has crossed the line,
    and the harness grid shows the car still lead-limited at the in-lane point). The lead is extrapolated at its filtered DECELERATION, held at its
    speed if it is accelerating (a gain the planner does not bank), floored at 0. `leader` None = a free road (the free IDM toward v0). One rule
    for the planner and for `tools/lane_change_analysis.decision_contract`, which replays it from a recording. inf = not within PREDICT_HORIZON_S."""
    dist = float(in_lane_path_fraction(cfg, lane_width_m)) * float(length_m)
    v = max(0.0, float(ego_speed_mps)); v0 = max(float(free_flow_speed_mps), SPEED_FLOOR_MPS)
    if leader is None:
        gap, v_l0, a_l = FREE_GAP_M, 0.0, 0.0
    else:
        gap, v_l0 = max(0.0, float(leader.gap_m)), max(0.0, float(leader.speed_mps))
        a_l = min(0.0, float(leader_accel_mps2)) if math.isfinite(float(leader_accel_mps2)) else 0.0
    s = t = 0.0
    while s < dist:
        if t >= PREDICT_HORIZON_S:
            return float("inf")
        v_l = max(0.0, v_l0 + a_l * t)
        a = _idm(cfg.idm, v, v0, None if leader is None else Neighbour(gap, v_l))      # already clamped to [−4b, a]
        v = max(0.0, v + a * dt)
        s += v * dt; gap = max(0.0, gap + (v_l - v) * dt); t += dt
    return t


class LaneChangePlanner:
    """The behaviour layer's state machine: keep → prepare → changing → cooldown → keep, with abort while on the origin side."""

    def __init__(self, cfg: LaneChangeConfig):
        self.cfg = cfg
        self.reset()

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "LaneChangePlanner":
        return cls(LaneChangeConfig.from_config(cfg))

    def reset(self) -> None:
        self.state = "keep"
        self.target: Optional[int] = None
        self.path: Optional[LaneChangePath] = None
        self.prepare_lane: int = -1
        self.prepare_since: float = float("nan")
        self.cooldown_until: float = float("-inf")
        self.origin_lane: int = -1
        self.last: Optional[LaneChangeDecision] = None
        self.lead_accel = LeadAccelerationEstimator(self.cfg.lead_accel_filter_tau_s)   # 2026-12-02: the leads' filtered accelerations, per lane

    # -- helpers -------------------------------------------------------------------------------------------------
    def _decide(self, obs: LaneChangeObservation, **kw) -> LaneChangeDecision:
        d = LaneChangeDecision(target_lane=int(kw.pop("target_lane", obs.current_target)), state=self.state, path=self.path, **kw)
        if self.path is not None:
            d.progress = self.path.progress(obs.station_m)
            d.duration_s = self.path.duration_s
            d.length_m = self.path.length_m
        self.last = d
        return d

    def _begin_confirmation(self, lane: int, time_s: float) -> None:
        if self.prepare_lane != lane or not math.isfinite(self.prepare_since):
            self.prepare_lane = lane
            self.prepare_since = time_s
        self.state = "prepare"

    def _candidates(self, obs: LaneChangeObservation) -> list:
        if obs.mandatory_target_lane is not None:
            goal = obs.mandatory_target_lane
            if type(goal) is not int or not 0 <= goal < obs.lane_count:
                raise ValueError("Mandatory lane request outside declared lane topology")
            if goal == obs.current_target:
                return []
            adjacent = obs.physical_lane + (1 if goal > obs.physical_lane else -1)
            return [adjacent] if 0 <= adjacent < obs.lane_count and adjacent != obs.current_target else []
        lanes = []
        for j in (obs.physical_lane - 1, obs.physical_lane + 1):
            if 0 <= j < obs.lane_count and j != obs.current_target:
                lanes.append(j)
        return lanes

    def _in_lane_time_s(self, obs: LaneChangeObservation, dur: float, v_d: float) -> Tuple[float, float]:
        """(the predicted in-lane time, the bar it is judged against) — the in-time feasibility guard for a path `dur × v_d` long.
        `commit_speed`: the in-lane distance at the commit speed held constant, against max_duration_s — a slow car on a long path waits.
        `idm_following` (T-LC-IN-TIME-BRAKING-LEAD, 2026-12-02): the car DRIVEN by the IDM behind the lead it is leaving, that lead extrapolated at its
        filtered deceleration (`predict_in_lane_time_s`), against the bar less the identified model margin. Behind a stop-and-go lead the commit-speed
        rule admitted exactly the commits that landed on the lead's braking phase (harness grid 12-01: four of four in lane late, 6.15–13.85 s) and
        refused the three that succeed — the commit speed is the lead's speed lagged, so it first clears the floor as the lead brakes."""
        cfg = self.cfg
        if not math.isfinite(dur):
            return float("inf"), cfg.max_duration_s
        timing = obs.coordinated_timing
        if isinstance(timing, CoordinatedTiming) and timing.matches(obs, dur*v_d):
            bar = cfg.max_duration_s - (cfg.in_time_margin_s if str(cfg.in_time_prediction) == "idm_following" else 0.)
            return timing.in_lane_upper_s, bar
        if str(cfg.in_time_prediction) == "idm_following":
            return (predict_in_lane_time_s(cfg, obs.lane_width_m, dur * v_d, obs.speed_mps, obs.free_flow_speed_mps,
                                           obs.traffic.leader(obs.physical_lane), self.lead_accel.accel(obs.physical_lane)),
                    cfg.max_duration_s - cfg.in_time_margin_s)
        return in_lane_path_fraction(cfg, obs.lane_width_m) * dur * v_d / max(obs.speed_mps, SPEED_FLOOR_MPS), cfg.max_duration_s

    # -- the per-frame step ---------------------------------------------------------------------------------------
    def step(self, obs: LaneChangeObservation) -> LaneChangeDecision:
        cfg = self.cfg
        t = float(obs.t)
        if not cfg.enabled:
            self.state = "keep"; self.path = None
            return self._decide(obs, reason="disabled", target_lane=obs.current_target)
        if self.target is None:
            self.target = int(obs.current_target)
        self.lead_accel.update(t, obs.traffic)

        if self.state in ("changing", "abort"):
            assert self.path is not None
            if self.path.finished(obs.station_m):
                self.state = "cooldown"
                self.cooldown_until = t + cfg.min_dwell_s
                return self._decide(obs, reason="cooldown", target_lane=self.target)
            if self.state == "changing":
                terms = mobil_terms(cfg, obs.speed_mps, obs.free_flow_speed_mps, self.origin_lane, self.target, obs.traffic)
                margin = terms.safety_margin_mps2 + cfg.b_safe_mps2
                request = obs.cancellation
                withdraw = (type(request) is LaneChangeCancellation
                    and str(cfg.abort_decision) == "reachable_set" and str(cfg.abort_path_sizing) == "two_phase"
                    and request.matches(obs, self.path, self.origin_lane))
                if not terms.safe or withdraw:
                    back = lane_center_offset(self.origin_lane, obs.lane_count, obs.lane_width_m)
                    dur_r, a_rem_r = change_duration_s(cfg, obs.lane_width_m, obs.speed_mps, obs.kappa_horizon)
                    v_d_r = max(obs.speed_mps, self.path.design_speed_mps, SPEED_FLOOR_MPS)
                    # T-LANE-CHANGE-ABORT-REACHABLE-SET (2026-11-14): the abort decision reads what the car can still do — the predicted body clearance of the
                    # two-phase return with the evasive arrest budget — not a progress fraction alone (abort_progress_max 0.5 permitted aborts that would have
                    # crossed the divider by 0.8–1.0 m; the body stays in lane only up to progress ≈ 0.27 at 1.5 m/s²). The progress ceiling is kept.
                    reachable, clearance, turnaround, ret_path = abort_reachable(cfg, self.path, obs.station_m, back, self.origin_lane, obs.lane_width_m, v_d_r, a_rem_r, t=t)
                    within_ceiling = self.path.progress(obs.station_m) < cfg.abort_progress_max
                    do_abort = (within_ceiling and reachable) if str(cfg.abort_decision) == "reachable_set" else within_ceiling
                    if do_abort:
                        # until 2026-11-14 the return path was sized like a full change (the whole lane width's budget duration at the design speed) because
                        # a reversal starts with the outgoing slope and a FIXED short path made it sharper than the change (harness: a 17 m return peaked at
                        # κ 0.015, the steering saturated and the car overshot the origin lane by 1.5 m) — `full_change` keeps that (kill-switch)
                        dur, a_rem = change_duration_s(cfg, obs.lane_width_m, obs.speed_mps, obs.kappa_horizon)
                        dur = min(dur if math.isfinite(dur) else cfg.max_duration_s, cfg.max_duration_s)
                        v_d = max(obs.speed_mps, self.path.design_speed_mps, SPEED_FLOOR_MPS)
                        # 2026-11-14 (T-LANE-CHANGE-ABORT-PATH-SIZING): the comment above described the FULL-change sizing; that return swung the car
                        # ~1 m into the aborted lane for 2.5 s (Unity L3 1.03 m) — `budget` sizes the return to the path budget instead (abort_path_length_m)
                        if str(cfg.abort_path_sizing) == "two_phase":
                            # arrest the lateral velocity (evasive budget), then a from-rest return at the planned budget — the path the reachable set was read from
                            self.path = ret_path
                        else:
                            length = abort_path_length_m(cfg, self.path, obs.station_m, back, v_d, dur * v_d, a_rem)
                            self.path = self.path.reversed_from(obs.station_m, back, length, self.origin_lane, t=t)
                        self.target = self.origin_lane
                        self.state = "abort"
                        return self._decide(obs, reason=("aborted_" + terms.unsafe_reason.split("_", 1)[1]) if not terms.safe else "cancelled_by_request",
                                            cancellation_request_id=request.request_id if terms.safe else "", target_lane=self.target,
                                            incentive_mps2=terms.incentive_mps2, safety_margin_mps2=margin, candidate_lane=terms.lane,
                                            abort_clearance_m=clearance, abort_turnaround_m=turnaround)
                    return self._decide(obs, reason="committed_past_abort_point", target_lane=self.target,
                                        incentive_mps2=terms.incentive_mps2, safety_margin_mps2=margin, candidate_lane=terms.lane,
                                        abort_clearance_m=clearance, abort_turnaround_m=turnaround)
                return self._decide(obs, reason="changing", target_lane=self.target, incentive_mps2=terms.incentive_mps2,
                                    safety_margin_mps2=margin, candidate_lane=terms.lane)
            return self._decide(obs, reason="aborting", target_lane=self.target)

        if self.state == "cooldown":
            if t < self.cooldown_until:
                return self._decide(obs, reason="cooldown", target_lane=self.target)
            self.state = "keep"; self.path = None

        # keep / prepare: evaluate the adjacent lanes
        self.target = int(obs.current_target)
        if not obs.permitted:
            self.state = "keep"; self.prepare_lane = -1
            return self._decide(obs, reason="not_permitted", target_lane=self.target, incentive_mps2=0.0)
        if obs.speed_mps < cfg.min_speed_ratio * max(obs.free_flow_speed_mps, SPEED_FLOOR_MPS):
            # MOBIL's terms are meaningful only where the IDM's free term is speed-sensitive; the first Unity gate run committed at 4.5 m/s during
            # the launch on a 0.34 m/s² transient (both accelerations at a_max). A validity condition of the model, checked before its terms.
            self.state = "keep"; self.prepare_lane = -1
            return self._decide(obs, reason="below_min_speed", target_lane=self.target, incentive_mps2=float("nan"))
        cands = self._candidates(obs)
        if not cands:
            self.state = "keep"; self.prepare_lane = -1
            return self._decide(obs, reason="no_candidate_lane", target_lane=self.target, incentive_mps2=0.0)
        terms = [mobil_terms(cfg, obs.speed_mps, obs.free_flow_speed_mps, obs.physical_lane, j, obs.traffic) for j in cands]
        best = max(terms, key=lambda x: x.incentive_mps2)
        margin = best.safety_margin_mps2 + cfg.b_safe_mps2
        common = dict(incentive_mps2=best.incentive_mps2, safety_margin_mps2=margin, candidate_lane=best.lane)
        if not best.safe:                                   # the safety criterion is a hard constraint — reported before the utility
            self.state = "keep"; self.prepare_lane = -1
            return self._decide(obs, reason=best.unsafe_reason, target_lane=self.target, **common)
        if obs.mandatory_target_lane is None and best.incentive_mps2 <= cfg.incentive_threshold_mps2:
            self.state = "keep"; self.prepare_lane = -1
            return self._decide(obs, reason="no_incentive", target_lane=self.target, **common)
        dur, a_rem = change_duration_s(cfg, obs.lane_width_m, obs.speed_mps, obs.kappa_horizon)
        # feasibility in TIME: the car must reach the target lane (the in-lane point of the path, sized for the free-flow speed) within the bar —
        # `_in_lane_time_s` holds the two rules (the commit speed held, or the car driven by the IDM behind the lead it is leaving)
        v_d_feas = max(obs.speed_mps, obs.free_flow_speed_mps, SPEED_FLOOR_MPS)
        if (obs.coordinated_departure_required
                and not (isinstance(obs.coordinated_timing, CoordinatedTiming)
                         and obs.coordinated_timing.matches(obs, dur * v_d_feas))):
            # Preparing does not move the reference. Preserve the existing
            # measured-gap confirmation while a future candidate is blocked;
            # never fall back to a nominal timing rule to authorize departure.
            if not math.isfinite(dur):
                self.state = "keep"; self.prepare_lane = -1
                return self._decide(obs, reason="infeasible_budget", target_lane=self.target,
                                    duration_s=dur, **common)
            if not obs.regime_is_lmpc:
                self.state = "keep"; self.prepare_lane = -1
                return self._decide(obs, reason="regime_not_lmpc", target_lane=self.target,
                                    duration_s=dur, **common)
            self._begin_confirmation(best.lane, t)
            return self._decide(obs, reason="awaiting_coordinated_candidate", target_lane=self.target,
                                duration_s=dur, **common)
        t_in_lane, t_bar = self._in_lane_time_s(obs, dur, v_d_feas)
        if not math.isfinite(dur) or t_in_lane > t_bar:
            self.state = "keep"; self.prepare_lane = -1
            return self._decide(obs, reason="infeasible_budget", target_lane=self.target, duration_s=dur, in_lane_predicted_s=t_in_lane, **common)
        if not obs.regime_is_lmpc:
            self.state = "keep"; self.prepare_lane = -1
            return self._decide(obs, reason="regime_not_lmpc", target_lane=self.target, duration_s=dur, **common)
        # confirm in time
        self._begin_confirmation(best.lane, t)
        if t - self.prepare_since < cfg.confirm_s:
            return self._decide(obs, reason="confirming", target_lane=self.target, duration_s=dur, in_lane_predicted_s=t_in_lane, **common)
        # commit: the path starts from the current reference (the origin lane's centre), at rest
        y0 = lane_center_offset(obs.current_target, obs.lane_count, obs.lane_width_m)
        y1 = lane_center_offset(best.lane, obs.lane_count, obs.lane_width_m)
        self.origin_lane = int(obs.current_target)
        # The path is GEOMETRY: length = design speed × the budget duration. The design speed is the FREE-FLOW speed (or the current speed
        # if higher): lateral acceleration on a geometric path scales with v², and a car that commits below v0 accelerates toward v0 once the
        # ACC releases the old lead (Unity 2026-11-12 run 2: committed at 8.5 m/s, path sized for 8.5, lateral accel p95 1.68 at 15 m/s).
        v_d = max(obs.speed_mps, obs.free_flow_speed_mps, SPEED_FLOOR_MPS)
        self.path = LaneChangePath.minimum_jerk(obs.station_m, y0, y1, dur * v_d, self.origin_lane, best.lane, design_speed_mps=v_d, t0=t)
        self.target = int(best.lane)
        self.state = "changing"
        self.prepare_lane = -1; self.prepare_since = float("nan")
        return self._decide(obs, reason="committed", target_lane=self.target, duration_s=dur, in_lane_predicted_s=t_in_lane, **common)
