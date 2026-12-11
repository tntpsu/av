"""Describe existing decisions without evaluating or authorizing new motion."""
import math

from av_stack.lane_change_reference import SPEED_FLOOR_MPS


SCHEMA = "exit_decision_diagnostics_v1"
STATUSES = {"pass", "fail", "not_evaluated", "not_applicable"}
AFTER_GAP = {"no_incentive", "infeasible_budget", "regime_not_lmpc", "confirming", "committed"}
TIME_EVALUATED = {"infeasible_budget", "regime_not_lmpc", "confirming", "committed"}


def number(value):
    return float(value) if type(value) in (float, int) and math.isfinite(value) else None


def unavailable(reason, time_s=None):
    return dict(
        schema_version=SCHEMA,
        command_authority=False,
        read_only=True,
        whole_maneuver_feasibility="not_evaluated",
        time_s=number(time_s),
        outcome="unavailable",
        reason=reason,
        checks={},
        blockers=[],
        future_profile_alignment=dict(status="not_evaluated", reason=reason),
    )


def describe(
    *,
    row,
    decision,
    observation,
    cfg,
    goal_lane,
    road_permitted,
    speed_context,
    yield_plan=None,
    prepare_since=None,
    cooldown_until=None
):
    """Only read already computed route/decision results and timer snapshots.

    No planner/monitor/controller instance is accepted. Not-permitted checks
    stay unevaluated; the yield proposal's current gap is a separate observation.
    """
    now = number(observation.t)
    if (
        now is None
        or not row.get("source_available")
        or number(row.get("time_s")) is None
        or abs(now - row["time_s"]) > 1e-6
    ):
        return unavailable("route_snapshot_unavailable_or_epoch_mismatch", now)
    y = yield_plan or {}
    reason = decision.reason
    checks = {}

    def check(name, status, category, detail):
        checks[name] = dict(status=status, category=category, reason=detail)

    def state(value):
        return "pass" if value else "fail"

    requested = row.get("requested") is True
    terminal = row["state"] in ("abort", "missed_exit", "exit_following")
    crossing_wanted = requested and observation.physical_lane != goal_lane and not terminal
    check("route_request", state(requested), "intent", "explicit_route_request")
    check("mapped_lane_permission", state(road_permitted), "road", "existing_lane_permission")
    traffic = row.get("traffic", {})
    covered = all(traffic.get(k) for k in ("fresh", "front", "side", "rear"))
    check("traffic_coverage", state(covered), "source", "existing_route_coverage")
    rr = row.get("reason", "unknown")
    if not crossing_wanted:
        nav = "fail" if row["state"] in ("abort", "missed_exit") else "not_applicable"
    else:
        nav = state(row["state"] in ("prepare_exit", "exit_selected"))
    check("navigation_admission", nav, "navigation_policy", rr)
    geometry = {
        "waiting_for_permitted_boundary_crossing": "fail",
        "outside_derived_preparation_distance": "pass",
        "within_derived_preparation_distance": "pass",
    }.get(rr, "not_evaluated")
    check("mapped_crossing", geometry, "road", rr)
    road_budget = {
        "outside_derived_preparation_distance": "pass",
        "within_derived_preparation_distance": "pass",
        "lane_sequence_cannot_finish_before_deadline": "fail",
        "past_lane_change_deadline": "fail",
    }.get(rr, "not_evaluated")
    check("remaining_road", road_budget, "physical_feasibility", rr)
    # Status reflects the actual lane-change owner's evaluation order.
    initial_reasons = {"disabled", "not_permitted", "below_min_speed"}
    gap = (
        "fail"
        if reason in ("unsafe_follower", "unsafe_leader", "committed_past_abort_point")
        or reason.startswith("aborted_")
        else "pass"
        if reason in AFTER_GAP or reason == "changing"
        else "not_evaluated"
    )
    check("lane_change_current_gap", gap, "traffic", reason)
    speed_gate = (
        "fail"
        if reason == "below_min_speed"
        else (
            "pass"
            if reason not in initial_reasons
            and decision.state in ("keep", "prepare", "changing")
            and reason in AFTER_GAP | {"unsafe_follower", "unsafe_leader", "no_candidate_lane"}
            else "not_evaluated"
        )
    )
    check("minimum_speed", speed_gate, "model_capability", reason)
    check(
        "maneuver_time",
        ("fail" if reason == "infeasible_budget" else "pass")
        if reason in TIME_EVALUATED
        else "not_evaluated",
        "physical_feasibility",
        reason,
    )
    check(
        "control_regime",
        ("fail" if reason == "regime_not_lmpc" else "pass")
        if reason in {"regime_not_lmpc", "confirming", "committed"}
        else "not_evaluated",
        "control_capability",
        reason,
    )
    check(
        "confirmation",
        "fail"
        if reason == "confirming"
        else ("pass" if reason == "committed" else "not_evaluated"),
        "stability",
        reason,
    )
    check(
        "post_change_dwell",
        "fail" if reason == "cooldown" and crossing_wanted else "not_applicable",
        "stability",
        reason,
    )
    for key in (
        "minimum_speed",
        "lane_change_current_gap",
        "maneuver_time",
        "control_regime",
        "confirmation",
        "post_change_dwell",
    ):
        if not crossing_wanted and decision.state not in ("changing", "abort"):
            checks[key]["status"] = "not_applicable"

    if not crossing_wanted:
        for key in (
            "mapped_lane_permission",
            "traffic_coverage",
            "mapped_crossing",
            "remaining_road",
        ):
            checks[key]["status"] = "not_applicable"

    proposal_gap = "not_evaluated"
    if (
        number(y.get("time_s")) is not None
        and abs(y["time_s"] - now) <= 1e-6
        and type(y.get("target_gap_currently_safe")) is bool
    ):
        proposal_gap = state(y["target_gap_currently_safe"])
    prep = row.get("preparation") or {}
    start = number(prepare_since)
    until = number(cooldown_until)
    v0 = number(observation.free_flow_speed_mps)
    owner = speed_context.get("final_longitudinal_owner_code", "unavailable")
    binding_route_speed = owner == "exit_yield"
    if not requested:
        outcome = "no_requested_maneuver"
    elif row["state"] == "exit_following":
        outcome = "following_requested_exit"
    elif decision.state == "abort":
        outcome = "aborting"
    elif row["state"] == "missed_exit":
        outcome = "missed_exit"
    elif row["state"] == "abort":
        outcome = "abort_latched"
    elif reason == "committed":
        outcome = "committed"
    elif decision.state == "changing":
        outcome = "changing"
    elif not crossing_wanted:
        outcome = "already_in_requested_lane"
    else:
        outcome = decision.state
    return dict(
        schema_version=SCHEMA,
        command_authority=False,
        read_only=True,
        whole_maneuver_feasibility="not_evaluated",
        time_s=now,
        outcome=outcome,
        reason=reason,
        actual_state=decision.state,
        checks=checks,
        blockers=[k for k, v in checks.items() if v["status"] == "fail"],
        not_evaluated=[k for k, v in checks.items() if v["status"] == "not_evaluated"],
        requested_goal_lane=goal_lane,
        physical_lane=observation.physical_lane,
        actual_lane_request=observation.mandatory_target_lane,
        actual_candidate_lane=getattr(decision, "candidate_lane", None),
        actual_permission=bool(observation.permitted),
        proposal_current_gap=dict(
            status=proposal_gap, source="existing_yield_proposal", is_full_maneuver_check=False
        ),
        optional_speed_proposal=dict(
            state=y.get("state", "unavailable"),
            reason=y.get("reason"),
            selected_pair=y.get("pair"),
            cap_mps=number(y.get("cap_mps")),
            desired_cap_mps=number(y.get("desired_cap_mps")),
            unavailable_is_lane_change_veto=False,
        ),
        speed_plan=dict(
            current_mps=number(observation.speed_mps),
            design_free_flow_mps=number(observation.free_flow_speed_mps),
            final_target_mps=number(speed_context.get("final_longitudinal_target_mps")),
            final_owner=owner,
            minimum_commit_mps=None
            if v0 is None
            else cfg.min_speed_ratio * max(v0, SPEED_FLOOR_MPS),
        ),
        timing=dict(
            confirmation_required_s=cfg.confirm_s,
            confirmation_elapsed_s=max(0.0, now - start) if start is not None else None,
            cooldown_remaining_s=max(0.0, until - now) if until is not None else None,
            predicted_in_lane_s=number(getattr(decision, "in_lane_predicted_s", None))
            if reason in TIME_EVALUATED
            else None,
            time_model=cfg.in_time_prediction,
            dwell_per_change_s=cfg.min_dwell_s,
            lane_sequence_distance_m=number(prep.get("lane_sequence_distance_m")),
            preparation_distance_m=number(prep.get("preparation_distance_m")),
            distance_to_decision_m=number(row.get("distance_to_decision_m")),
        ),
        future_profile_alignment=dict(
            status="not_evaluated",
            route_speed_constraint_active=binding_route_speed,
            route_speed_constraint_in_time_prediction=False if binding_route_speed else None,
            reason="route_speed_profile_not_an_input_to_time_predictor"
            if binding_route_speed
            else "joint_speed_path_profile_not_assessed",
        ),
    )
