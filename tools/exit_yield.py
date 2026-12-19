"""Independent recorded causality checks for the registered yield-behind demo."""
from pathlib import Path
import json

import h5py
import numpy as np

from behavior.lane_change import LaneChangeConfig, LaneTraffic, mobil_terms
from tools.exit_execution import runtime_config, recorded_network
from tools.exit_traffic import analyze as traffic_analysis, clean

REGISTRY = Path(__file__).resolve().parents[1] / "tracks/exits/yield_cases.json"


def analyze(recording, *, case_id, surface_path, regime, output):
    report = traffic_analysis(
        recording,
        case_id=case_id,
        surface_path=surface_path,
        regime=regime,
        output=output,
        registry_path=REGISTRY,
    )
    failures = list(report["failures"])
    causal = {}
    with h5py.File(recording, "r") as f:
        cfg = runtime_config(f)
        intent = [json.loads(v) for v in f["control/route_intent_json"][:]]
        plans = [r.get("yield_plan", {}) for r in intent]
        owners = [
            v.decode() if isinstance(v, bytes) else str(v)
            for v in f["control/final_longitudinal_owner_code"][:]
        ]
        routed = [i for i, v in enumerate(owners) if v == "exit_yield"]
        if (
            cfg["behavior"]["route_intent"].get("yield_behind", False)
            != report["case"]["yield_behind"]
        ):
            failures.append("yield_flag_differs_from_registered_case")
        if case_id in ("yield_disabled", "no_request") and routed:
            failures.append("unsolicited_yield_speed_owner")
        if case_id == "yield_behind":
            selected = [i for i, p in enumerate(plans) if p.get("initial_blockage")]
            reasons = [
                v.decode() if isinstance(v, bytes) else str(v)
                for v in f["control/lane_change_reason"][:]
            ]
            commits = [i for i, v in enumerate(reasons) if v == "committed"]
            if not selected or not commits or not routed:
                failures.append("missing_blockage_yield_or_commit")
            else:
                first, commit = selected[0], commits[0]
                pair = plans[first]["pair"]
                actor = int(pair[0].split("/")[-1])
                root = recorded_network(f).curves["main"]
                frame = root.frame(0)
                own = (f["vehicle/position"][:] - frame.point) @ frame.tangent
                actor_s = f["vehicle/traffic_actor_station_m"][:]
                actor_v = f["vehicle/traffic_actor_speed_mps"][:]
                speeds = f["vehicle/speed"][:]
                track = json.loads(f["meta/runtime_config_json"][0])["track"][
                    "connected_source_yaml"
                ]
                import yaml

                actors = yaml.safe_load(track)["traffic_actors"]
                from tools.lane_traffic_source import native_lane_traffic
                schema_path = "vehicle/lane_traffic_desired_speed_schema"
                schema = f[schema_path][first] if schema_path in f else 0
                if not np.isfinite(schema) or schema not in (0, 1):
                    raise ValueError("Unsupported recorded driver preference source")
                observed_desired = schema == 1
                if observed_desired:
                    native_lane_traffic(f, first, int(f["ground_truth/lane_count"][first]))
                actor_desired = f["vehicle/traffic_actor_desired_speed_mps"] if observed_desired else None
                tr = LaneTraffic()
                for j, a in enumerate(actors):
                    delta = actor_s[first, j] - own[first]
                    tr.add(
                        a["lane"],
                        np.copysign(max(0.0, abs(delta) - 5.465), delta),
                        float(actor_v[first, j]),
                        ahead=delta >= 0,
                        desired_speed_mps=float(actor_desired[first, j]) if observed_desired else None,
                    )
                blocked = not mobil_terms(
                    LaneChangeConfig.from_config(cfg),
                    float(speeds[first]),
                    float(cfg["trajectory"]["target_speed"]),
                    1,
                    2,
                    tr,
                ).safe
                causal = dict(
                    initial_frame=first,
                    commit_frame=commit,
                    selected_actor=actor,
                    initial_actor_delta_m=float(actor_s[first, actor] - own[first]),
                    initial_gap_independently_unsafe=blocked,
                    initial_speed_mps=float(speeds[first]),
                    minimum_precommit_speed_mps=float(np.min(speeds[first : commit + 1])),
                    selected_actor_ahead_at_commit_m=float(actor_s[commit, actor] - own[commit]),
                    route_owner_frames=len(routed),
                    first_route_owner_frame=routed[0],
                    same_selected_pair_through_commit=plans[commit].get("pair") == pair,
                    actor_registry_continuity="complete_arrays_v2 whole-root density check",
                )
                if not blocked:
                    failures.append("initial_target_gap_not_blocked")
                if not first <= routed[0] < commit:
                    failures.append("route_slowdown_did_not_precede_commit")
                if causal["minimum_precommit_speed_mps"] > causal["initial_speed_mps"] - 0.5:
                    failures.append("deliberate_slowdown_not_exercised")
                if causal["selected_actor_ahead_at_commit_m"] <= 5.465:
                    failures.append("selected_blocker_not_safely_ahead_at_commit")
                if not causal["same_selected_pair_through_commit"]:
                    failures.append("selected_actor_pair_changed_before_commit")
    report.update(
        status="PASS" if not failures else "NOT_MET",
        failures=sorted(set(failures)),
        yield_causality=causal,
        schema_version="exit_yield_development_v1",
    )
    (Path(output) / "report.json").write_text(
        json.dumps(clean(report), indent=2, allow_nan=False) + "\n"
    )
    return report
