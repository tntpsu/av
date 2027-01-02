"""Source-bound model error qualification; no observation can qualify itself.

The frozen policy is registered before native holdout acquisition. This reader
accepts only a complete independent holdout receipt for the current executable
and model configuration. Current source/geometry/traffic checks remain runtime
requirements, and driving release is separate from model qualification.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from behavior.coordinated_assessment import ErrorEnvelope
from behavior.actor_motion_kernel import IDENTITY as ACTOR_BACKEND_IDENTITY
from behavior.coordinated_prediction import NATIVE_RADAR_MAX_RANGE_M


C23_MODEL_SOURCES = (
    "behavior/coordinated_prediction.py",
    "behavior/exit_yield.py",
    "behavior/lane_change.py",
    "control/longitudinal_plant.py",
    "control/acc_controller.py",
    "control/pid_controller.py",
    "control/radar_sensor.py",
    "control/speed_governor.py",
    "trajectory/velocity_profiler.py",
    "trajectory/speed_planner.py",
    "trajectory/utils.py",
    "control/curve_capability.py",
    "av_stack/lane_change_reference.py",
    "av_stack/lane_model.py",
    "av_stack/orchestrator.py",
    "av_stack/exit_coordination.py",
    "av_stack/exit_yield.py",
    "unity/AVSimulation/Assets/Scripts/AVBridge.cs",
    "unity/AVSimulation/Assets/Scripts/CarController.cs",
    "unity/AVSimulation/Assets/Scripts/LaneTrafficTable.cs",
)


MODEL_SOURCES = C23_MODEL_SOURCES + (
    "perception/junction_state.py",
    "perception/junction_estimator.py",
    "behavior/coordination_evidence.py",
    "control_trace.py",
    "physics_clock_contract.py",
    "driver_response_contract.py",
    "behavior/route_intent.py",
    "behavior/preparation_window.py",
    "av_stack/preparation_experiment.py",
    "av_stack/departure_experiment.py",
    "av_stack/return_experiment.py",
    "av_stack/activation_experiment.py",
    "behavior/characterization_clearance.py",
    "behavior/signal_program.py",
    "av_stack/signal_experiment.py",
    "behavior/response_policy.py",
    "behavior/coordinated_assessment.py",
    "behavior/return_support.py",
    "av_stack/prediction_worker.py",
    "behavior/response_braking.py",
    "behavior/coordinated_options.py",
    "behavior/response_options.py",
    "av_stack/coordination_recovery_worker.py",
    "av_stack/exit_route.py",
    "route_execution_contract.py",
    "av_stack/response_prediction.py",
    "av_stack/response_capture.py",
    "behavior/response_evidence.py",
    "behavior/response_native_qualification.py",
    "behavior/response_operating_profile.py",
    "unity/AVSimulation/Assets/Scripts/ResponseDisplaySupport.cs",
    "unity/AVSimulation/Assets/Scripts/ResponseQualification.cs",
    "response_prediction_contract.py",
    "indication_contract.py",
    "bridge/client.py",
    "bridge/server.py",
    "bridge/request_logging.py",
    "unity/AVSimulation/Assets/Scripts/AppliedLaneIndication.cs",
    "unity/AVSimulation/Assets/Scripts/ResponseDepartureExperiment.cs",
    "unity/AVSimulation/Assets/Scripts/ControlCommandTrace.cs",
    "behavior/driver_response_model.py",
    "behavior/response_observation.py",
    "behavior/response_hypotheses.py",
    "unity/AVSimulation/Assets/Scripts/DriverGapResponse.cs",
    "unity/AVSimulation/Assets/Scripts/EgoLaneSignal.cs",
    "unity/AVSimulation/Assets/Scripts/TrackWaypointFollower.cs",
    "unity/AVSimulation/Assets/Scripts/LeadVehicle.cs",
    "unity/AVSimulation/Assets/Scripts/TrackConfig.cs",
    "unity/AVSimulation/Assets/Scripts/TrackLoader.cs",
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def model_config(config):
    if "lane_change" in config and "behavior" not in config:
        result={key:config[key] for key in ("control","acc","trajectory","safety","lane_change")}
        if "development_slowing" in config:result["development_slowing"]=config["development_slowing"]
        if "response_domain_sha256" in config:result["response_domain_sha256"]=config["response_domain_sha256"]
        if "response_signal_experiment_sha256" in config:result["response_signal_experiment_sha256"]=config["response_signal_experiment_sha256"]
        if "response_preparation_experiment_sha256" in config:result["response_preparation_experiment_sha256"]=config["response_preparation_experiment_sha256"]
        if "response_departure_experiment_sha256" in config:result["response_departure_experiment_sha256"]=config["response_departure_experiment_sha256"]
        if "response_return_experiment_sha256" in config:result["response_return_experiment_sha256"]=config["response_return_experiment_sha256"]
        if "response_activation_experiment_sha256" in config:result["response_activation_experiment_sha256"]=config["response_activation_experiment_sha256"]
        return result
    result={**{key:config[key] for key in ("control","acc","trajectory","safety")},
            "lane_change":config["behavior"]["lane_change"]}
    if "development_slowing" in config["behavior"]:result["development_slowing"]=config["behavior"]["development_slowing"]
    response=config.get("behavior",{}).get("route_intent",{}).get("response_prediction") or {}
    if response.get("mode","off")!="off":result["response_domain_sha256"]=response["domain_sha256"]
    if response.get("signal_experiment_sha256") is not None:result["response_signal_experiment_sha256"]=response["signal_experiment_sha256"]
    if response.get("preparation_experiment_sha256") is not None:result["response_preparation_experiment_sha256"]=response["preparation_experiment_sha256"]
    if response.get("departure_experiment_sha256") is not None:result["response_departure_experiment_sha256"]=response["departure_experiment_sha256"]
    if response.get("return_experiment_sha256") is not None:result["response_return_experiment_sha256"]=response["return_experiment_sha256"]
    if response.get("activation_experiment_sha256") is not None:result["response_activation_experiment_sha256"]=response["activation_experiment_sha256"]
    return result


def production_model_config(config):
    """Separate case permission provenance from the numerical production model.

    Only the five explicit experiment hashes are removed. Physical/domain,
    controller, constructor and source identities keep their original owners.
    """
    from copy import deepcopy
    result = deepcopy(model_config(config))
    for kind in ('signal', 'preparation', 'departure', 'return', 'activation'):
        result.pop('response_' + kind + '_experiment_sha256', None)
    return result


def production_model_identity(config, root=None):
    return model_identity(production_model_config(config), root)


def model_identity(config, root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    return dict(
        source_sha256={name: file_sha(root / name) for name in MODEL_SOURCES},
        config_sha256=digest(model_config(config)),
        python_version=sys.version,
        numpy_version=np.__version__,
        native_radar_max_range_m=NATIVE_RADAR_MAX_RANGE_M,
        actor_prediction_backend=dict(ACTOR_BACKEND_IDENTITY),
    )


@dataclass(frozen=True)
class QualifiedEnvelope:
    policy: ErrorEnvelope
    receipt_sha256: str
    identity: dict
    minimum_speed_mps: float
    maximum_speed_mps: float
    maximum_actor_desired_mps: float

    def envelope(self, current_station_bound_m):
        if type(current_station_bound_m) not in (int, float) or not (
            0 <= current_station_bound_m <= self.policy.own_station_m
        ):
            raise ValueError("Current station uncertainty outside qualified domain")
        # The native error policy already bounds the initial estimate. Retain
        # it rather than counting that same current error twice.
        return self.policy

    def supports(self, observation):
        return (
            self.minimum_speed_mps <= observation.speed_mps <= self.maximum_speed_mps
            and observation.free_flow_mps <= self.maximum_speed_mps
            and all(
                a.desired_speed_mps <= self.maximum_actor_desired_mps for a in observation.actors
            )
        )


def load_qualification(path, config, *, root=None):
    return verify_qualification(Path(path).read_bytes(), config, root=root)


def verify_qualification(raw, config, *, root=None, require_current_sources=True):
    """Also supports the original receipt bytes embedded in a recording artifact."""
    receipt = json.loads(raw)
    if (
        receipt.get("schema_version") != "exit_motion_holdout_qualification_v1"
        or receipt.get("status") != "PASS"
        or receipt.get("partition") != "independent_holdout"
        or receipt.get("driving_release_complete") is not False
    ):
        raise ValueError("Independent model holdout qualification required")
    identity = model_identity(config, root)
    recorded_identity = receipt.get("model_identity", {})
    if (
        recorded_identity.get("config_sha256") != identity["config_sha256"]
        or require_current_sources
        and recorded_identity != identity
        or set(recorded_identity.get("source_sha256", {})) not in (
            [set(MODEL_SOURCES)] if require_current_sources else
            [set(MODEL_SOURCES), set(C23_MODEL_SOURCES), set(C23_MODEL_SOURCES) - {
                "av_stack/exit_yield.py",
                "unity/AVSimulation/Assets/Scripts/CarController.cs",
                "unity/AVSimulation/Assets/Scripts/LaneTrafficTable.cs",
            }]
        )
        or any(
            not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v)
            for v in recorded_identity.get("source_sha256", {}).values()
        )
    ):
        raise ValueError("Model/configuration changed since holdout qualification")
    policy = ErrorEnvelope(**receipt["policy"])
    if digest(receipt["policy"]) != receipt.get("prospective_policy_sha256"):
        raise ValueError("Qualified policy differs from prospective policy")
    cells = receipt.get("cells", [])
    if (
        not cells
        or len({c["id"] for c in cells}) != len(cells)
        or {c["regime"] for c in cells} != {"awake", "asleep"}
        or any(
            c.get("status") != "PASS"
            or c.get("envelope_violations") != 0
            or c.get("physical_source_pass") is not True
            or c.get("scored_future_points", 0) <= 0
            for c in cells
        )
    ):
        raise ValueError("Complete physical/source/error holdout coverage required")
    sources = {c["recording_sha256"] for c in cells}
    if len(sources) != len(cells) or sources.intersection(
        receipt.get("development_recording_sha256", [])
    ):
        raise ValueError("Holdout must be disjoint from development recordings")
    required = set(receipt["prospective_cell_ids"])
    if required != {c["id"] for c in cells}:
        raise ValueError("Holdout cell coverage differs from prospective contract")
    roles = set().union(*(set(c["scored_roles"]) for c in cells))
    if not {"executed_keep", "executed_commit", "executed_continuation"} <= roles:
        raise ValueError("Executed motion phases not covered by holdout")
    domain = receipt["domain"]
    if (
        domain.get("road") != "straight_root"
        or domain.get("traffic") != "source_bound_fixed_lane_current_desired_idm"
        or domain.get("startup") != "standing_camera_priming"
        or not 0 < domain["minimum_speed_mps"] < domain["maximum_speed_mps"]
        or not domain["maximum_actor_desired_mps"] > 0
    ):
        raise ValueError("Explicit bounded model domain required")
    return QualifiedEnvelope(
        policy,
        hashlib.sha256(raw).hexdigest(),
        recorded_identity,
        domain["minimum_speed_mps"],
        domain["maximum_speed_mps"],
        domain["maximum_actor_desired_mps"],
    )
