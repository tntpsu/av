"""Source-bound withdrawal in the independently monitored development scene.

This requests the existing planner's recovery decision. The response forecast
and its unqualified future lateral support provide no permission vote.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

from av_stack.departure_experiment import digest, unique_object
from av_stack.lane_change_reference import LaneChangePath
from av_stack.lane_model import lane_center_offset
from av_stack.signal_experiment import base_identity
from behavior.lane_change import LaneChangeCancellation
from behavior.return_support import assess_source, capture_source


SCHEMA = 'response_return_experiment_v1'
SCOPE = 'monitored_development_purpose_withdrawal_no_model_authority'
CONDITIONS = ('resolved_reachable', 'resolved_unreachable', 'disabled')
KEYS = frozenset(('schema', 'partition', 'scope', 'case_id',
    'departure_manifest_sha256', 'track_sha256', 'surface_sha256',
    'domain_sha256', 'model_config_sha256', 'model_sources_sha256',
    'native_tree', 'request_condition'))


@dataclass
class ReturnExperiment:
    value: dict
    sha256: str
    issued: bool = False
    request_id: str = ''
    last: dict = None

    def admission(self, runtime, owner, observation, raw, road_permitted):
        """Bind one current purpose withdrawal; never force a path or a phase."""
        o = replace(observation, cancellation=None)
        parent = runtime.departure_experiment
        self.last = dict(schema='return_experiment_decision_v1', time_s=o.t,
            case_id=self.value['case_id'], manifest_sha256=self.sha256,
            departure_manifest_sha256=parent.sha256, request_id=self.request_id,
            result='waiting', reason='no_current_supported_departure',
            experiment_intent=False, model_qualification=False,
            future_lateral_dynamics_qualified=False)
        state = getattr(getattr(owner, '_lane_change_decision', None), 'state', '')
        if self.issued:
            self.last.update(result='already_issued', reason='one_shot_purpose_withdrawal')
            return o
        if self.value['request_condition'] == 'disabled' or state != 'changing':
            return o
        try:
            r = runtime.route
            planner = owner._lane_change_planner
            path = planner.path
            if (road_permitted is not True or owner._lane_model.lane_change_permitted is not True
                    or o.regime_is_lmpc is not True or planner.state != 'changing'
                    or type(path) is not LaneChangePath
                    or parent.committed is not True or parent.completed is not False
                    or any((r.committed, r.missed, r.aborted))
                    or planner.origin_lane != parent.value['origin_lane']
                    or planner.target != parent.value['target_lane']
                    or o.current_target != planner.target
                    or o.lane_count != parent.value['lane_count']
                    or o.physical_lane != owner._lane_model.physical_lane_index
                    or o.physical_lane != owner._camera_lane_snapshot.get('physical_lane_index')):
                raise ValueError('Current independently admitted departure owner required')
            path_sha = LaneChangeCancellation.path_digest(path)
            if (path_sha != LaneChangeCancellation.path_digest(owner._lane_change_path)
                    or path_sha != LaneChangeCancellation.path_digest(owner._lane_change_decision.path)):
                raise ValueError('All current executed path owners must agree')
            packet = parent.packet(runtime, owner, raw)
            if packet['committed'] is not True:
                raise ValueError('Actual native departure commitment required')
            current, separation = parent.current_separation(runtime, owner, raw)
            if ((current.time_s, current.own_station_m, current.own_speed_mps, current.physical_lane)
                    != (o.t, o.station_m, o.speed_mps, o.physical_lane)
                    or current.indication.origin != 'accepted_command'
                    or current.indication.target_lane != planner.target
                    or current.indication.side != (1 if planner.target > planner.origin_lane else -1)):
                raise ValueError('Current body/camera/actual indication identity differs')
            v = parent.value
            if (not v['start_time_s'] <= o.t or o.t+v['horizon_s'] > v['signal_end_time_s']
                    or o.speed_mps > v['maximum_own_speed_mps']
                    or any(a.speed_mps > cap for a, cap in zip(current.actors, v['actor_speed_upper_mps']))
                    or separation['state'] != 'kinematically_separated'):
                raise ValueError('Independent full-horizon native/body clearance required')
            curve = r.network.curves[r.topology.root_road_id]
            layout = list(curve.road.section(o.station_m).layout(o.station_m).values())
            if (owner._camera_lane_snapshot.get('road_id') != r.topology.root_road_id
                    or len(layout) != o.lane_count
                    or any(width != o.lane_width_m or not math.isclose(center,lane_center_offset(i,o.lane_count,o.lane_width_m),rel_tol=0,abs_tol=1e-12)
                           for i,(center,width) in enumerate(layout))):
                raise ValueError('Current mapped root/lane geometry differs')
            if (o.station_m-v['own_station_error_m'] < 0
                    or o.station_m+v['own_station_error_m']+v['maximum_own_speed_mps']*v['horizon_s'] > curve.road.length_m):
                raise ValueError('Full horizon must remain on the registered root road')
            source = capture_source(owner._camera_lane_snapshot, raw,
                feedback_source=getattr(owner, '_lane_reference_source_used', None))
            support = assess_source(source, SimpleNamespace(time_s=o.t, station_m=o.station_m,
                speed_mps=o.speed_mps, lane_count=o.lane_count, lane_width_m=o.lane_width_m,
                origin_lane=planner.origin_lane, target_lane=planner.target, path=path), r.lane_cfg)
            if support['state'] != 'current_source_observed':
                raise ValueError('Measured current return source unavailable: '+support.get('reason', 'unknown'))
            direction = 1 if planner.target > planner.origin_lane else -1
            origin = lane_center_offset(planner.origin_lane, o.lane_count, o.lane_width_m)
            measured = source['camera']
            sigma = max(math.sqrt(measured['covariance'][1][1]), measured['state']['position_sigma_m'])
            displacement = direction*(measured['mean'][1]-origin)-3*sigma
            speeds = support['current_lateral_speed_interval_3sigma_mps']
            outward_speed = speeds[0] if direction > 0 else -speeds[1]
            self.last.update(resolved_outward_displacement_m=displacement,
                resolved_outward_speed_mps=outward_speed,
                planner_reference_reachable=support['planner_reference_reachable'])
            if displacement <= 0 or outward_speed <= 0:
                self.last['reason'] = 'outward_motion_not_distinguishable_from_current_uncertainty'
                return o
            reachable = support['planner_reference_reachable'] is True
            if self.value['request_condition'] == 'resolved_reachable':
                if (not reachable or support['current_origin_body_clearance_3sigma_m'] < 0
                        or support['nominal_return_origin_clearance_m'] < 0
                        or abs(support['measured_reference_offset_error_m'])+3*sigma > r.lane_cfg.abort_tracking_margin_m):
                    self.last['reason'] = 'current_and_existing_reference_return_support_not_available'
                    return o
            elif reachable:
                self.last['reason'] = 'late_control_waiting_for_existing_unreachable_set'
                return o
            identity = dict(manifest_sha256=self.sha256, departure_manifest_sha256=parent.sha256,
                current_observation=asdict(current), native_permission=packet,
                source_input=source, measured_support=support, separation=separation,
                executed_path_sha256=path_sha, request_condition=self.value['request_condition'],
                assistance=['ideal simulator GNSS scalar map station', 'simulated own sensors',
                            'complete simulator GT traffic registry; no real rear/side sensor qualification'])
            # The public record must have identical shapes before/after JSON
            # storage (dataclass tuples become arrays). No numbers are rounded.
            identity = json.loads(json.dumps(identity, allow_nan=False))
            source_sha = digest(identity)
            request_id = self.value['case_id']+':'+str(current.unity_frame)
            request = LaneChangeCancellation(request_id, source_sha, path_sha, o.t, o.station_m,
                o.speed_mps, support['feedback_deadline_physics_s'], planner.origin_lane, planner.target,
                o.physical_lane, o.lane_count, o.lane_width_m)
            if not request.matches(o, path, planner.origin_lane):
                raise ValueError('Current request does not match the actual planner input')
            self.issued = True
            self.request_id = request_id
            self.last.update(result='issued', reason='independent_current_purpose_withdrawal',
                experiment_intent=True, request_id=request_id, request=asdict(request),
                source_sha256=source_sha, source=identity)
            return replace(o, cancellation=request)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
            self.last.update(result='unavailable', reason=str(error))
            return o

    def note(self, observation, decision):
        """Record the actual planner result; this never modifies a decision."""
        if self.last is None or self.last['time_s'] != observation.t or self.last['result'] != 'issued':
            return
        request = observation.cancellation
        accepted = (decision.state == 'abort' and decision.reason == 'cancelled_by_request'
            and decision.cancellation_request_id == request.request_id)
        self.last['planner_result'] = dict(accepted=accepted, state=decision.state,
            reason=decision.reason, target_lane=decision.target_lane,
            cancellation_request_id=decision.cancellation_request_id,
            path=asdict(decision.path) if decision.path is not None else None)


def load_experiment(route, settings, parent):
    if 'return_experiment_path' not in settings:
        return None
    if parent is None or settings['mode'] != 'shadow':
        raise ValueError('Return experiment requires its independent shadow departure parent')
    raw = Path(settings['return_experiment_path']).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != settings['return_experiment_sha256']:
        raise ValueError('Return experiment changed')
    v = json.loads(raw, object_pairs_hook=unique_object)
    if (type(v) is not dict or set(v) != KEYS or v['schema'] != SCHEMA
            or v['partition'] != 'development' or v['scope'] != SCOPE
            or type(v['case_id']) is not str or not 0 < len(v['case_id']) <= 64
            or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-' for c in v['case_id'])
            or v['request_condition'] not in CONDITIONS):
        raise ValueError('Explicit bounded development return manifest required')
    base = base_identity(route.config)
    if (v['departure_manifest_sha256'] != parent.sha256
            or v['native_tree'] != parent.value['native_tree']
            or v['track_sha256'] != route.track_sha256
            or v['surface_sha256'] != route.cfg['surface_sha256']
            or v['domain_sha256'] != settings['domain_sha256']
            or v['model_config_sha256'] != base['config_sha256']
            or v['model_sources_sha256'] != digest(base['source_sha256'])):
        raise ValueError('Return parent/source/model/world identity differs')
    return ReturnExperiment(deepcopy(v), sha)
