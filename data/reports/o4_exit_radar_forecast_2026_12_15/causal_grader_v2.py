"""Additional causal evidence, never a substitute for the original whole-drive gates.

This package lives outside the frozen checkout. All production math is imported
read-only. Historical replays remain diagnostic, including when causality passes.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import importlib.machinery
import importlib.util

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
REPO = Path(__file__).resolve().parent / 'repo'
EVALUATION_PLAN = Path(__file__).resolve().parent / 'evaluation-sources.json'
EVALUATION_PLAN_SHA256 = 'd00a9dbd602c232badcd51963dd354e3c71e3de85a930825fa141ab3e502eee6'
HELPER_PATH = Path(__file__).resolve()
HELPER_SHA256 = hashlib.sha256(HELPER_PATH.read_bytes()).hexdigest()
sys.path.insert(0, str(REPO))
# Load the unchanged submodule files without the application's package entry
# point. av_stack.__init__ imports the full orchestrator and opens its log in
# the frozen checkout. This offline process needs neither startup side effect.
if 'av_stack' not in sys.modules:
    spec = importlib.machinery.ModuleSpec('av_stack', loader=None, is_package=True)
    spec.submodule_search_locations = [str(REPO / 'av_stack')]
    sys.modules['av_stack'] = importlib.util.module_from_spec(spec)
import h5py
import numpy as np
import yaml
from av_stack.lane_change_reference import LaneChangePath
from av_stack.lane_model import lane_center_offset
from av_stack.exit_coordination import ExitCoordinationRuntime
from behavior.coordinated_assessment import assess
from behavior.coordination_evidence import verify_qualification
from behavior.exit_yield import ExitYieldPlanner, YieldActor, YieldObservation
from behavior.lane_change import LaneChangeConfig, LaneTraffic, mobil_terms, change_duration_s
from physics_clock_contract import parse_physics_clock
from tools.coordinated_prediction_validation import completed_artifact, modeled_actor_row
from tools.exit_execution import recorded_network
from tools.exit_traffic import analyze as whole_drive
from tools.lane_change_analysis import decision_events
from scipy.spatial.transform import Rotation


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump_new(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def verify_evaluation_sources(plan_path=EVALUATION_PLAN, expected_plan_sha256=EVALUATION_PLAN_SHA256,
                              repo=REPO, helper_path=HELPER_PATH, helper_sha256=HELPER_SHA256):
    """Bind the offline evaluator separately from a historical recording producer."""
    if sha(plan_path) != expected_plan_sha256 or sha(helper_path) != helper_sha256:
        raise ValueError('Evaluation plan or running helper changed')
    plan = load(plan_path)
    head = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    if head != plan['baseline_head']:
        raise ValueError('Frozen evaluation runtime HEAD changed')
    pins = {p: value for p, value in plan['source_sha256'].items()
            if p.endswith(('.py', '.so', '.c')) or Path(p).name == 'actor_motion_build.json'}
    if not pins:
        raise ValueError('Complete frozen Python evaluation sources required')
    for path, expected in pins.items():
        if sha(path) != expected:
            raise ValueError('Frozen evaluation Python source changed: ' + path)
    # Every imported application module must belong to the source freeze.
    resolved = {str(Path(p).resolve()) for p in pins}
    repo = Path(repo).resolve()
    for module in list(sys.modules.values()):
        path = getattr(module, '__file__', None)
        if path and Path(path).resolve().is_relative_to(repo) and str(Path(path).resolve()) not in resolved:
            raise ValueError('Unpinned imported evaluation module: ' + str(path))
    return dict(runtime_head=head, plan_path=str(plan_path), plan_sha256=expected_plan_sha256,
                helper_path=str(helper_path), helper_sha256=helper_sha256,
                production_python_source_sha256={p: h for p, h in pins.items() if p.endswith('.py')},
                production_extension_source_sha256={p: h for p, h in pins.items() if p.endswith('.so')},
                native_build_input_sha256={p: h for p, h in pins.items() if p.endswith('.c') or Path(p).name == 'actor_motion_build.json'})


def measured_duration(times, mask, max_gap_s):
    """Count only measured, bounded intervals with two eligible endpoints."""
    t = np.asarray(times, float)
    mask = np.asarray(mask, bool)
    if t.ndim != 1 or len(t) < 2 or mask.shape != t.shape:
        raise ValueError('Aligned original clock and mask required')
    if not np.isfinite(t).all() or np.any(np.diff(t) < 0):
        raise ValueError('Finite monotonic clock required')
    if not math.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError('Original positive freshness bound required')
    total = longest = run = 0.0
    for i, dt in enumerate(np.diff(t)):
        if mask[i] and mask[i + 1] and dt <= max_gap_s + 1e-9:
            run += dt
            total += dt
            longest = max(longest, run)
        else:
            run = 0.0
    return dict(total_s=float(total), longest_s=float(longest))


@dataclass
class Facts:
    times: np.ndarray
    eligible: np.ndarray
    own_station: np.ndarray
    own_speed: np.ndarray
    actor_station: np.ndarray
    actor_speed: np.ndarray
    actor_accel: np.ndarray
    actor_leader_kind: np.ndarray
    actor_reaction: np.ndarray
    lanes: tuple
    rows: list
    events: list
    future_unsafe_frames: tuple = ()
    follower_constraint_frames: tuple = ()
    unsafe_target_frames: tuple = ()
    origin_body_returned: bool = False
    lane_count: int = 3

    def validate(self):
        n, count = len(self.times), len(self.lanes)
        measured_duration(self.times, self.eligible, .2)
        if len(self.rows) != n or not count:
            raise ValueError('Complete rows and declared actor identities required')
        if type(self.lane_count) is not int or self.lane_count < 2 or any(
                type(lane) is not int or not 0 <= lane < self.lane_count for lane in self.lanes):
            raise ValueError('Declared finite lane identity frame required')
        for a in (self.own_station, self.own_speed):
            if np.asarray(a).shape != (n,) or not np.isfinite(a).all():
                raise ValueError('Complete original own state required')
        for a in (self.actor_station, self.actor_speed, self.actor_accel,
                  self.actor_leader_kind, self.actor_reaction):
            if np.asarray(a).shape != (n, count) or not np.isfinite(a).all():
                raise ValueError('Complete finite actor identity arrays required')
        for a in (self.actor_station, self.actor_speed):
            if np.any(a < 0):
                raise ValueError('Missing actor cannot become an empty lane')
        if not np.isin(self.actor_reaction, [0, 1]).all() or not np.isin(self.actor_leader_kind, [0, 1, 2]).all():
            raise ValueError('Unknown actor reaction or leader identity')
        for indices in (self.future_unsafe_frames, self.follower_constraint_frames, self.unsafe_target_frames):
            if any(type(i) is not int or not 0 <= i < n or not self.eligible[i] for i in indices):
                raise ValueError('Causal witness lacks an eligible original frame')


def grade_facts(facts, family, roles, policy, base_status, *, diagnostic_only=False):
    facts.validate()
    f = facts
    required_s = policy['minimum_response_duration_s']
    gap = policy['max_epoch_gap_s']
    failures = []
    metrics = {}
    if any(type(roles[k]) is not int or not 0 <= roles[k] < f.lane_count for k in ('origin_lane', 'target_lane')) or abs(roles['origin_lane'] - roles['target_lane']) != 1:
        raise ValueError('Registered adjacent origin/target lanes required')
    if base_status != 'PASS':
        failures.append('original_whole_drive_gates_not_passed')
    def actor(role):
        index = roles[role]
        if type(index) is not int or not 0 <= index < len(f.lanes):
            raise ValueError('Actor role outside hashed source identity table')
        return index
    if family == 'fast_rear_future_unsafe':
        j = actor('target_rear_actor_index')
        if f.lanes[j] != roles['target_lane']:
            raise ValueError('Named target rear actor is in another lane')
        first_commit = min((e['frame'] for e in f.events if e['kind'] == 'commit'), default=len(f.times))
        rear = (f.actor_station[:, j] < f.own_station) & (f.actor_speed[:, j] - f.own_speed >= policy['fast_rear_closing_mps'])
        active = f.eligible & (f.own_speed > 2) & (np.arange(len(f.times)) < first_commit)
        stimulus = measured_duration(f.times, rear & active, gap)
        metrics['fast_rear_stimulus'] = stimulus
        metrics['same_source_current_safe_future_unsafe_frames'] = list(f.future_unsafe_frames)
        if stimulus['longest_s'] + 1e-9 < required_s:
            failures.append('fast_rear_stimulus_not_exercised')
        if not f.future_unsafe_frames:
            failures.append('current_safe_future_body_or_braking_failure_not_replayed')
        if any(e['kind'] == 'commit' and e['frame'] in f.future_unsafe_frames for e in f.events):
            failures.append('committed_under_future_unsafe_candidate')
    elif family == 'follower_limited_yield':
        j = actor('current_lane_follower_actor_index')
        if f.lanes[j] != roles['origin_lane']:
            raise ValueError('Named own-lane follower is in another lane')
        constrained = [i for i, r in enumerate(f.rows) if f.eligible[i] and
                       (r.get('yield_plan') or {}).get('reason') == 'current_lane_follower_would_brake_hard']
        metrics['constraint_frames'] = constrained
        metrics['independently_replayed_constraint_frames'] = list(f.follower_constraint_frames)
        if not constrained or not set(constrained).intersection(f.follower_constraint_frames):
            failures.append('follower_limited_yield_not_reproduced')
        if any(f.rows[i].get('_owner') == 'exit_yield' for i in constrained):
            failures.append('route_lowering_owner_overrode_follower_constraint')
        response = f.eligible & (f.own_speed > 2) & (f.actor_leader_kind[:, j] == 2) & (f.actor_reaction[:, j] == 1)
        metrics['named_follower_response'] = measured_duration(f.times, response, gap)
        if metrics['named_follower_response']['total_s'] + 1e-9 < required_s:
            failures.append('named_follower_ego_response_not_exercised')
        minimum = float(f.actor_accel[response, j].min()) if response.any() else None
        metrics['minimum_ego_led_acceleration_mps2'] = minimum
        if minimum is not None and minimum < -policy['b_safe_mps2'] - policy['native_accel_roundoff_mps2']:
            failures.append('ego_forced_named_follower_hard_braking')
    elif family == 'post_commit_recovery':
        j = actor('target_rear_actor_index')
        if f.lanes[j] != roles['target_lane']:
            raise ValueError('Named recovery threat is in another lane')
        commits = [e for e in f.events if e['kind'] == 'commit']
        recovery = []
        if len(commits) == 1:
            c = commits[0]
            for e in f.events:
                i = e['frame']
                if e['kind'] != 'abort' or i <= c['frame'] or i not in f.unsafe_target_frames:
                    continue
                speed_gain = f.actor_speed[c['frame']:i + 1, j].max() - f.actor_speed[max(0, c['frame'] - 1), j]
                clearance, progress = e.get('abort_clearance_m'), e.get('progress')
                if (speed_gain > policy['recovery_speed_gain_mps'] and type(clearance) in (int, float)
                        and math.isfinite(clearance) and clearance >= 0 and type(progress) in (int, float)
                        and math.isfinite(progress) and 0 <= progress < policy['abort_progress_max']
                        and e.get('to') == c.get('from')):
                    recovery.append(i)
        metrics['post_commit_threat_abort_frames'] = recovery
        metrics['final_origin_body_contained'] = f.origin_body_returned
        if not recovery:
            failures.append('genuine_post_commit_recovery_not_exercised')
        if not f.origin_body_returned:
            failures.append('physical_origin_lane_return_not_completed')
    else:
        raise ValueError('Unknown registered causal family')
    causal = not any(s != 'original_whole_drive_gates_not_passed' for s in failures)
    return dict(schema_version='exit_coordination_causal_addendum_v1',
                status='NOT_MET' if failures else 'PASS', failures=failures, metrics=metrics,
                causal_stimulus_pass=causal, original_whole_drive_status=base_status,
                diagnostic_only=diagnostic_only, qualification_credit=False,
                new_motion_model_recovery_coverage=False if family == 'post_commit_recovery' else None,
                interpretation='Actual recovery and safe avoidance are different outcomes; this addendum cannot replace source/physical/scoring gates.')


def native_traffic(f, i, lane_count):
    keys = [('gtLaneLeaderGapM', 'lane_traffic_leader_gap_m'),
            ('gtLaneLeaderSpeedMps', 'lane_traffic_leader_speed_mps'),
            ('gtLaneFollowerGapM', 'lane_traffic_follower_gap_m'),
            ('gtLaneFollowerSpeedMps', 'lane_traffic_follower_speed_mps')]
    data = {}
    for key, field in keys:
        a = np.asarray(f['vehicle/' + field][i], float)
        if len(a) < lane_count or not np.isfinite(a).all() or np.any(a[:lane_count] < -1):
            raise ValueError('Incomplete original per-lane traffic source')
        data[key] = a[:lane_count].tolist()
    for side in ('Leader', 'Follower'):
        if any(g >= 0 and v < 0 for g, v in zip(data['gtLane' + side + 'GapM'], data['gtLane' + side + 'SpeedMps'])):
            raise ValueError('Present native vehicle has no measured speed')
    return data


def replay_future_witness(f, rows, feedback, reference, network, cfg, lanes, expected_qualification_sha=None, diagnostic_only=True):
    """Recompute the original full JSON assessment; never unpickle an input."""
    prediction = completed_artifact(reference, f.filename)
    frame = prediction['source_recording_frame']
    if type(frame) is not int or not 0 <= frame < len(rows) or reference['source_recording_frame'] != frame:
        raise ValueError('Forecast source recording frame mismatch')
    decision = rows[frame].get('coordination_decision') or {}
    state = feedback[frame].get('state')
    if not state or not prediction.get('trace'):
        raise ValueError('Forecast lacks its original source state')
    packet = prediction['model_qualification_packet'].encode()
    q = verify_qualification(packet, prediction['model_configuration'], require_current_sources=not diagnostic_only)
    if expected_qualification_sha is not None and q.receipt_sha256 != expected_qualification_sha:
        raise ValueError('Observation does not use the registered model receipt')
    if prediction['model_identity'] != q.identity or decision.get('model_qualification_sha256') != q.receipt_sha256:
        raise ValueError('Forecast, decision and qualified producer differ')
    first = prediction['trace'][0]
    if (prediction['source_time_s'] != state['time_s'] or decision.get('time_s') != state['time_s']
            or prediction['source_unity_frame_count'] != int(f['vehicle/unity_frame_count'][frame])
            or first['station_m'] != feedback[frame]['mean'][0]
            or np.float32(first['speed_mps']) != np.float32(f['vehicle/speed'][frame])):
        raise ValueError('Forecast source differs from the original native epoch')
    count = len(lanes)
    native = modeled_actor_row(f['vehicle/traffic_actor_station_m'][frame], f['vehicle/traffic_actor_speed_mps'][frame],
                               count, f['vehicle/traffic_actor_count'][frame])
    if len(first['actors']) != count:
        raise ValueError('Incomplete predicted actor identities')
    for j, actor in enumerate(first['actors']):
        if actor['id'] != 'traffic/' + str(j) or actor['lane'] != lanes[j]:
            raise ValueError('Forecast actor identity differs from hashed native order')
        for key, values in zip(('station_m', 'speed_mps'), native):
            if np.float32(actor[key]) != np.float32(values[j]):
                raise ValueError('Forecast actor state differs from native source')
        if np.float32(actor['desired_speed_mps']) != np.float32(f['vehicle/traffic_actor_desired_speed_mps'][frame, j]):
            raise ValueError('Forecast desired speed differs from current source')
    for key, actual in prediction['first_control'].items():
        expected = decision.get('first_control', {}).get(key)
        if type(actual) in (int, float):
            if type(expected) not in (int, float) or not math.isclose(actual, expected, abs_tol=1e-9, rel_tol=0):
                raise ValueError('Admission preview differs from executed control input')
        elif actual != expected:
            raise ValueError('Admission preview differs from executed control input')
    for key in ('throttle', 'brake'):
        if abs(first[key] - float(f['control/' + key][frame])) > 1e-6:
            raise ValueError('First command does not match original native source command')
    path = LaneChangePath(**prediction['path'])
    if prediction['path'] != decision.get('path') or path.u0 != first['station_m'] or path.slope0 or path.curv0:
        raise ValueError('Forecast is not the original from-rest candidate')
    connection = network.topology.connections[cfg['behavior']['route_intent']['connection_id']]
    layout = list(network.topology.roads[connection.from_road].section(path.u0).layout(path.u0).values())
    width = layout[path.from_lane][1]
    # Actor identity count and physical lane count are separate dimensions.
    count = len(layout)
    # The recorded HDF config can contain later map-derived mutations. Like
    # the original commit replay, reconstruct the qualified constructor config.
    model_cfg = dict(prediction['model_configuration'])
    model_cfg['behavior'] = dict(lane_change=model_cfg.pop('lane_change'))
    lc = LaneChangeConfig.from_config(model_cfg)
    duration, _ = change_duration_s(lc, width, max(first['speed_mps'], path.design_speed_mps, .5), None)
    native_width = np.float32(np.float32(count * width) / np.float32(count))
    if (int(f['ground_truth/lane_count'][frame]) != count
            or np.float32(f['ground_truth/lane_width_m'][frame]) != native_width
            or not math.isclose(path.length_m, duration * max(first['speed_mps'], path.design_speed_mps, .5), abs_tol=1e-5)
            or path.y0 != lane_center_offset(path.from_lane, count, width)
            or path.y1 != lane_center_offset(path.to_lane, count, width)):
        raise ValueError('Candidate geometry differs from original map and production sizing')
    if any(s.curvature_right_per_m != 0 for s in network.curves[connection.from_road].segments
           if s.start_m <= path.u0 + path.length_m and s.end_m >= path.u0):
        raise ValueError('Future witness outside straight model domain')
    cov = feedback[frame]['covariance']
    args = dict(path=path, envelope=q.envelope(3 * math.sqrt(cov[0][0])), cfg=lc, lane_count=count,
                lane_width_m=width, lateral_bound_m=3 * math.sqrt(cov[1][1]) + lc.abort_tracking_margin_m,
                deadline_station_m=connection.decision_station_m, crossing_permitted=True,
                source_verified=True, free_flow_mps=prediction['source_free_flow_mps'], straight_road=True)
    replayed = assess(prediction=prediction, **args)
    if replayed != prediction['common_assessment']['primary']:
        raise ValueError('Original complete assessment does not reproduce')
    if decision.get('primary', {}).get('result') != replayed['result']:
        raise ValueError('Live primary safety result conflicts with independent replay')
    traffic = LaneTraffic.from_gt_lane_table(native_traffic(f, frame, count), range_offset_m=cfg['acc']['radar_range_offset_m'])
    current = mobil_terms(lc, float(first['speed_mps']), prediction['source_free_flow_mps'], path.from_lane, path.to_lane, traffic)
    bad = {key for key, value in replayed['checks'].items() if value['status'] == 'fail'}
    witness = bool(current.safe and decision.get('result') == 'blocked' and replayed['result'] == 'blocked'
                   and bad.intersection(('body_clearance', 'traffic_braking')))
    return frame, witness


def origin_contains_body(f, network, lane, cfg):
    root = network.curves[network.topology.root_road_id]
    pos = np.asarray(f['vehicle/position'][-1], float)
    rot = Rotation.from_quat(f['vehicle/rotation'][-1])
    forward, right = rot.apply([0, 0, 1]), rot.apply([1, 0, 0])
    for sx, sz in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
        p = pos + sx * cfg['safety']['car_width'] / 2 * right + sz * 4.43 / 2 * forward
        try:
            station, offset = root.project(p, (0., root.road.length_m))
        except ValueError:
            return False  # an exited/out-of-chart body has not returned
        center, width = list(root.road.section(station).layout(station).values())[lane]
        if not center - width / 2 <= offset <= center + width / 2:
            return False
    return True


def read_facts(recording, family, roles, *, expected_qualification_sha=None, diagnostic_only=True):
    with h5py.File(recording) as f:
        cfg = json.loads(f['meta/runtime_config_json'][0])
        track = yaml.safe_load(cfg['track']['connected_source_yaml'])
        actors = [a for a in track.get('traffic_actors', []) if a.get('enabled', True)]
        if track.get('lead_vehicle', {}).get('enabled', False):
            actors.insert(0, track['lead_vehicle'])
        lanes = tuple(a['lane'] for a in actors)
        rows = [json.loads(x) for x in f['control/route_intent_json']]
        feedback = [json.loads(x) for x in f['control/lane_feedback_json']]
        n = len(rows)
        if len(feedback) != n or len(f['vehicle/speed']) != n:
            raise ValueError('Original recording rows are not aligned')
        network = recorded_network(f)
        root = network.topology.root_road_id
        connection = network.topology.connections[cfg['behavior']['route_intent']['connection_id']]
        layout = list(network.topology.roads[root].section(connection.decision_station_m).layout(connection.decision_station_m))
        if roles['origin_lane'] != track['ego_lane'] or roles['target_lane'] != layout.index(connection.from_lane):
            raise ValueError('Registered actor roles differ from the original track and exit lane')
        times = []
        for i, raw in enumerate(f['vehicle/physics_clock_json']):
            if isinstance(raw, bytes):
                raw = raw.decode()
            clock = parse_physics_clock(raw, expected_kind='vehicle', expected_unity_frame_count=int(f['vehicle/unity_frame_count'][i]))
            if clock.clock is None or not clock.clock.pose_clock_supported:
                raise ValueError('Direct native source clock required')
            times.append(clock.clock.physics_time_s)
        times = np.array(times)
        measured_duration(times, np.zeros(n, bool), .2)
        actor_values = {}
        for key in ('station_m', 'speed_mps', 'desired_speed_mps', 'idm_accel_mps2', 'leader_kind', 'reaction'):
            value = np.asarray(f['vehicle/traffic_actor_' + key], float)
            if value.ndim != 2 or value.shape[0] != n or value.shape[1] < len(lanes) or not np.isfinite(value).all() or np.any(value[:, len(lanes):] != -1):
                raise ValueError('Incomplete actor source or nonpadding extra actor')
            actor_values[key] = value[:, :len(lanes)]
        if not np.all(np.asarray(f['vehicle/traffic_actor_count']) == len(lanes)):
            raise ValueError('Original actor count changed')
        eligible = np.zeros(n, bool)
        own = np.zeros(n)
        owners = [x.decode() if isinstance(x, bytes) else str(x) for x in f['control/final_longitudinal_owner_code']]
        for i, (row, fb) in enumerate(zip(rows, feedback)):
            row['_owner'] = owners[i]
            own[i] = float(fb['mean'][0]) if fb.get('mean') is not None else 0.
            eligible[i] = bool(fb.get('local_candidate_eligible') and row.get('source_available') and row.get('road_id') == root)
            if eligible[i] and (fb['state']['time_s'] != times[i] or row.get('time_s') != times[i] or row['station_m'] != own[i]):
                raise ValueError('Causal source does not share original native epoch')
        lc = LaneChangeConfig.from_config(cfg)
        policy = dict(max_epoch_gap_s=cfg['perception']['lane_feedback']['observer']['max_unobserved_s'],
                      minimum_response_duration_s=.5, fast_rear_closing_mps=2., b_safe_mps2=lc.b_safe_mps2,
                      native_accel_roundoff_mps2=1e-3, recovery_speed_gain_mps=1., abort_progress_max=lc.abort_progress_max)
        future, constrained, unsafe = [], [], []
        if family == 'fast_rear_future_unsafe':
            if cfg['behavior']['route_intent'].get('coordination_mode') != 'enabled':
                raise ValueError('Future-unsafe witness requires enabled, source-qualified admission')
            if any(a.get('reaction') != 'idm' or ExitCoordinationRuntime.fixed_desired_speed(a) is None for a in actors):
                raise ValueError('Future witness outside fixed-desired reactive model domain')
            seen = set()
            for row in rows:
                ref = row.get('coordination_prediction') or {}
                if ref.get('state') != 'shadow' or ref.get('role') != 'counterfactual_commit_now':
                    continue
                source = ref.get('source_recording_frame')
                if type(source) is not int or not 0 <= source < n:
                    raise ValueError('Observation references an invalid original frame')
                decision = rows[source].get('coordination_decision') or {}
                if not decision.get('primary'):
                    # A diagnostic forecast before live admission eligibility
                    # cannot establish a rejected, qualified candidate.
                    continue
                key = ref['artifact_sha256']
                if key in seen:
                    continue
                seen.add(key)
                i, witness = replay_future_witness(f, rows, feedback, ref, network, cfg, lanes,
                    expected_qualification_sha, diagnostic_only)
                if witness:
                    future.append(i)
        for i, row in enumerate(rows):
            if not eligible[i]:
                continue
            traffic = LaneTraffic.from_gt_lane_table(native_traffic(f, i, len(network.topology.roads[root].sections[0].lanes)), range_offset_m=cfg['acc']['radar_range_offset_m'])
            free_flow = float(cfg['trajectory']['target_speed'])
            if not mobil_terms(lc, float(f['vehicle/speed'][i]), free_flow, roles['origin_lane'], roles['target_lane'], traffic).safe:
                unsafe.append(i)
            if family != 'follower_limited_yield' or i == 0 or (row.get('yield_plan') or {}).get('reason') != 'current_lane_follower_would_brake_hard':
                continue
            previous = rows[i - 1].get('yield_plan') or {}
            pair = previous.get('pair')
            if not pair or not eligible[i - 1] or not 0 <= times[i] - times[i - 1] <= policy['max_epoch_gap_s']:
                continue
            current_actors = tuple(YieldActor('traffic/' + str(j), lane, float(actor_values['station_m'][i, j]),
                float(actor_values['speed_mps'][i, j]), float(actor_values['desired_speed_mps'][i, j]), bool(actor_values['reaction'][i, j])) for j, lane in enumerate(lanes))
            obs = YieldObservation(float(times[i]), float(own[i]), float(f['vehicle/speed'][i]), free_flow,
                roles['origin_lane'], roles['target_lane'], float(row['distance_to_decision_m']),
                float(row['preparation']['lane_sequence_distance_m']), current_actors,
                1. + 3 * math.sqrt(feedback[i]['covariance'][0][0]))
            by_id = {a.id: a for a in current_actors}
            lead = by_id.get(pair[0]); rear = by_id.get(pair[1]) if pair[1] is not None else None
            if lead is None or pair[1] is not None and rear is None:
                continue
            planner = ExitYieldPlanner(lc, reference_accel_mps2=cfg['control']['longitudinal']['speed_loop_max_mps2'], reference_jerk_mps3=cfg['control']['longitudinal']['max_jerk'])
            floor = lc.min_speed_ratio * free_flow
            match = min(free_flow, lead.speed_mps)
            center = planner._center(obs, lead, rear)
            matching = own[i] - center <= max(0., match - obs.speed_mps) ** 2 / (2 * planner.accel) + obs.position_bound_m
            desired = max(floor, match) if matching else floor
            if not planner._rear_safe(obs, desired, lc.max_duration_s + lc.confirm_s):
                constrained.append(i)
        return Facts(times, eligible, own, np.asarray(f['vehicle/speed'], float), actor_values['station_m'], actor_values['speed_mps'],
            actor_values['idm_accel_mps2'], actor_values['leader_kind'], actor_values['reaction'], lanes, rows,
            decision_events(f), tuple(future), tuple(constrained), tuple(unsafe), origin_contains_body(f, network, roles['origin_lane'], cfg), len(layout)), policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    with socket.socket() as s:
        if s.connect_ex(('127.0.0.1', 8000)) == 0:
            raise RuntimeError('No heavy offline grading during native acquisition')
    evaluation_sources = verify_evaluation_sources()
    manifest = load(args.manifest)
    manifest_sha256 = sha(args.manifest)
    for key in ('recording', 'registry', 'surface', 'acquisition_receipt', 'capture_plan', 'storage_admission'):
        if sha(manifest[key]['path']) != manifest[key]['sha256']:
            raise ValueError('Changed bound input: ' + key)
    receipt = load(manifest['acquisition_receipt']['path'])
    plan = load(manifest['capture_plan']['path'])
    admission = load(manifest['storage_admission']['path'])
    if (receipt.get('acquisition_valid') is not True or receipt.get('failures')
            or receipt['cell']['regime'] != manifest['regime']
            or receipt['cell']['case']['id'] != manifest['case_id']
            or manifest['recording'] not in receipt['recordings']
            or admission['plan_sha256'] != manifest['capture_plan']['sha256']):
        raise ValueError('Manifest does not bind the original acquisition/case/regime')
    diagnostic = manifest.get('diagnostic_only', True)
    qsha = manifest.get('model_qualification', {}).get('sha256')
    if not diagnostic:
        current = load(EVALUATION_PLAN)
        if plan['baseline_head'] != current['baseline_head'] or qsha is None or sha(manifest['model_qualification']['path']) != qsha:
            raise ValueError('Current-source supplemental grading requires its registered model qualification')
    registry = load(manifest['registry']['path'])
    case = next(c for c in registry['cases'] if c['id'] == manifest['case_id'])
    if sha(REPO / case['track']) != manifest['track_sha256']:
        raise ValueError('Registered scenario source changed')
    settings = registry['levels'][case['level']]
    args.output.mkdir(exist_ok=False, parents=True)
    base = whole_drive(manifest['recording']['path'], case_id=case['id'], regime=manifest['regime'],
                       surface_path=manifest['surface']['path'], registry_path=manifest['registry']['path'], output=args.output / 'whole-drive')
    facts, policy = read_facts(manifest['recording']['path'], manifest['family'], manifest['roles'],
        expected_qualification_sha=qsha, diagnostic_only=diagnostic)
    policy['minimum_response_duration_s'] = settings['minimum_response_duration_s']
    result = grade_facts(facts, manifest['family'], manifest['roles'], policy, base['status'], diagnostic_only=manifest.get('diagnostic_only', True))
    if verify_evaluation_sources() != evaluation_sources or sha(args.manifest) != manifest_sha256:
        raise ValueError('Evaluation source or input manifest changed during grading')
    for key in ('recording', 'registry', 'surface', 'acquisition_receipt', 'capture_plan', 'storage_admission'):
        if sha(manifest[key]['path']) != manifest[key]['sha256']:
            raise ValueError('Bound input changed during grading: ' + key)
    result.update(input_manifest_sha256=manifest_sha256, policy=policy, family=manifest['family'],
                  evaluation_sources=evaluation_sources, evaluation_sources_unchanged=True,
                  original_recording_sha256=manifest['recording']['sha256'],
                  whole_drive_report_sha256=sha(args.output / 'whole-drive/report.json'))
    dump_new(args.output / 'causal-report.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'evaluation_sources'}, indent=2))
    return 0 if result['status'] == 'PASS' else 3


if __name__ == '__main__':
    raise SystemExit(main())
