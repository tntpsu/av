"""Kinematics-only response decision inputs; rich intent diagnostics are ignored.

Own lateral state comes from the supplied camera state. Complete current actor
kinematics retain explicit simulator assistance. No native actor preferred speed,
response mode/phase/role/offset/capable bit or future profile is consumed here.
"""
from dataclasses import dataclass
import json
import math

from physics_clock_contract import parse_physics_clock
from behavior.response_policy import ORIGINAL_POLICY


def number(value, name, *, minimum=0.):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
        raise ValueError('Invalid decision field: ' + name)
    return float(value)


@dataclass(frozen=True)
class IndicationEvent:
    seq: int
    time_s: float
    unity_frame: int
    target_lane: int
    side: int


@dataclass(frozen=True)
class AppliedIndication:
    time_s: float
    unity_frame: int
    target_lane: int
    side: int
    episode_start_s: float | None
    change_time_s: float
    origin: str
    trace_session: str
    trace_seq: int
    feedback_deadline_s: float
    last_event_seq: int
    dropped_before_seq: int
    events: tuple[IndicationEvent, ...]


def decode_indication(raw, *, time_s, unity_frame, lane_count, allow_probe=False):
    """Only native body-epoch application receipts, never requested intentions."""
    p = json.loads(raw)
    if not isinstance(p, dict) or p.get('schema') != 'native_applied_indication_v1':
        raise ValueError('Native applied indication receipt required')
    if type(p.get('unity_frame_count')) is not int or p['unity_frame_count'] != unity_frame:
        raise ValueError('Indication body epoch mismatch')
    t = number(p.get('physics_time_s'), 'indication physics time')
    if t != time_s or type(p.get('accepted')) is not bool or type(p.get('source_fresh')) is not bool:
        raise ValueError('Same-epoch indication receipt required')
    target, side = p.get('target_lane'), p.get('side')
    if type(target) is not int or not -1 <= target < lane_count or type(side) is not int or side not in (-1, 0, 1):
        raise ValueError('Invalid actual indication')
    start = p.get('episode_start_physics_s')
    if target < 0:
        if side != 0 or start not in (None,-1):
            raise ValueError('Cancelled indication cannot retain an active episode')
        start = None
    elif side == 0 or number(start, 'indication start') > t:
        raise ValueError('Actual indication episode required')
    if not p['accepted'] and (target >= 0 or p.get('reason') != 'physics_source_unavailable'):
        raise ValueError('Rejected command cannot create intention')
    origin = p.get('origin')
    changed = number(p.get('state_change_physics_s'), 'indication state change')
    if changed > t or (target >= 0 and changed != start):
        raise ValueError('Actual indication state-change epoch required')
    session, seq = p.get('trace_session'), p.get('trace_seq')
    deadline = p.get('feedback_deadline_physics_s')
    if origin == 'accepted_command':
        if not isinstance(session, str) or not session or type(seq) is not int or seq <= 0:
            raise ValueError('Applied command identity required')
        deadline = number(deadline, 'feedback deadline',minimum=-1. if target<0 else 0.)
        if target >= 0 and (not p['source_fresh'] or deadline + 1e-9 < t):
            if p['source_fresh'] or p.get('reason')!='held_accepted_intention':
                raise ValueError('Expired command cannot create or renew intention')
    elif origin == 'native_probe' and allow_probe:
        # Explicit characterization source. This origin is never eligible for
        # ordinary exit authority, even if its actor forecasts later pass.
        if session != '' or type(seq) is not int or seq != 0 or type(deadline) not in (int, float) or deadline != -1:
            raise ValueError('Probe cannot impersonate an accepted command')
    else:
        raise ValueError('Unsupported or unqualified indication origin')
    last, dropped, raw_events = p.get('last_event_seq'),p.get('dropped_before_seq'),p.get('events')
    if type(last) is not int or type(dropped) is not int or not 0 <= dropped <= last or type(raw_events) is not list or len(raw_events)>64 or len(raw_events)!=last-dropped:
        raise ValueError('Complete bounded indication transition history required')
    events=[];previous_time=-1.;previous_frame=-1
    for i,event in enumerate(raw_events,start=dropped+1):
        if not isinstance(event,dict) or type(event.get('event_seq')) is not int or event['event_seq']!=i:
            raise ValueError('Indication transition sequence gap')
        et=number(event.get('physics_time_s'),'transition epoch');ef=event.get('unity_frame_count')
        lane,eside=event.get('target_lane'),event.get('side')
        if not previous_time<=et<=t or type(ef) is not int or not previous_frame<=ef<=unity_frame or ef<0:
            raise ValueError('Indication transition clock mismatch')
        if type(lane) is not int or not -1<=lane<lane_count or type(eside) is not int or eside not in (-1,0,1) or (lane<0)!=(eside==0):
            raise ValueError('Invalid applied indication transition')
        accepted=event.get('accepted')
        if type(accepted) is not bool or (not accepted and (lane>=0 or event.get('reason')!='physics_source_unavailable')):
            raise ValueError('Unaccepted transition cannot activate indication')
        if origin=='accepted_command':
            if not isinstance(event.get('trace_session'),str) or not event['trace_session'] or type(event.get('trace_seq')) is not int or event['trace_seq']<=0:
                raise ValueError('Transition lacks actual command identity')
            ed=number(event.get('feedback_deadline_physics_s'),'transition deadline',minimum=-1. if lane<0 else 0.)
            if lane>=0 and ed+1e-9<et:raise ValueError('Expired transition cannot activate indication')
        elif event.get('trace_session')!='' or type(event.get('trace_seq')) is not int or event['trace_seq']!=0 or event.get('feedback_deadline_physics_s')!=-1:
            raise ValueError('Probe transition cannot impersonate a command')
        events.append(IndicationEvent(i,et,ef,lane,eside));previous_time,previous_frame=et,ef
    if events:
        final=events[-1]
        if (final.target_lane,final.side,final.time_s)!=(target,side,changed):
            raise ValueError('Current indication disagrees with its actual transition history')
    elif last!=0 or target!=-1 or side!=0 or changed!=0:
        raise ValueError('An active or changed indication requires its application event')
    return AppliedIndication(t, unity_frame, target, side, start, changed, origin, session, seq, deadline,last,dropped,tuple(events))


@dataclass(frozen=True)
class ObservedActor:
    id: str
    lane: int
    station_m: float
    speed_mps: float


@dataclass(frozen=True)
class ResponseObservation:
    time_s: float
    unity_frame: int
    fixed_dt_s: float
    own_station_m: float
    own_speed_mps: float
    physical_lane: int
    lane_count: int
    actors: tuple[ObservedActor, ...]
    indication: AppliedIndication


def decode_observation(raw, camera_state, *, actor_lanes, lane_count, allow_probe=False):
    if type(lane_count) is not int or lane_count < 1 or type(actor_lanes) is not tuple or not actor_lanes:
        raise ValueError('Explicit immutable actor registry and lane geometry required')
    if any(type(l) is not int or not 0 <= l < lane_count for l in actor_lanes):
        raise ValueError('Unsupported actor lane identity')
    if camera_state.get('local_candidate_eligible') is not True:
        raise ValueError('Current qualified camera state required')
    now = number(camera_state.get('input_physics_time_s'), 'camera body epoch')
    frame, clock, actors = _native_kinematics(raw, now, actor_lanes, lane_count)
    physical = camera_state.get('physical_lane_index')
    if type(physical) is not int or not 0 <= physical < lane_count:
        raise ValueError('Camera-supported physical lane required')
    mean = camera_state.get('mean')
    if not isinstance(mean, (list, tuple)) or len(mean) != 4:
        raise ValueError('Joint camera/localization state required')
    covariance=camera_state.get('covariance')
    if not isinstance(covariance,(list,tuple)) or not covariance or not isinstance(covariance[0],(list,tuple)) or not covariance[0]:
        raise ValueError('Current assisted station uncertainty required')
    bound=3*math.sqrt(number(covariance[0][0],'own station variance'))
    if bound>ORIGINAL_POLICY['own_station_m']:
        raise ValueError('Current station uncertainty outside registered source budget')
    indication = decode_indication(raw.get('egoAppliedIndicationJson'), time_s=now,
        unity_frame=frame, lane_count=lane_count, allow_probe=allow_probe)
    return ResponseObservation(now, frame, clock.clock.fixed_delta_time_s,
        number(mean[0], 'own assisted station'), number(raw.get('speed'), 'own speed'),
        physical, lane_count, tuple(actors), indication)


def _native_kinematics(raw, now, actor_lanes, lane_count):
    if type(lane_count) is not int or lane_count < 1 or type(actor_lanes) is not tuple or not actor_lanes:
        raise ValueError('Explicit immutable actor registry and lane geometry required')
    if any(type(l) is not int or not 0 <= l < lane_count for l in actor_lanes):
        raise ValueError('Unsupported actor lane identity')
    frame = raw.get('unityFrameCount')
    if type(frame) is not int or frame < 0:
        raise ValueError('Current native frame identity required')
    clock = parse_physics_clock(raw.get('physicsClockJson'), expected_kind='vehicle', expected_unity_frame_count=frame)
    if clock.clock is None or not clock.clock.pose_clock_supported or clock.clock.physics_time_s != now:
        raise ValueError('Current direct native body clock required')
    fields = ('trafficActorStationM', 'trafficActorSpeedMps', 'trafficActorReaction')
    arrays = [raw.get(k) for k in fields]
    if any(type(a) is not list or len(a) != len(actor_lanes) for a in arrays):
        raise ValueError('Complete current kinematics required')
    actors = []
    for i, lane in enumerate(actor_lanes):
        if type(arrays[2][i]) not in (int, float) or arrays[2][i] != 1:
            raise ValueError('Only declared current IDM actors are supported')
        actors.append(ObservedActor('traffic/'+str(i), lane,
            number(arrays[0][i], 'actor station'), number(arrays[1][i], 'actor speed')))
    return frame, clock, actors


@dataclass(frozen=True)
class ScalarStationReceipt:
    time_s: float
    unity_frame: int
    source_road_id: str
    station_m: float
    sigma_m: float
    source: str
    uncertainty_model: str


@dataclass(frozen=True)
class ActiveResponseContinuation:
    """Measured body/traffic receipt, with NO current lateral observation."""
    time_s: float
    unity_frame: int
    fixed_dt_s: float
    own_station_m: float
    own_speed_mps: float
    lane_count: int
    actors: tuple[ObservedActor, ...]
    indication: AppliedIndication
    station_source: ScalarStationReceipt


def decode_active_continuation(raw, station, *, actor_lanes, lane_count):
    if type(station) is not ScalarStationReceipt:
        raise ValueError('Explicit measured scalar station receipt required')
    now = number(station.time_s, 'station body epoch')
    scalar = number(station.station_m, 'measured scalar station')
    sigma = number(station.sigma_m, 'measured station uncertainty')
    if (sigma <= 0 or 3*sigma > ORIGINAL_POLICY['own_station_m'] or
            type(station.unity_frame) is not int or station.unity_frame < 0 or
            station.source != 'assisted_gnss_map_station' or
            not isinstance(station.source_road_id, str) or not station.source_road_id or
            not isinstance(station.uncertainty_model, str) or not station.uncertainty_model):
        raise ValueError('Measured scalar source outside registered station budget')
    frame, clock, actors = _native_kinematics(raw, now, actor_lanes, lane_count)
    if frame != station.unity_frame:
        raise ValueError('Scalar station and native body identities differ')
    indication = decode_indication(raw.get('egoAppliedIndicationJson'), time_s=now,
        unity_frame=frame, lane_count=lane_count, allow_probe=False)
    return ActiveResponseContinuation(now, frame, clock.clock.fixed_delta_time_s,
        scalar, number(raw.get('speed'), 'own speed'), lane_count, tuple(actors), indication, station)
