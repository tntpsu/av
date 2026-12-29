from copy import deepcopy
from dataclasses import asdict,replace
import hashlib,itertools,json,pickle,queue,time
from pathlib import Path
from types import SimpleNamespace

import h5py,numpy as np,pytest,yaml

from av_stack.response_prediction import ResponseCoordinationRuntime,calculate_response_snapshot
from av_stack.exit_route import ExitRouteRuntime
from behavior.coordinated_assessment import ErrorEnvelope
from behavior.coordination_evidence import model_identity,digest,QualifiedEnvelope
from behavior.response_evidence import ORIGINAL_POLICY,verify_qualification
from behavior.response_options import evaluate_union
from behavior.response_hypotheses import ConditionalDriver
from bridge.client import UnityBridgeClient
from data.formats.data_format import ControlCommand,RecordingFrame
from data.recorder import DataRecorder
from response_prediction_contract import config,load_domain
from tests.test_response_hypotheses import DOMAIN,history,motion
from tests.test_response_observation import scene as raw_scene,decode
from tests.test_coordinated_assessment import scene as assessment_scene
from tests.test_recorder_lane_change_fields import _vs


def settings(tmp_path,domain=DOMAIN,lanes=(2,2)):
    value=dict(schema='driver_response_domain_v1',**asdict(domain),actor_lanes=lanes)
    p=tmp_path/'domain.json';p.write_text(json.dumps(value))
    return dict(mode='shadow',domain_path=str(p),domain_sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def test_domain_is_hash_bound_and_source_registry_is_explicit(tmp_path):
    s=settings(tmp_path);assert load_domain(config(s))==(DOMAIN,(2,2))
    p=Path(s['domain_path']);p.write_text(p.read_text()+' ')
    with pytest.raises(ValueError,match='changed'):load_domain(s)
    with pytest.raises(ValueError):config(dict(s,mode='enabled'))


def test_held_signal_preserves_original_episode_and_never_renews_identity():
    raw,camera=raw_scene();original=decode(raw,camera).indication
    p=json.loads(raw['egoAppliedIndicationJson'])
    p.update(reason='held_accepted_intention',source_fresh=False,feedback_deadline_physics_s=9.2)
    raw['egoAppliedIndicationJson']=json.dumps(p)
    held=decode(raw,camera).indication
    assert held.events==original.events and held.episode_start_s==original.episode_start_s
    assert held.trace_seq==original.trace_seq and held.target_lane==original.target_lane
    p['source_fresh']=True;raw['egoAppliedIndicationJson']=json.dumps(p)
    with pytest.raises(ValueError):decode(raw,camera)


def test_indication_uses_common_actual_command_queue_and_journal():
    # No sender thread or network: exercise the real common publication path.
    c=UnityBridgeClient.__new__(UnityBridgeClient)
    c._control_queue=queue.Queue(maxsize=1);c._control_dropped=0
    request=dict(schema='lane_indication_request_v1',target_lane=2,side=1,lane_count=3)
    feedback=dict(local_candidate_eligible=True,input_physics_time_s=10.,feedback_deadline_physics_s=10.2,
                  physical_lane_index=1,indication_request=request)
    c.set_control_command(.1,.2,0.,trace_context=dict(writer='camera',feedback=feedback),feedback_deadline_physics_s=10.2)
    command=c._control_queue.get_nowait()
    assert command['indication_enabled'] and command['indication_target_lane']==2 and command['indication_side']==1
    assert command['feedback_deadline_physics_s']==10.2 and command['feedback_deadline_enabled']
    assert command['steering']==.1 and command['throttle']==.2 and command['brake']==0
    assert command['trace_session'] and command['trace_seq']>0
    feedback['feedback_deadline_physics_s']=10.3
    with pytest.raises(ValueError):c.set_control_command(0.,0.,0.,trace_context=dict(feedback=feedback),feedback_deadline_physics_s=10.2)
    assert c._control_queue.empty()


def test_applied_signal_receipts_roundtrip_async_recording_and_resize(tmp_path):
    rec=DataRecorder(str(tmp_path),recording_name='response-signal')
    packets=[json.dumps(dict(frame=i,payload='x'*5000)) for i in range(3)]
    for i,packet in enumerate(packets):
        rec.record_frame(RecordingFrame(timestamp=float(i),frame_id=i,
            vehicle_state=_vs(i,ego_applied_indication_json=packet),
            control_command=ControlCommand(timestamp=float(i),steering=0.,throttle=0.,brake=0.)))
    rec.close()
    with h5py.File(rec.output_file) as f:
        assert [x.decode() for x in f['vehicle/ego_applied_indication_json'][:]]==packets
        assert len(f['vehicle/speed'])==len(packets)


def job():
    inp,owners=motion()
    # A large current opening; actual safety is assessed, not a boolean stub.
    inp=replace(inp,actors=tuple(replace(a,station_m=inp.station_m+(100 if i==0 else -50)) for i,a in enumerate(inp.actors)),
                first_control=replace(inp.first_control,final_target_mps=12.,reference_accel_mps2=None))
    return dict(input=inp,owners=owners,response_seeds=history().freeze(),source_unity_frame_count=500,source_recording_frame=7)


def context():return dict(envelope=ErrorEnvelope(**ORIGINAL_POLICY),lateral_bound_m=.1,deadline_station_m=2000.,crossing_permitted=True)


def actual_first(j):
    from behavior.coordinated_prediction import rollout
    p=rollout(j['input'],**j['owners'],driver_response=ConditionalDriver(j['response_seeds'][0],signal_policy='path_completion'),horizon_s=.05)
    return {k:p['trace'][0][k] for k in ('throttle','brake')}


def test_real_three_mode_departure_and_cancellation_checks_keep_live_owners_private():
    j=job();before=pickle.dumps(j)
    result=evaluate_union(j,context=context(),deadline_wall_s=time.monotonic()+20,current_source=lambda:True,actual_command=actual_first(j))
    assert result['result']=='conditional_pass',result
    assert set(result['branches'])=={'open','hold','close'}
    assert all(b['primary']['result']=='conditional_pass' and b['recovery']['result']=='conditional_pass' for b in result['branches'].values())
    assert result['target_lane_time_s']==max(b['primary']['metrics']['target_lane_time_s'] for b in result['branches'].values())
    assert before==pickle.dumps(j) and result['command_authority'] is False


def test_real_road_deadline_negative_blocks_every_conditional_departure():
    j=job();result=evaluate_union(j,context=dict(context(),deadline_station_m=0.),deadline_wall_s=time.monotonic()+20,
        current_source=lambda:True,actual_command=actual_first(j))
    assert result['result']=='blocked' and all(b['primary']['result']=='blocked' for b in result['branches'].values())


def test_real_closing_response_blocks_a_candidate_the_opening_response_allows():
    j=job();a,b=j['input'].actors
    j['input']=replace(j['input'],actors=(a,replace(b,station_m=j['input'].station_m-17.)))
    result=evaluate_union(j,context=context(),deadline_wall_s=time.monotonic()+20,
        current_source=lambda:True,actual_command=actual_first(j))
    assert result['branches']['open']['primary']['result']=='conditional_pass'
    assert result['branches']['hold']['primary']['result']=='conditional_pass'
    assert result['branches']['close']['primary']['result']=='blocked'
    assert result['result']=='blocked' and result['command_authority'] is False


@pytest.mark.parametrize('fault',['deadline','source','first_command','probe','missing','mixed_epoch'])
def test_union_protocol_failure_never_produces_partial_authority(fault):
    j=job();deadline=time.monotonic()+20;source=lambda:True;command=actual_first(j)
    if fault=='deadline':deadline=0
    elif fault=='source':source=lambda:False
    elif fault=='first_command':command['throttle']+=.1
    elif fault=='probe':j['response_seeds']=tuple(replace(s,signal_origin='native_probe') for s in j['response_seeds'])
    elif fault=='missing':j['response_seeds']=j['response_seeds'][:1]
    else:j['response_seeds']=(j['response_seeds'][0],j['response_seeds'][1],replace(j['response_seeds'][2],source_time_s=9.9))
    with pytest.raises((ValueError,TimeoutError)):
        evaluate_union(j,context=context(),deadline_wall_s=deadline,current_source=source,actual_command=command)


def receipt(cfg):
    cells=[]
    for i,(regime,mode,role,family) in enumerate(itertools.product(('awake','asleep'),('open','hold','close'),(-1,1),('keep','departure','recovery'))):
        roles=['executed_keep'] if family=='keep' else ['executed_commit','executed_continuation'] if family=='departure' else ['executed_recovery']
        cells.append(dict(id=str(i),regime=regime,truth_branch=mode,initial_relative_role=role,family=family,status='PASS',envelope_violations=0,
            physical_source_pass=True,scored_future_points=100,recording_sha256=hashlib.sha256(str(i).encode()).hexdigest(),
            assessment_sha256='b'*64,signal_origin='accepted_command',scored_roles=roles))
    return dict(schema_version='driver_response_holdout_qualification_v1',status='PASS',partition='independent_holdout',
        driving_release_complete=False,model_identity=model_identity(cfg),domain_sha256=cfg['behavior']['route_intent']['response_prediction']['domain_sha256'],
        response_domain=json.loads(json.dumps(asdict(DOMAIN))),policy=ORIGINAL_POLICY,prospective_policy_sha256=digest(ORIGINAL_POLICY),
        cells=cells,prospective_cell_ids=[c['id'] for c in cells],development_recording_sha256=[])


@pytest.mark.parametrize('fault',[None,'old_model','widen','truth_mode','missing','duplicate','development','signal','role','zero_points','failure'])
def test_response_qualification_rejects_incomplete_reused_or_drifted_holdout(tmp_path,fault):
    from av_stack.config import load_config
    cfg=load_config();cfg['behavior']['route_intent']=dict(response_prediction=settings(tmp_path))
    p=receipt(cfg)
    if fault=='old_model':p['model_identity']['config_sha256']='0'*64
    elif fault=='widen':p['policy']=dict(ORIGINAL_POLICY,actor_speed_mps=.3)
    elif fault=='truth_mode':p['cells'][0]['truth_branch']='off'
    elif fault=='missing':p['cells'].pop()
    elif fault=='duplicate':p['cells'][0]=deepcopy(p['cells'][1])
    elif fault=='development':p['development_recording_sha256']=[p['cells'][0]['recording_sha256']]
    elif fault=='signal':p['cells'][0]['signal_origin']='native_probe'
    elif fault=='role':p['cells'][0]['scored_roles']=[]
    elif fault=='zero_points':p['cells'][0]['scored_future_points']=0
    elif fault=='failure':p['cells'][0]['envelope_violations']=1
    if fault is None:assert verify_qualification(json.dumps(p).encode(),cfg,DOMAIN).policy==ErrorEnvelope(**ORIGINAL_POLICY)
    else:
        with pytest.raises(ValueError):verify_qualification(json.dumps(p).encode(),cfg,DOMAIN)


@pytest.mark.parametrize('requested',[False,True])
def test_unqualified_response_runtime_blocks_ordinary_and_mandatory_but_retains_active_owner(requested):
    from tests.test_coordinated_prediction import scene
    from behavior.lane_change import LaneChangeObservation,LaneTraffic
    runtime=ResponseCoordinationRuntime.__new__(ResponseCoordinationRuntime)
    runtime.qualification=None;runtime.route=SimpleNamespace(last_intent=dict(requested=requested))
    owner=SimpleNamespace(_lane_change_decision=None)
    obs=LaneChangeObservation(10.,300.,8.,12.,3,3.6,1,1,LaneTraffic())
    guarded=runtime.admission(owner,obs,{}, {},None,None,True)
    assert guarded.coordinated_departure_required and guarded.coordinated_timing is None
    for state in ('changing','abort'):
        owner._lane_change_decision=SimpleNamespace(state=state)
        assert runtime.admission(owner,obs,{}, {},None,None,True) is obs


def test_response_cancellation_is_distinct_from_keeping_current_intention():
    from behavior.coordinated_options import initial_recovery,assessment_arguments
    j=job();seed=j['response_seeds'][0]
    # A settled opening response must return on cancellation, not wait for a
    # zero-displacement hold path's artificial end station.
    state=seed.response;state.phase=3;state.offset_mps=-1.5;state.offset_rate_mps2=0.;state.episode=True;state.role=-1
    j['owners']['driver_response']=ConditionalDriver(seed,signal_policy='path_completion')
    args=assessment_arguments(j,**context());hold=initial_recovery(j,args,horizon_s=5.)
    assert hold['kind']=='origin_hold_cancel'
    assert j['owners']['driver_response'].policy=='path_completion' and seed.response.offset_mps==-1.5
    assert j['owners']['driver_response'].for_recovery().policy=='cancel_at_source'
