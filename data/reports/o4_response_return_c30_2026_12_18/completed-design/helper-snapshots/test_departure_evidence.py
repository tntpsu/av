from copy import deepcopy
import json
import numpy as np
import pytest
from departure_evidence import assess


def evidence():
    times=np.arange(2101)/10;frames=np.arange(len(times))*5
    speed=np.full(len(times),9.);speed[0]=0
    own=1000+9*times
    active=(times>=61)&(times<165)
    actor_speed=np.full((len(times),3),9.);actor_speed[active,1]=10.5
    station=np.column_stack((own+800,own+40+np.cumsum(active)*.15,own-900))
    pin=dict(case_id='test',native_tree='b'*40,maximum_own_speed_mps=13.,actor_speed_upper_mps=[10.54]*3,
        start_time_s=155.,end_time_s=175.,horizon_s=12.,signal_start_time_s=60.)
    rows=[dict(lane_change_reason='keep') for _ in times]
    rows[1560]=dict(lane_change_reason='committed',departure_experiment=dict(experiment_permission=True))
    rows[1650]=dict(lane_change_reason='cooldown')
    receipts=[];observations=[];audits=[]
    for i,(t,frame) in enumerate(zip(times,frames)):
        receipt=dict(schema='native_departure_permission_v1',manifest_sha256='a'*64,case_id='test',native_tree='b'*40,
            physics_time_s=float(t),unity_frame_count=int(frame),violations=0,maximum_own_speed_mps=13.,
            actor_speed_upper_mps=[10.54]*3,native_samples=i*5,bounds_valid=i>0,maximum_observed_own_speed_mps=9.,committed=t>=156)
        if t>=156:receipt.update(commit_trace_session='s',commit_trace_seq=7,commit_physics_time_s=156.)
        receipts.append(receipt)
        phase=0 if t<60 or t>=168 else 1 if t<60.75 else 2 if t<63 else 3 if t<165 else 4
        offset=1.5 if phase in (2,3,4) else 0
        actors=[]
        for k in range(3):
            capable=k==1
            actors.append(dict(actorId=k,capable=capable,phase=phase if capable else 0,role=1 if phase and capable else 0,
                baseDesiredMps=9.,effectiveDesiredMps=9.+offset if capable else 9.,ageS=2. if capable and phase else 0.,
                offsetMps=offset if capable else 0.,offsetRateMps2=0.,deltaMps=1.5,delayS=.75,rateMps2=1.,jerkMps3=2.,rangeM=75.,idmMaxAccelMps2=2.))
        indicated=60<=t<165
        observations.append(json.dumps(dict(schema=1,unityFrameCount=int(frame),targetLane=2 if indicated else -1,
            side=1 if indicated else 0,signalProbe=False,lit=bool(indicated and i%2),signalAgeS=float(t-60) if indicated else 0.,actors=actors)))
        audits.append(json.dumps(dict(schema=1,unityFrameCount=int(frame),actorIds=[0,1,2],modes=[0,1,0])))
    forecasts=[dict(frame=frame,role=role,scored_points=5) for frame,role in [(1560,'executed_commit'),(1570,'executed_continuation'),(1650,'executed_keep')]]
    return dict(times=times,frames=frames,speed=speed,actor_speed=actor_speed,actor_station=station,own_station=own,
        own_offset=np.clip((times-156)/9,0,1)*3.6,counts=np.full(len(times),3),receipts=receipts,pin=pin,
        manifest_sha='a'*64,case=dict(mode='open',expected_commits=1,departure_permission=True),rows=rows,forecasts=forecasts,
        observations=observations,audits=audits,
        native_events=[dict(events=[dict(session='s',command_seq=7,stage=stage,physics_time_s=156.) for stage in ('received','input_update','physics_input')])],
        client_events=[dict(events=[dict(session='s',command_seq=7,stage='enqueued',source=dict(feedback=dict(target_lane_index=2,
            local_candidate_eligible=True,input_physics_time_s=155.98,feedback_deadline_physics_s=156.18)))])])


@pytest.mark.parametrize('fault',[None,'bound','epoch','late_missing','samples','second_commit','not_complete',
    'settling','unscored','command','target','identity','teleport','mode','not_responding','stale_commit','wrong_commit_epoch'])
def test_mechanism_requires_physical_motion_current_monitor_identity_and_scored_selected_phases(fault):
    v=evidence()
    if fault=='bound':v['receipts'][2000]['violations']=1
    elif fault=='epoch':v['receipts'][1600]['physics_time_s']-=.02
    elif fault=='late_missing':v['receipts'][1600]=None
    elif fault=='samples':v['receipts'][1600]['native_samples']=0
    elif fault=='second_commit':v['rows'][1600]['lane_change_reason']='committed'
    elif fault=='not_complete':v['rows'][1650]['lane_change_reason']='changing'
    elif fault=='settling':v['own_offset'][-1]=0
    elif fault=='unscored':v['forecasts'].pop()
    elif fault=='command':v['native_events'][0]['events'].pop()
    elif fault=='target':v['client_events'][0]['events'][0]['source']['feedback']['target_lane_index']=1
    elif fault=='identity':v['counts'][1600]=2
    elif fault=='teleport':v['actor_station'][1600,1]+=10
    elif fault=='mode':v['audits'][1600]=v['audits'][1600].replace('[0, 1, 0]','[0, 2, 0]')
    elif fault=='not_responding':v['actor_speed'][:,1]=9.
    elif fault=='stale_commit':v['client_events'][0]['events'][0]['source']['feedback']['feedback_deadline_physics_s']=155.
    elif fault=='wrong_commit_epoch':v['native_events'][0]['events'][0]['physics_time_s']=155.
    if fault=='identity':
        with pytest.raises(ValueError):assess(**v)
    else:
        result=assess(**v)
        assert result['status']==('PASS' if fault is None else 'NOT_MET'),result


def test_two_event_signal_audit_uses_the_same_native_deadline_and_rendering_checks():
    from behavior.signal_program import DepartureSignalProgram
    from signal_evidence import assess_signals
    from test_signal_evidence import evidence as original
    v=original();v['program']=DepartureSignalProgram(3,1,2,((70.,2),(80.,-1)),120.)
    v['enqueued'][0]['events']=v['enqueued'][0]['events'][:2]
    v['native_events'][0]['events']=v['native_events'][0]['events'][:6]
    for p,r in zip(v['applied'],v['rendered']):
        p['events']=[e for e in p['events'] if e['event_seq']<=2];p['last_event_seq']=len(p['events'])
        target=p['events'][-1]['target_lane'] if p['events'] else -1
        p.update(target_lane=target,side=1 if target>=0 else 0)
        r.update(targetLane=target,side=1 if target>=0 else 0,lit=r['lit'] if target>=0 else False)
    assert assess_signals(**v)['status']=='PASS'
    v['native_events'][0]['events'][-1]['deadline_physics_s']+=1e-12
    assert assess_signals(**v)['status']=='NOT_MET'
