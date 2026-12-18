"""Future request boundaries and physical driver uncertainty remain distinct."""
from dataclasses import replace,asdict
import pickle
import pytest
from behavior.preparation_window import PreparationWindow,POLICY
from behavior.exit_yield import YieldActor,YieldObservation,ExitYieldPlanner
from behavior.coordinated_prediction import rollout
from tests.test_coordinated_prediction import scene
from tests.test_response_validation import packet
from tests.test_signal_experiment import program
from tools.response_prediction_validation import project_truth_branch

def prepared(*,normal=12.,rear=False):
    o,owners=scene()
    actors=(YieldActor('blocker',2,294.,9.,9.,True),)
    if rear:actors+=(YieldActor('own-rear',1,291.,15.,9.,True),)
    o=replace(o,speed_mps=10.,actors=actors,target_lane=1,path=replace(o.path,y1=0.,to_lane=1),
        cap_mps=None,cap_accel_mps2=0.,selected_lead_id=None,ceiling=((0.,normal),(2000.,normal)),
        first_control=replace(o.first_control,final_target_mps=normal,reference_accel_mps2=0.))
    yo=YieldObservation(10.,300.,10.,12.,1,2,1000.,60.,actors,1.)
    policy=ExitYieldPlanner(owners['lane_cfg'],reference_accel_mps2=.6,reference_jerk_mps3=1.)
    return o,owners,yo,policy

def test_activation_then_expiry_release_uses_same_private_policy_without_renewing_live_state():
    o,owners,yo,p=prepared();w=PreparationWindow(1,2,10.2,11.)
    assert p.step(w.apply(yo),12.)['cap_mps'] is None and p.last_time is None
    before=pickle.dumps((o,owners,yo,p,w))
    bounded=rollout(o,**owners,yield_policy=p,yield_observation=yo,yield_request_window=w,horizon_s=2.)
    longer=rollout(o,**owners,yield_policy=p,yield_observation=yo,yield_request_window=replace(w,end_time_s=13.),horizon_s=2.)
    points=bounded['trace'][:-1];other=longer['trace'][:-1]
    assert all(a==b for a,b in zip(points,other) if a['time_s']+o.time_s<w.end_time_s)
    assert all(a['target_mps']==12. for a in points if a['time_s']+o.time_s<w.start_time_s)
    assert any(a['target_mps']<10. for a in points if w.active(a['time_s']+o.time_s))
    assert all(a['target_mps']==12. and a['yield_state']=='idle' for a in points if a['time_s']+o.time_s>=w.end_time_s)
    assert other[-1]['target_mps']<10. and bounded['trace'][-1]['speed_mps']>longer['trace'][-1]['speed_mps']
    assert before==pickle.dumps((o,owners,yo,p,w))

@pytest.mark.parametrize('normal,rear',[(4.,False),(12.,True)])
def test_stronger_normal_limit_and_fast_origin_follower_survive_experiment(normal,rear):
    o,owners,yo,p=prepared(normal=normal,rear=rear);w=PreparationWindow(1,2,10.2,11.)
    forecast=rollout(o,**owners,yield_policy=p,yield_observation=yo,yield_request_window=w,horizon_s=1.5)
    points=forecast['trace'][:-1]
    assert all(a['target_mps']<=normal for a in points)
    if not rear:assert all(a['target_mps']==normal for a in points)
    else:
        first=next(a for a in points if w.active(o.time_s+a['time_s']))
        assert first['target_mps']==normal and first['yield_state']=='idle'
        # The current hazard blocks optional slowing; a reactive follower may
        # subsequently brake and make it safe. It is not a permanent ban.
        assert all(a['actors'][-1].speed_mps<a['speed_mps'] for a in points if a['target_mps']<normal)

@pytest.mark.parametrize('fault',['path','missing_policy','epoch','active_stale','inactive_cap','private_schema'])
def test_window_cannot_relax_active_epoch_or_departure_requirements(fault):
    o,owners,yo,p=prepared();w=PreparationWindow(1,2,10.2,11.)
    if fault=='path':o=replace(o,target_lane=2,path=replace(o.path,to_lane=2,y1=3.6))
    elif fault=='missing_policy':p=None;yo=None
    elif fault=='epoch':yo=replace(yo,time_s=9.9)
    elif fault=='active_stale':w=replace(w,start_time_s=9.)
    elif fault=='inactive_cap':p.cap=8.
    elif fault=='private_schema':yo=replace(yo,desired_speed_schema=1)
    with pytest.raises(ValueError):rollout(o,**owners,yield_policy=p,yield_observation=yo,yield_request_window=w,horizon_s=1.)

def test_conditional_physical_preference_is_not_a_live_ego_gap_search_input():
    _,_,yo,_=prepared();w=PreparationWindow(1,2,10.,11.)
    physical=(replace(yo.actors[0],station_m=305.,speed_mps=8.2,desired_speed_mps=7.5),)
    private=w.actors(yo,physical)
    assert private[0].station_m==305. and private[0].speed_mps==8.2 and private[0].desired_speed_mps==9.
    assert physical[0].desired_speed_mps==7.5
    with pytest.raises(ValueError):w.actors(yo,())

@pytest.mark.parametrize('kwargs',[dict(start_time_s=float('nan')),dict(start_time_s=True),dict(start_time_s=-1.),dict(end_time_s=10.),dict(target_lane=3),dict(physical_lane=True)])
def test_invalid_experiment_window_rejected(kwargs):
    values=dict(physical_lane=1,target_lane=2,start_time_s=10.,end_time_s=11.);values.update(kwargs)
    with pytest.raises(ValueError):PreparationWindow(**values)

@pytest.mark.parametrize('fault',[None,'missing','wrong_window','policy','unregistered'])
def test_grading_binds_ego_speed_policy_before_future_truth(fault):
    p=packet();pr=asdict(program());pr['events']=[list(e) for e in pr['events']]
    w=asdict(PreparationWindow(1,2,10.,11.))
    p.update(response_signal_policy='keep_signal_program',response_signal_program=pr,response_signal_experiment_sha256='a'*64,
        response_preparation_window=dict(w),response_speed_policy=POLICY)
    if fault=='missing':p.pop('response_preparation_window')
    elif fault=='wrong_window':p['response_preparation_window']['end_time_s']=12.
    elif fault=='policy':p['response_speed_policy']='fixed_speed'
    expected=dict(expected_experiment_sha256='a'*64,expected_program=pr,expected_preparation_window=None if fault=='unregistered' else w)
    if fault:
        with pytest.raises(ValueError):project_truth_branch(p,'close','accepted_command',**expected)
    else:assert project_truth_branch(p,'close','accepted_command',**expected)['graded_truth_branch']=='close'
