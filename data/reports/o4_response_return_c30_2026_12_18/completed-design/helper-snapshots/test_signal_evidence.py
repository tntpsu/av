from copy import deepcopy
from behavior.signal_program import KeepSignalProgram
from signal_evidence import assess_signals
from signal_evidence import scored_sources
import pytest

def evidence():
 p=KeepSignalProgram(3,1,2,((70.,2),(80.,-1),(90.,2),(105.,-1)),120.)
 times=[69.8,69.98,70.04,70.3,79.9,80.04,89.9,90.04,90.3,104.9,105.04,119.9]
 events=[];commands=[]
 for i,(when,target) in enumerate(p.events,1):
  events.append(dict(event_seq=i,physics_time_s=when+.04,unity_frame_count=round((when+.04)*50),target_lane=target,
   side=1 if target>=0 else 0,accepted=True,trace_session='s',trace_seq=i,feedback_deadline_physics_s=when+.2))
  commands.append(dict(session='s',command_seq=i,stage='enqueued',source=dict(feedback=dict(local_candidate_eligible=True,
   input_physics_time_s=when+.02,feedback_deadline_physics_s=when+.2,indication_request=dict(target_lane=target,
   experiment_case_id='case',experiment_sha256='a'*64,experiment_owner='signal_only_development')))))
 applied=[];rendered=[]
 for j,t in enumerate(times):
  done=[deepcopy(e) for e in events if e['physics_time_s']<=t];target=done[-1]['target_lane'] if done else -1
  applied.append(dict(schema='native_applied_indication_v1',physics_time_s=t,unity_frame_count=round(t*50),origin='accepted_command',
   dropped_before_seq=0,last_event_seq=len(done),target_lane=target,side=1 if target>=0 else 0,events=done))
  rendered.append(dict(signalProbe=False,targetLane=target,side=1 if target>=0 else 0,lit=target>=0 and j%2==0,actors=[dict(phase=0,offsetMps=0.) for _ in range(3)]))
 native=[]
 for e in events:
  for stage in ('received','input_update','physics_input'):
   native.append(dict(event_seq=len(native)+1,session=e['trace_session'],command_seq=e['trace_seq'],stage=stage,
    deadline_physics_s=e['feedback_deadline_physics_s'],physics_time_s=e['physics_time_s'],unity_frame_count=e['unity_frame_count'],in_fixed_step=stage=='physics_input'))
 return dict(native_events=[dict(events=native)],times=times,frames=[round(t*50) for t in times],applied=applied,rendered=rendered,enqueued=[dict(events=commands)],
  program=p,experiment_sha256='a'*64,case_id='case')

@pytest.mark.parametrize('fault',[None,'probe','frame','render','cancel_lit','missing','identity','expired','wrong_owner','wrong_program','early','no_blink'])
def test_actual_signal_audit_cannot_be_satisfied_by_requested_or_unbound_intent(fault):
 v=evidence()
 if fault=='probe':v['rendered'][1]['signalProbe']=True
 elif fault=='frame':v['applied'][1]['unity_frame_count']+=1
 elif fault=='render':v['rendered'][2]['targetLane']=-1
 elif fault=='cancel_lit':v['rendered'][-1]['lit']=True
 elif fault=='missing':v['enqueued'][0]['events'].pop()
 elif fault=='identity':v['applied'][-1]['events'][0]['trace_seq']=999
 elif fault=='expired':v['enqueued'][0]['events'][0]['source']['feedback']['feedback_deadline_physics_s']=69.
 elif fault=='wrong_owner':v['enqueued'][0]['events'][0]['source']['feedback']['indication_request']['experiment_owner']='production_planner'
 elif fault=='wrong_program':v['enqueued'][0]['events'][0]['source']['feedback']['indication_request']['experiment_sha256']='b'*64
 elif fault=='early':v['enqueued'][0]['events'][0]['source']['feedback']['input_physics_time_s']=69.9
 elif fault=='no_blink':
  for r in v['rendered']:r['lit']=r['targetLane']>=0
 report=assess_signals(**v)
 assert report['status']==('PASS' if fault is None else 'NOT_MET'),report

@pytest.mark.parametrize('frame',[-1,True,1.5,3])
def test_phase_coverage_requires_original_source_row(frame):
 with pytest.raises(ValueError):scored_sources([dict(frame=frame,scored_points=1)],[{},{}])

def test_phase_coverage_retains_every_eligible_original_source():
 assert scored_sources([dict(frame=0,scored_points=0),dict(frame=1,scored_points=9)],[{},{}])==[dict(frame=1,scored_points=9)]


@pytest.mark.parametrize('fault',[None,'later','active','all','phase','no_prior_history'])
def test_only_an_explicit_inactive_startup_prefix_may_lack_receipts(fault):
 v=evidence();v['applied'][0]=None
 if fault=='later':v['applied'][-1]=None
 elif fault=='active':v['rendered'][0]['targetLane']=2
 elif fault=='all':v['applied']=[None]*len(v['applied'])
 elif fault=='phase':v['rendered'][0]['actors'][1]['phase']=4
 elif fault=='no_prior_history':v['applied'][1]=None
 result=assess_signals(**v)
 assert result['status']==('PASS' if fault is None else 'NOT_MET'),result


@pytest.mark.parametrize('fault',[None,'missing','deadline','epoch','frame','identity'])
def test_native_application_binding_is_exact_without_cross_serializer_tolerance(fault):
 import math
 v=evidence()
 # The original source/native clock validator owns cross-producer delivery.
 # Signal ownership must match native control use exactly,not Python's echo.
 last=v['enqueued'][0]['events'][-1]['source']['feedback']
 last['feedback_deadline_physics_s']=math.nextafter(last['feedback_deadline_physics_s'],math.inf)
 if fault=='missing':v['native_events'][0]['events'].pop()
 elif fault=='deadline':v['native_events'][0]['events'][-1]['deadline_physics_s']+=1e-12
 elif fault=='epoch':v['native_events'][0]['events'][-1]['physics_time_s']+=.02
 elif fault=='frame':v['native_events'][0]['events'][-1]['unity_frame_count']+=1
 elif fault=='identity':v['native_events'][0]['events'][-1]['session']='other'
 result=assess_signals(**v)
 assert result['status']==('PASS' if fault is None else 'NOT_MET'),result


@pytest.mark.parametrize('registered',[True,False])
def test_speed_experiment_signal_owner_must_be_registered_explicitly(registered):
 v=evidence()
 for command in v['enqueued'][0]['events']:
  command['source']['feedback']['indication_request']['experiment_owner']='signal_and_lowering_only_development'
 if registered:v['expected_owner']='signal_and_lowering_only_development'
 result=assess_signals(**v)
 assert result['status']==('PASS' if registered else 'NOT_MET'),result
