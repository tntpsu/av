"""A prediction observation does not own the car's fresh signal intention."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from av_stack.response_prediction import ResponseCoordinationRuntime
from av_stack.signal_experiment import SignalExperiment
from behavior.signal_program import KeepSignalProgram

SOURCE=json.loads((Path(__file__).parent/'fixtures/native_signal_command_source.json').read_text())
class UnreadablePrediction:
    def __getattribute__(self,name):raise AssertionError('Prediction history was used as signal command authority')

def setup(state):
    b=deepcopy(SOURCE['feedback']);t=b['input_physics_time_s']
    r=ResponseCoordinationRuntime.__new__(ResponseCoordinationRuntime)
    r.signal_experiment=SignalExperiment('regression','a'*64,KeepSignalProgram.parse(SOURCE['program']))
    r.route=SimpleNamespace(yield_runtime=SimpleNamespace(current_observation=SimpleNamespace(time_s=t)),
        last_intent=dict(source_available=True),committed=False,missed=False,aborted=False,
        estimator=SimpleNamespace(road_id='main'),topology=SimpleNamespace(root_road_id='main'))
    r.response_history=SimpleNamespace(last=SimpleNamespace(time_s=t,indication=SimpleNamespace(origin='accepted_command')),unavailable_reason=None)
    if state=='lagged':r.response_history.last.time_s=r.route.yield_runtime.current_observation.time_s=t-.02
    elif state=='unavailable':r.response_history.last=None;r.route.yield_runtime.current_observation=None;r.response_history.unavailable_reason='no_prediction_observation'
    elif state=='unreadable':r.response_history=r.route.yield_runtime=UnreadablePrediction()
    elif state=='route_intent_not_updated':r.route.last_intent=dict(source_available=False)
    o=SimpleNamespace(_lane_model=SimpleNamespace(lane_count=3,physical_lane_index=1,target_lane_index=1,lane_change_permitted=False),
        _camera_lane_snapshot=b,_lane_change_path=None,_lane_change_decision=SimpleNamespace(state='keep'))
    return r,o

@pytest.mark.parametrize('state',['ready','lagged','unavailable','unreadable','route_intent_not_updated'])
def test_native_fresh_own_signal_is_independent_of_prediction_observation_order(state):
    r,o=setup(state)
    assert o._camera_lane_snapshot['local_candidate_eligible'] is True
    assert r.indication_request(o)['target_lane']==SOURCE['expected_program_target_lane']

@pytest.mark.parametrize('fault',['camera','epoch','deadline','road','path','changing','selected','chart','committed'])
def test_own_camera_and_execution_owner_remain_required(fault):
    r,o=setup('unavailable')
    if fault=='camera':o._camera_lane_snapshot['local_candidate_eligible']=False
    elif fault=='epoch':o._camera_lane_snapshot['input_physics_time_s']=None
    elif fault=='deadline':o._camera_lane_snapshot['feedback_deadline_physics_s']=0.
    elif fault=='road':o._lane_model.lane_change_permitted=True
    elif fault=='path':o._lane_change_path=object()
    elif fault=='changing':o._lane_change_decision.state='changing'
    elif fault=='selected':o._lane_model.target_lane_index=2
    elif fault=='chart':r.route.estimator.road_id='exit'
    else:r.route.committed=True
    assert r.indication_request(o)['target_lane']==-1
