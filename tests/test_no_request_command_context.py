"""Actual root context and publisher interoperability with native no-request lock."""
from copy import deepcopy
from queue import Queue
from types import SimpleNamespace
import pytest
from tests.test_exit_runtime import assets,runtime
from bridge.client import UnityBridgeClient


def disabled_route(assets):
    r=runtime(assets);r.cfg['requested']=False
    assert r.yield_runtime is r.coordination_runtime is None
    return r


def publish(route,writer='camera',throttle=.16):
    client=UnityBridgeClient.__new__(UnityBridgeClient)
    client._control_queue=Queue(maxsize=1);client._control_dropped=0;client._control_trace=None
    assert client.set_control_command(.0042,throttle,0. if throttle else 1.,target_lane_index=1,
        feedback_deadline_physics_s=1.06,trace_context=dict(writer=writer,feedback=dict(route=route)))
    return client._control_queue.get_nowait()


def test_disabled_root_retains_diagnostic_connection_but_requests_no_connection(assets):
    r=disabled_route(assets);context=r.command_context()
    assert context['connection_id']==r.connection.id
    assert context['command_connection_id']==''
    assert context['road_id']==context['command_road_id']==r.topology.root_road_id
    assert context['track_sha256']==r.track_sha256


@pytest.mark.parametrize('writer',['camera','interframe'])
@pytest.mark.parametrize('throttle',[0.,.16])
def test_real_publisher_preserves_driving_inputs_without_new_connection(assets,writer,throttle):
    r=disabled_route(assets);context=r.command_context()
    # Also isolate marshalling from source construction in the original failure.
    context['command_connection_id']=''
    command=publish(context,writer,throttle)
    assert command['route_connection_id']==''
    assert command['route_road_id']==r.topology.root_road_id and command['route_track_sha256']==r.track_sha256
    assert command['target_lane_index']==1 and command['steering']==.0042
    assert command['throttle']==throttle and command['brake']==(0. if throttle else 1.)
    assert command['feedback_deadline_enabled'] is True and command['feedback_deadline_physics_s']==1.06
    assert not command.get('indication_enabled',False) and command.get('indication_target_lane',-1)==-1
    assert command.get('indication_side',0)==0 and not command['ground_truth_mode'] and not command['randomize_start']
    assert not command.get('response_qualification_sha256','') and not command.get('response_path_epoch','')


@pytest.mark.parametrize('kind',['requested','yield','coordination','branch','handoff','preparing','committed'])
def test_existing_exit_or_experiment_context_keeps_original_connection(assets,kind):
    r=disabled_route(assets)
    if kind=='requested':r.cfg['requested']=True
    if kind=='yield':r.yield_runtime=SimpleNamespace()
    if kind=='coordination':r.coordination_runtime=SimpleNamespace()
    if kind=='branch':r.estimator=SimpleNamespace(road_id='exit')
    if kind=='handoff':r.handoff={'original_receipt':True}
    if kind=='preparing':r.preparing=True
    if kind=='committed':r.committed=True
    context=r.command_context();assert 'command_connection_id' not in context
    assert publish(context)['route_connection_id']==r.connection.id


@pytest.mark.parametrize('fault',['nonempty','missing_label','none','wrong_road','handoff'])
def test_explicit_no_connection_cannot_forge_or_drop_route_provenance(assets,fault):
    context=disabled_route(assets).command_context();context['command_connection_id']=''
    if fault=='nonempty':context['command_connection_id']='another-exit'
    if fault=='missing_label':context['connection_id']=''
    if fault=='none':context['command_connection_id']=None
    if fault=='wrong_road':context['command_road_id']='foreign-road'
    if fault=='handoff':context['handoff']={'original_receipt':True}
    with pytest.raises(ValueError):publish(context)
