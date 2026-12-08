"""Startup housekeeping must preserve caller GC policy and ordinary driving."""
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import av_stack.runtime_gc as module


def fake(monkeypatch,*,enabled=True,frozen=0):
    calls=[]
    gc=SimpleNamespace(isenabled=lambda:enabled,get_freeze_count=lambda:frozen,
        collect=lambda:calls.append('collect'),freeze=lambda:calls.append('freeze'),unfreeze=lambda:calls.append('unfreeze'))
    monkeypatch.setattr(module,'gc',gc)
    return gc,calls


def test_startup_freezes_after_collection_without_disabling_dynamic_cleanup(monkeypatch):
    gc,calls=fake(monkeypatch);epoch=module.RuntimeGcEpoch(True)
    assert not calls
    epoch.start();epoch.start()
    assert calls==['collect','freeze'] and epoch.owns_freeze
    assert gc.isenabled()
    epoch.close();epoch.close()
    assert calls==['collect','freeze','unfreeze'] and not epoch.owns_freeze


@pytest.mark.parametrize('requested,enabled,frozen',[(False,True,0),(True,False,0),(True,True,12)])
def test_ordinary_disabled_or_caller_frozen_policy_is_untouched(monkeypatch,requested,enabled,frozen):
    _,calls=fake(monkeypatch,enabled=enabled,frozen=frozen);epoch=module.RuntimeGcEpoch(requested)
    epoch.start();epoch.close();assert calls==[]


def test_failed_freeze_releases_only_the_epoch_it_owned(monkeypatch):
    gc,calls=fake(monkeypatch)
    def fail():calls.append('freeze');raise RuntimeError('fixture')
    gc.freeze=fail;epoch=module.RuntimeGcEpoch(True)
    with pytest.raises(RuntimeError):epoch.start()
    assert calls==['collect','freeze','unfreeze'] and not epoch.owns_freeze


def test_collection_failure_does_not_claim_or_unfreeze_a_heap(monkeypatch):
    gc,calls=fake(monkeypatch)
    def fail():raise RuntimeError('fixture')
    gc.collect=fail;epoch=module.RuntimeGcEpoch(True)
    with pytest.raises(RuntimeError):epoch.start()
    epoch.close();assert calls==[]


@pytest.mark.parametrize('connected,stop_failure',[(False,False),(True,False),(True,True)])
def test_drive_restores_housekeeping_only_after_recorder_and_vehicle_stop(monkeypatch,connected,stop_failure):
    from av_stack.orchestrator import AVStack
    events=[]
    epoch=SimpleNamespace(start=lambda:events.append('prepare'),close=lambda:events.append('restore'))
    factory=Mock(return_value=epoch);monkeypatch.setattr(module,'RuntimeGcEpoch',factory)
    def stop():
        events.append('stop')
        if stop_failure:raise RuntimeError('stop fixture')
    owner=SimpleNamespace(config={'trajectory':{'lane_reference_source':'camera_lane_map_context'}},
        safety_config={},_exit_route_runtime=object() if connected else None,
        _wait_for_bridge=lambda **kw:True,_wait_for_first_frame=lambda **kw:True,stop=stop)
    if stop_failure:
        with pytest.raises(RuntimeError):AVStack.run(owner,duration=0.)
    else:AVStack.run(owner,duration=0.)
    assert events==(['prepare','stop','restore'] if connected else ['stop'])
    assert factory.called==connected
