"""An awake attempt cannot keep running after its console session locks."""
from types import SimpleNamespace
import subprocess
import pytest
from tools import response_native_capture as capture
from tools import response_display_bootstrap as display


@pytest.fixture
def owned(monkeypatch):
    state=dict(polls=0,steps=0,stopped=[])
    def poll():
        state['polls']+=1
        return 0 if state['polls']>3 else None
    proc=SimpleNamespace(pid=12345,poll=poll)
    monkeypatch.setattr(capture,'storage_snapshot',lambda *a:dict(internal_available_bytes=100*1024**3,external_available_bytes=100*1024**3))
    monkeypatch.setattr(capture.time,'monotonic',lambda:float(state['steps']))
    monkeypatch.setattr(capture.time,'sleep',lambda seconds:state.__setitem__('steps',state['steps']+seconds))
    monkeypatch.setattr(capture,'stop_owned',lambda value:state['stopped'].append(value.pid))
    return proc,state


def test_lock_after_unlocked_start_stops_owned_capture_and_retains_observations(monkeypatch,owned):
    proc,state=owned; sessions=iter([dict(locked=False),dict(locked=True)])
    monkeypatch.setattr(display,'current_console_session',lambda:next(sessions))
    observations=[]
    reason=capture.monitor_owned_capture(proc,'unused',1,350.,0.,[],observations)
    assert reason=='console_session_locked'
    assert state['stopped']==[12345] and state['steps']==1
    assert [x['session']['locked'] for x in observations]==[False,True]


@pytest.mark.parametrize('error',[ValueError('ambiguous console'),OSError('registry unavailable'),subprocess.TimeoutExpired('ioreg',5)])
def test_lost_session_evidence_stops_without_guessing_unlocked(monkeypatch,owned,error):
    proc,state=owned
    def unavailable():raise error
    monkeypatch.setattr(display,'current_console_session',unavailable)
    observations=[]
    reason=capture.monitor_owned_capture(proc,'unused',1,350.,0.,[],observations)
    assert reason.startswith('console_session_unavailable:')
    assert state['stopped']==[12345] and observations[0]['session'] is None


def test_final_poll_interval_cannot_hide_lock(monkeypatch,owned):
    proc,state=owned;sessions=iter([dict(locked=False)]*3+[dict(locked=True)])
    monkeypatch.setattr(display,'current_console_session',lambda:next(sessions))
    observations=[]
    assert capture.monitor_owned_capture(proc,'unused',1,350.,0.,[],observations)=='console_session_locked'
    assert len(observations)==4 and state['stopped']==[]


def test_unlocked_whole_interval_returns_without_changing_duration(monkeypatch,owned):
    proc,state=owned
    monkeypatch.setattr(display,'current_console_session',lambda:dict(locked=False))
    observations=[]
    assert capture.monitor_owned_capture(proc,'unused',1,350.,0.,[],observations) is None
    assert len(observations)==4 and all(x['failure'] is None for x in observations)
    assert state['stopped']==[]


def test_asleep_monitor_does_not_require_unlocked_session(monkeypatch,owned):
    proc,state=owned
    def forbidden():raise AssertionError('Asleep checks allow a locked session')
    monkeypatch.setattr(display,'current_console_session',forbidden)
    assert capture.monitor_owned_capture(proc,'unused',1,350.,0.,[]) is None
    assert state['stopped']==[]


@pytest.mark.parametrize('fault',['storage','interrupt','timeout'])
def test_existing_capture_stop_conditions_still_stop_only_owned_process(monkeypatch,owned,fault):
    proc,state=owned;interruptions=[];started=0.
    if fault=='storage':
        def unavailable(*a):raise OSError('SSD removed')
        monkeypatch.setattr(capture,'storage_snapshot',unavailable)
    elif fault=='interrupt':interruptions.append(15)
    else:started=-651.
    reason=capture.monitor_owned_capture(proc,'unused',1,350.,started,interruptions)
    assert reason.startswith(dict(storage='storage_unavailable:',interrupt='interrupted',timeout='launch_timeout')[fault])
    assert state['stopped']==[12345]
