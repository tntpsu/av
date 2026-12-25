"""An illuminated login screen cannot stand in for awake simulator conditions."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from tools import response_display_bootstrap as display
from tools import response_overnight as runner
from tools import response_native_capture as capture

def row(locked=False,uid=501):
    return dict(kCGSSessionOnConsoleKey=True,kCGSSessionUserIDKey=uid,CGSSessionScreenIsLocked=locked)

@pytest.mark.parametrize('locked',[True,False])
def test_actual_console_lock_flag_is_independent_of_display_power(locked):
    value=display.console_session(dict(IORegistryEntryChildren=[dict(IOConsoleUsers=[row(locked)])]),501)
    assert value['locked'] is locked and value['on_console'] is True and value['user_id']==501
    assert 'UserName' not in json.dumps(value)

@pytest.mark.parametrize('fault',['absent','other_user','off_console','ambiguous','missing_flag','non_boolean'])
def test_missing_or_ambiguous_session_cannot_admit_awake_capture(fault):
    rows=[row()]
    if fault=='absent':rows=[]
    elif fault=='other_user':rows[0]['kCGSSessionUserIDKey']=502
    elif fault=='off_console':rows[0]['kCGSSessionOnConsoleKey']=False
    elif fault=='ambiguous':rows.append(deepcopy(rows[0]))
    elif fault=='missing_flag':rows[0].pop('CGSSessionScreenIsLocked')
    else:rows[0]['CGSSessionScreenIsLocked']=0
    with pytest.raises(ValueError,match='console session'):display.console_session(dict(IOConsoleUsers=rows),501)

@pytest.mark.parametrize('state,regime,expected',[(True,'awake',False),(False,'awake',True),(True,'asleep',True)])
def test_unattended_worker_waits_for_unlock_only_when_awake_is_required(monkeypatch,tmp_path,state,regime,expected):
    monkeypatch.setattr(runner,'NIGHTLY_LOCK',tmp_path/'not-owned')
    monkeypatch.setattr(capture,'exclusive_host',lambda:None)
    monkeypatch.setattr(runner.subprocess,'check_output',lambda *a,**k:'' if k.get('text') else b'')
    monkeypatch.setattr(display,'current_console_session',lambda:dict(locked=state))
    assert runner.host_ready(regime) is expected

def test_unavailable_session_waits_without_launching(monkeypatch,tmp_path):
    monkeypatch.setattr(runner,'NIGHTLY_LOCK',tmp_path/'not-owned')
    monkeypatch.setattr(capture,'exclusive_host',lambda:None)
    monkeypatch.setattr(runner.subprocess,'check_output',lambda *a,**k:'' if k.get('text') else b'')
    def missing():raise ValueError('Unavailable session')
    monkeypatch.setattr(display,'current_console_session',missing)
    assert runner.host_ready('awake') is False

def test_direct_capture_rejects_locked_session_before_creating_attempt(monkeypatch,tmp_path):
    root=tmp_path/'source';(root/'venv').mkdir(parents=True);(root/'venv/.deps_installed').touch()
    monkeypatch.setattr(capture,'ROOT',root)
    monkeypatch.setattr(capture,'execution_contract',lambda *a:{})
    monkeypatch.setattr(capture,'check_pins',lambda *a:None)
    monkeypatch.setattr(capture,'exclusive_host',lambda:None)
    monkeypatch.setattr(capture,'fits_window',lambda *a:True)
    monkeypatch.setattr(display,'current_console_session',lambda:dict(locked=True))
    from tools import response_holdout_registration as registration
    monkeypatch.setattr(registration,'_read_ref',lambda *a:dict(duration_s=350))
    out=tmp_path/'prospective-case';entry=dict(id='case',receipt_path=str(out/'receipt.json'))
    plan=dict(partition='development',cells=[dict(id='case',regime='awake',validation_case={})],source_sha256={})
    with pytest.raises(RuntimeError,match='unlock the Mac'):
        capture.capture_case(plan,'a'*64,dict(cells=[entry]),'b'*64,'case',tmp_path/'control')
    assert not out.exists()


@pytest.mark.parametrize('locked',[False,True])
@pytest.mark.parametrize('wrapped',[False,True])
def test_explicit_root_flag_with_completed_unique_console_login(locked,wrapped):
    session=dict(kCGSSessionOnConsoleKey=True,kCGSSessionUserIDKey=501,kCGSessionLoginDoneKey=True)
    root=dict(IOConsoleLocked=locked,IOConsoleUsers=[session])
    value=display.console_session([root] if wrapped else root,501)
    assert value['locked'] is locked
    assert 'IOConsoleLocked' in value['source']


@pytest.mark.parametrize('root,session',[(False,True),(True,False),(True,True),(False,False)])
def test_either_explicit_lock_marker_denies_awake_admission(root,session):
    value=display.console_session(dict(IOConsoleLocked=root,IOConsoleUsers=[row(session)]),501)
    assert value['locked'] is (root or session)


@pytest.mark.parametrize('fault',['no_login_done','unfinished_login','non_boolean_login','wrong_user','off_console',
    'other_console_user','malformed_root','malformed_session','unrelated_root','no_user_collection'])
def test_root_fallback_never_infers_unlocked_from_missing_or_ambiguous_evidence(fault):
    session=dict(kCGSSessionOnConsoleKey=True,kCGSSessionUserIDKey=501,kCGSessionLoginDoneKey=True)
    root=dict(IOConsoleLocked=False,IOConsoleUsers=[session])
    if fault=='no_login_done':session.pop('kCGSessionLoginDoneKey')
    elif fault=='unfinished_login':session['kCGSessionLoginDoneKey']=False
    elif fault=='non_boolean_login':session['kCGSessionLoginDoneKey']=1
    elif fault=='wrong_user':session['kCGSSessionUserIDKey']=502
    elif fault=='off_console':session['kCGSSessionOnConsoleKey']=False
    elif fault=='other_console_user':root['IOConsoleUsers'].append(dict(session,kCGSSessionUserIDKey=502))
    elif fault=='malformed_root':root['IOConsoleLocked']=0
    elif fault=='malformed_session':session['CGSSessionScreenIsLocked']=0
    elif fault=='unrelated_root':root=dict(IOConsoleLocked=False,IORegistryEntryChildren=[dict(IOConsoleUsers=[session])])
    else:root=dict(IOConsoleLocked=False,unrelated=session)
    with pytest.raises(ValueError,match='console session'):display.console_session(root,501)
