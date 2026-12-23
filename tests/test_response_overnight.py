"""Schedule, exclusive ownership, exact CI and stop/resume orchestration."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import json
import pytest

from tools import response_overnight as runner
from tools.response_design_inputs import sha


@pytest.mark.parametrize('legacy_wrong_flag',[False,True])
def test_capture_command_reaches_real_cli_parser_before_any_acquisition(monkeypatch,legacy_wrong_flag):
    import argparse,runpy,sys
    command=runner.capture_command('/synthetic/registration.json','a'*64,
        '/synthetic/acquisition.json','b'*64,'synthetic_case')
    if legacy_wrong_flag:command[command.index('--case-id')]='--cell-id'
    monkeypatch.setattr(sys,'argv',command[2:])
    original=argparse.ArgumentParser.parse_args;seen={}
    class ParsedWithoutAcquisition(Exception):pass
    def stop_after_real_parse(parser,*args,**kwargs):
        parsed=original(parser,*args,**kwargs);seen.update(vars(parsed))
        raise ParsedWithoutAcquisition
    monkeypatch.setattr(argparse.ArgumentParser,'parse_args',stop_after_real_parse)
    expected=SystemExit if legacy_wrong_flag else ParsedWithoutAcquisition
    with pytest.warns(RuntimeWarning,match='found in sys.modules'),pytest.raises(expected) as stopped:
        runpy.run_module('tools.response_native_capture',run_name='__main__')
    if legacy_wrong_flag:
        assert stopped.value.code==2 and not seen
    else:
        assert seen==dict(registration='/synthetic/registration.json',registration_sha256='a'*64,
            acquisition='/synthetic/acquisition.json',acquisition_sha256='b'*64,case_id='synthetic_case')


@pytest.mark.parametrize('clock,expected',[
    ('2026-12-20T19:59:00-05:00',False),('2026-12-20T20:00:00-05:00',True),
    ('2026-12-21T00:54:00-05:00',True),('2026-12-21T00:55:00-05:00',False),
    ('2026-12-21T01:30:00-05:00',False),('2026-12-21T05:29:00-05:00',False),
    ('2026-12-21T05:30:00-05:00',True),('2026-12-21T07:24:00-05:00',True),
    ('2026-12-21T07:25:00-05:00',False),('2026-12-21T08:00:00-05:00',False),
    ('2026-12-21T12:00:00-05:00',False),('2026-12-21T01:00:00+00:00',True),
])
def test_complete_capture_and_grade_budget_respects_nightly_and_morning_windows(clock,expected):
    assert runner.capture_window(datetime.fromisoformat(clock)) is expected


def test_naive_clock_or_invalid_morning_cutoff_cannot_start_capture():
    with pytest.raises(ValueError):runner.capture_window(datetime(2026,12,20,22))
    with pytest.raises(ValueError):runner.capture_window(datetime.fromisoformat('2026-12-20T22:00:00-05:00'),24)


def test_existing_nightly_lock_is_preserved_and_own_lock_is_released(tmp_path):
    path=tmp_path/'nightly_job.lock';path.mkdir();(path/'pid').write_text('123\n')
    with runner.nightly_lock(path) as acquired:assert acquired is False
    assert (path/'pid').read_text()=='123\n'
    (path/'pid').unlink();path.rmdir()
    with runner.nightly_lock(path) as acquired:
        assert acquired is True
        assert (path/'job').read_text().strip()=='independent-response-qualification'
    assert not path.exists()


def test_second_worker_cannot_own_same_campaign(tmp_path):
    with runner.worker_lock(tmp_path/'worker.lock'):
        with pytest.raises(BlockingIOError):
            with runner.worker_lock(tmp_path/'worker.lock'):pytest.fail('Duplicate worker admitted')


def ci_example():
    head='a'*40;tested='b'*40;tree='c'*40
    run=dict(head_sha=head,status='completed',conclusion='success',run_attempt=1)
    jobs=[dict(id=1,status='completed',conclusion='success',steps=[dict(conclusion='success')])]
    logs={1:("2026-12-21T00:00:00Z git log -1 --format='%H'\n"
        +"2026-12-21T00:00:00Z '"+tested+"'\n"
        +'2026-12-21T00:00:00Z ==== 9400 passed, 297 skipped, 8 xfailed in 900s ====\n'
        +'2026-12-21T00:00:00Z ==== 2 passed, 2 skipped, 1 xpassed in 9s ====\n'
        +'2026-12-21T00:00:00Z Post job cleanup\n').encode()}
    detail=dict(sha=tested,commit=dict(tree=dict(sha=tree)),parents=[dict(sha=head)])
    return head,run,jobs,logs,detail,tree


def test_ci_requires_actual_tested_full_tree_and_original_complete_logs():
    head,run,jobs,logs,detail,tree=ci_example()
    r=runner.verify_ci_logs(head,run,jobs,logs,lambda _:detail,tree)
    assert r['complete_tree_identical'] is True


@pytest.mark.parametrize('mutation',[
    lambda r,j,l,d:r.update(run_attempt=2),lambda r,j,l,d:r.update(conclusion='failure'),
    lambda r,j,l,d:j[0]['steps'][0].update(conclusion='failure'),lambda r,j,l,d:l.clear(),
    lambda r,j,l,d:l.update({1:l[1].replace(b'9400 passed,',b'1 failed, 9400 passed,')}),
    lambda r,j,l,d:l.update({1:l[1].replace(b'Post job cleanup',b'partial')}),
    lambda r,j,l,d:d['commit']['tree'].update(sha='d'*40),lambda r,j,l,d:d.update(parents=[]),
])
def test_pending_failed_partial_or_different_tree_ci_cannot_release_capture(mutation):
    head,run,jobs,logs,detail,tree=ci_example();mutation(run,jobs,logs,detail)
    with pytest.raises(ValueError):runner.verify_ci_logs(head,run,jobs,logs,lambda _:detail,tree)


@pytest.fixture
def campaign(tmp_path,monkeypatch):
    from tools import response_independent_inputs as inputs,response_holdout_registration as registration
    from tools import response_holdout_qualification as qualification,response_native_capture as capture
    from tools import response_launch_agent
    out=tmp_path/'control';out.mkdir();root=tmp_path/'captures'
    cells=[dict(id='synthetic_'+str(i),regime='asleep',collection=dict()) for i in range(48)]
    plan=dict(cells=cells,source_sha256={})
    acquisition=dict(cells=[dict(id=c['id'],receipt_path=str(root/c['id']/'receipt.json')) for c in cells])
    def ref(p):return dict(path=str(p),sha256=sha(p))
    draft=tmp_path/'draft.json';draft.write_text('{}');local=tmp_path/'local.json';local.write_text('{}')
    value=dict(schema='response_independent_overnight_campaign_v1',case_count=48,source_root=str(runner.ROOT),
        source_revision='a'*40,capture_cutoff_hour=8,draft=ref(draft),local_checks=ref(local),control_root=str(out),
        capture_root=str(root),qualification_root=str(tmp_path/'qualified'))
    path=tmp_path/'campaign.json';path.write_text(json.dumps(value))
    monkeypatch.setattr(runner,'require_source',lambda _:None)
    monkeypatch.setattr(response_launch_agent,'verify_agent',lambda *a:None)
    monkeypatch.setattr(runner,'poll_ci',lambda *a:local)
    monkeypatch.setattr(runner,'readiness',lambda *a:local)
    monkeypatch.setattr(runner,'capture_window',lambda *a:True)
    monkeypatch.setattr(runner,'fits_window',lambda *a:True)
    monkeypatch.setattr(runner,'host_ready',lambda *a:True)
    original_lock=runner.nightly_lock
    monkeypatch.setattr(runner,'nightly_lock',lambda:original_lock(tmp_path/'nightly_job.lock'))
    def freeze(*args):
        (out/'registration.json').write_text('{}');(out/'acquisition.json').write_text('{}')
        (out/'registration.json.freeze.json').write_text('{}')
    monkeypatch.setattr(inputs,'freeze_draft',freeze)
    monkeypatch.setattr(registration,'load_registration',lambda *a:plan)
    monkeypatch.setattr(qualification,'collection_contract',lambda *a:None)
    monkeypatch.setattr(qualification,'_acquisition_manifest',lambda *a:acquisition)
    monkeypatch.setattr(capture,'check_pins',lambda *a:None)
    monkeypatch.setattr(capture,'storage_snapshot',lambda *a:{})
    monkeypatch.setattr(capture,'require_space',lambda *a:None)
    monkeypatch.setattr(capture,'execution_contract',lambda *a:dict(reservation_bytes=4*1024**3))
    return path,out,root,value


def test_invalid_service_profile_cannot_reach_ci_or_capture(campaign,monkeypatch):
    from tools import response_launch_agent
    path,out,_,_=campaign
    def reject(*args):raise ValueError('Actual interactive profile required')
    monkeypatch.setattr(response_launch_agent,'verify_agent',reject)
    monkeypatch.setattr(runner,'poll_ci',lambda *a:pytest.fail('Profile gate bypassed'))
    with pytest.raises(ValueError,match='interactive profile'):runner.run_campaign(path,sha(path))
    assert not (out/'registration.json').exists()


def test_first_failed_stage_stops_without_retry_or_later_captures(campaign,monkeypatch):
    path,out,_,_=campaign;commands=[]
    def fail(command,*args):commands.append(command);raise RuntimeError('synthetic functional failure')
    monkeypatch.setattr(runner,'run_owned',fail)
    with pytest.raises(RuntimeError,match='functional failure'):runner.run_campaign(path,sha(path))
    assert len(commands)==1 and (out/'STOP.json').is_file() and not (out/'DONE.json').exists()
    runner.run_campaign(path,sha(path));assert len(commands)==1


def test_interrupted_attempt_is_preserved_and_never_recaptured(campaign,monkeypatch):
    path,out,root,_=campaign;(root/'synthetic_0').mkdir(parents=True)
    monkeypatch.setattr(runner,'run_owned',lambda *a:pytest.fail('Interrupted attempt must not be retried'))
    with pytest.raises(ValueError,match='Unacknowledged original attempt'):runner.run_campaign(path,sha(path))
    assert (out/'STOP.json').is_file() and (root/'synthetic_0').is_dir()


def test_completed_case_is_verified_and_skipped_on_resume(campaign,monkeypatch):
    path,out,root,_=campaign;done=out/'completed';done.mkdir();(done/'synthetic_0.json').write_text('{}')
    verified=[];commands=[]
    monkeypatch.setattr(runner,'verify_completed',lambda record,cell,*args:verified.append(cell['id']))
    def fail_next(command,*args):commands.append(command);raise RuntimeError('stop synthetic second case')
    monkeypatch.setattr(runner,'run_owned',fail_next)
    with pytest.raises(RuntimeError):runner.run_campaign(path,sha(path))
    assert verified==['synthetic_0'] and commands[0][-1]=='synthetic_1'


def test_ci_not_ready_never_freezes_or_launches(campaign,monkeypatch):
    path,out,_,_=campaign
    monkeypatch.setattr(runner,'poll_ci',lambda *a:None)
    monkeypatch.setattr(runner,'run_owned',lambda *a:pytest.fail('CI gate bypassed'))
    def interrupt(_):raise KeyboardInterrupt('synthetic wait interrupted')
    monkeypatch.setattr(runner.time,'sleep',interrupt)
    with pytest.raises(KeyboardInterrupt):runner.run_campaign(path,sha(path))
    assert not (out/'registration.json').exists() and (out/'STOP.json').exists()


def test_complete_dry_run_grades_each_case_before_next_capture_and_calls_trusted_issuer(campaign,monkeypatch):
    path,out,root,value=campaign;calls=[]
    monkeypatch.setattr(runner,'verify_completed',lambda *a:None)
    def stage(command,*args):
        module=command[2]
        if module=='tools.response_native_capture':
            cid=command[-1];calls.append(('capture',cid))
        elif module=='tools.response_overnight':
            cid=command[command.index('--case-id')+1];calls.append(('grade',cid))
            folder=Path(command[-1]);folder.mkdir(parents=True);(folder/'assessment.json').write_text('{}')
        elif module=='tools.response_holdout_qualification':
            calls.append(('issuer',None));folder=Path(command[-1]);folder.mkdir(parents=True)
            (folder/'qualification.json').write_text('{"synthetic_test_only":true}')
        else:pytest.fail('Unexpected stage')
    monkeypatch.setattr(runner,'run_owned',stage)
    runner.run_campaign(path,sha(path))
    assert calls==[pair for i in range(48) for pair in [('capture','synthetic_'+str(i)),('grade','synthetic_'+str(i))]]+[('issuer',None)]
    assert len(list((out/'completed').glob('*.json')))==48
    assert (out/'DONE.json').exists() and not (out/'STOP.json').exists()
    before=list(calls);runner.run_campaign(path,sha(path));assert calls==before
