"""Real service bytes, public startup clocks, and disjoint future case IDs."""
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,os,plistlib
import h5py
import pytest

from tools import response_launch_agent as service
from tools import response_display_bootstrap as display
from tools.response_independent_inputs import prospective_cases
from tools.response_independent_scenes import matrix,scene_key


def test_real_service_contract_verifies_interactive_current_worker(tmp_path,monkeypatch):
    home=tmp_path/'home';folder=home/'Library/LaunchAgents';folder.mkdir(parents=True)
    monkeypatch.setattr(Path,'home',classmethod(lambda cls:home))
    label='com.philtullai.av-test-capture';campaign=tmp_path/'campaign.json';root=tmp_path/'source';out=tmp_path/'logs'
    cfg=service.build_agent(root,campaign,'a'*64,out,label);p=folder/(label+'.plist');p.write_bytes(plistlib.dumps(cfg))
    value=dict(source_root=str(root),launch_service=dict(label=label,plist_path=str(p),output_root=str(out)))
    state=f' state = running\n pid = {os.getpid()}\n spawn type = interactive (4)\n'
    monkeypatch.setattr(service.subprocess,'check_output',lambda *a,**k:state)
    assert service.verify_agent(value,campaign,'a'*64)['status']=='VERIFIED_INTERACTIVE_SERVICE'
    cfg.pop('ProcessType');p.write_bytes(plistlib.dumps(cfg))
    with pytest.raises(ValueError,match='installed launch service'):service.verify_agent(value,campaign,'a'*64)


@pytest.mark.parametrize('state',['pid = 999999\nspawn type = interactive (4)',
    f'pid = {os.getpid()}\nspawn type = daemon (3)','state = not running'],ids=['other-worker','background-worker','not-running'])
def test_worker_cannot_claim_another_or_background_service(tmp_path,monkeypatch,state):
    home=tmp_path/'home';folder=home/'Library/LaunchAgents';folder.mkdir(parents=True);monkeypatch.setattr(Path,'home',classmethod(lambda cls:home))
    label='com.philtullai.av-test-capture';p=folder/(label+'.plist');campaign=tmp_path/'campaign.json'
    p.write_bytes(plistlib.dumps(service.build_agent(tmp_path,campaign,'a'*64,tmp_path,label)))
    value=dict(source_root=str(tmp_path),launch_service=dict(label=label,plist_path=str(p),output_root=str(tmp_path)))
    monkeypatch.setattr(service.subprocess,'check_output',lambda *a,**k:state)
    with pytest.raises(ValueError,match='current worker'):service.verify_agent(value,campaign,'a'*64)


@pytest.mark.parametrize('fault',['relative','label','hash'])
def test_service_builder_refuses_ambiguous_or_unsafe_bindings(tmp_path,fault):
    args=[str(tmp_path),str(tmp_path/'campaign.json'),'a'*64,str(tmp_path),'com.philtullai.av-test-capture']
    args[{'relative':0,'label':4,'hash':2}[fault]]={'relative':'relative/source','label':'../other','hash':'unbound'}[fault]
    with pytest.raises(ValueError):service.build_agent(*args)


@pytest.fixture
def startup(tmp_path):
    asleep=dict(main_display_id=3,displays=[dict(id=3,asleep=True)])
    awake=deepcopy(asleep);awake['displays'][0]['asleep']=False
    p=tmp_path/'awake.json';p.write_text(json.dumps(dict(schema='pre_player_awake_startup_v1',ready_at='2026-12-21T20:00:00+00:00',
        final_display_state=awake,player_started=False,controller_started=False,recording_started=False)))
    sample=dict(frame_id=10,unity_frame_count=20,unity_time=1.,latest_age_ms=20.,camera_id='front_center')
    return dict(schema='pre_controller_display_startup_v1',ready_at='2026-12-21T20:00:02+00:00',ready_monotonic_s=100.,
        helper_sha256='a'*64,final_display_state=asleep,camera_samples=[sample,dict(sample,frame_id=11,unity_frame_count=21)],
        controller_started=False,recording_started=False,qualification_issued=False,
        pre_player_awake_receipt=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))


def test_sleeping_bootstrap_requires_real_advancing_camera_and_pre_player_phase(startup):
    stamp,mono=display.verify_witness(startup,expected_helper_sha256='a'*64)
    assert stamp.tzinfo is not None and mono==100.


def test_player_readiness_and_sleep_precede_original_power_witness_and_recorder(tmp_path,startup,monkeypatch):
    receipt=tmp_path/'display-startup.json';awake=Path(startup['pre_player_awake_receipt']['path'])
    Path(str(receipt)+'.awake.json').write_bytes(awake.read_bytes())
    calls=[];samples=iter(startup['camera_samples'])
    monkeypatch.setattr(display.os,'kill',lambda *a:calls.append('owned_player_alive'))
    def camera(url):calls.append('camera');return next(samples)
    monkeypatch.setattr(display,'camera_sample',camera)
    monkeypatch.setattr(display,'display_state',lambda:deepcopy(startup['final_display_state']))
    monkeypatch.setattr(display.time,'sleep',lambda t:None)
    def run(command,**kwargs):
        calls.append(tuple(command))
        if 'stdout' in kwargs:kwargs['stdout'].write('original witness\n')
    monkeypatch.setattr(display.subprocess,'run',run)
    value=display.prepare(123,'http://localhost:8000',receipt)
    display.verify_witness(json.loads(receipt.read_bytes()),expected_helper_sha256=hashlib.sha256(Path(display.__file__).read_bytes()).hexdigest())
    sleep=calls.index(('pmset','displaysleepnow'))
    assert calls[:sleep].count('camera')==2
    assert calls.index(('pmset','-g','assertions'))>sleep
    assert value['controller_started'] is False and value['recording_started'] is False
    assert (tmp_path/'power-before.txt').read_text()=='original witness\n'


def test_absent_camera_does_not_sleep_display_or_issue_startup_witness(tmp_path,monkeypatch):
    ticks=iter((0.,1.));monkeypatch.setattr(display.time,'monotonic',lambda:next(ticks))
    monkeypatch.setattr(display.subprocess,'run',lambda *a,**k:pytest.fail('Display changed before native readiness'))
    receipt=tmp_path/'display-startup.json'
    with pytest.raises(RuntimeError,match='advancing fresh camera'):display.prepare(123,'http://localhost:8000',receipt,timeout_s=.1)
    assert not receipt.exists()


@pytest.mark.parametrize('fault',['awake','no_displays','duplicate','stale','no_advance','controller','recorder','helper','clock','tampered_awake'])
def test_invalid_startup_never_qualifies_sleeping_capture(startup,fault):
    if fault=='awake':startup['final_display_state']['displays'][0]['asleep']=False
    elif fault=='no_displays':startup['final_display_state']['displays']=[]
    elif fault=='duplicate':startup['final_display_state']['displays']*=2
    elif fault=='stale':startup['camera_samples'][1]['latest_age_ms']=201.
    elif fault=='no_advance':startup['camera_samples'][1]['frame_id']=10
    elif fault=='controller':startup['controller_started']=True
    elif fault=='recorder':startup['recording_started']=True
    elif fault=='helper':startup['helper_sha256']='b'*64
    elif fault=='clock':startup['ready_monotonic_s']=float('nan')
    elif fault=='tampered_awake':Path(startup['pre_player_awake_receipt']['path']).write_text('{}')
    with pytest.raises(ValueError):display.verify_witness(startup,expected_helper_sha256='a'*64)


@pytest.mark.parametrize('record_start,input_time,passes',[
    ('2026-12-21T20:00:03+00:00',101.,True),('2026-12-21T20:00:01+00:00',101.,False),
    ('2026-12-21T20:00:03+00:00',99.,False),('2026-12-21T15:00:03',101.,True)])
def test_no_recording_or_control_inputs_are_dropped_before_sleep_marker(tmp_path,startup,record_start,input_time,passes):
    p=tmp_path/'synthetic.h5'
    with h5py.File(p,'w') as f:
        f.attrs['metadata']=json.dumps(dict(recording_start_time=record_start))
        f.create_dataset('control/e2e_inputs_ready_mono_s',data=[0.,float('nan'),input_time])
    if passes:assert display.verify_recording_start(p,startup)['status']=='PASS'
    else:
        with pytest.raises(ValueError):display.verify_recording_start(p,startup)


def test_new_prospective_ids_reuse_assets_without_mutating_old_case_bindings():
    cases=[dict(id='old_'+str(i),scene_key=scene_key(s),coverage_key=s,track='/unchanged/world.yml') for i,s in enumerate(matrix())]
    original=deepcopy(cases);rows=prospective_cases(dict(cases=cases),'fresh_20261221')
    assert len({r['id'] for r in rows})==48 and not {r['id'] for r in rows}&{r['id'] for r in cases}
    assert cases==original and [r['track'] for r in rows]==[r['track'] for r in cases]
    assert prospective_cases(dict(cases=cases))==cases
    with pytest.raises(ValueError):prospective_cases(dict(cases=cases),'../collision')
