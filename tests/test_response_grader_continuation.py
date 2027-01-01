"""Scorer correction preserves producer, original failures and complete coverage."""
from copy import deepcopy
from pathlib import Path
import json
import subprocess

import pytest

from behavior.coordination_evidence import MODEL_SOURCES, file_sha
from tools.response_grader_continuation import source_equivalence, retained_evidence
from tools.response_holdout_qualification import _source_closure
from tests.test_response_acquisition_contract import acquisition


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root, text=True).strip()


@pytest.fixture
def source_pair(tmp_path):
    old = tmp_path/'producer'; old.mkdir()
    names = set(MODEL_SOURCES) | {
        'tools/coordinated_prediction_validation.py', 'tools/response_prediction_validation.py',
        'tools/response_holdout_qualification.py', 'tools/response_mechanism_validation.py',
        'tools/response_activation_validation.py', 'tools/response_native_capture.py',
        'data/recorder.py', 'unity/AVSimulation/Assets/Scripts/Other.cs',
    }
    for name in names:
        p=old/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text('# original\n')
    git(old, 'init', '-q'); git(old, 'add', '.')
    git(old, '-c', 'user.name=C32 test', '-c', 'user.email=c32@example.invalid', 'commit', '-qm', 'original')
    before = git(old, 'rev-parse', 'HEAD')
    new = tmp_path/'grader'
    subprocess.run(['git', 'clone', '-q', str(old), str(new)], check=True)
    for name in ('coordinated_prediction_validation.py', 'response_grader_continuation.py'):
        (new/'tools'/name).write_text('# audited scorer correction\n')
    git(new, 'add', '.')
    git(new, '-c', 'user.name=C32 test', '-c', 'user.email=c32@example.invalid', 'commit', '-qm', 'scorer only')
    return old, before, new, git(new, 'rev-parse', 'HEAD'), _source_closure(old,before)


def test_complete_source_comparison_accepts_only_scorer_delta(source_pair):
    changed=source_equivalence(*source_pair)
    assert changed==['tools/coordinated_prediction_validation.py','tools/response_grader_continuation.py']


@pytest.mark.parametrize('name', ['control/acc_controller.py','data/recorder.py',
    'tools/response_mechanism_validation.py','unity/AVSimulation/Assets/Scripts/Other.cs'])
def test_producer_recorder_other_grader_and_non_model_native_drift_are_rejected(source_pair,name):
    old,before,new,_,pins=source_pair
    (new/name).write_text('# unsupported behavior/source change\n');git(new,'add','.')
    git(new,'-c','user.name=C32 test','-c','user.email=c32@example.invalid','commit','-qm','forbidden change')
    with pytest.raises(ValueError):source_equivalence(old,before,new,git(new,'rev-parse','HEAD'),pins)


@pytest.mark.parametrize('side', ['original', 'grader'])
def test_uncommitted_source_cannot_hide_behind_a_frozen_revision(source_pair,side):
    old,_,new,_,_=source_pair
    ((old if side=='original' else new)/'data/recorder.py').write_text('# uncommitted change\n')
    with pytest.raises(ValueError,match='closure changed'):source_equivalence(*source_pair)


@pytest.fixture
def retained(tmp_path,monkeypatch):
    import tools.response_holdout_qualification as collector
    def ref(p):return dict(path=str(p),sha256=file_sha(p))
    def save(p,value):
        p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value));return ref(p)
    ids=['case-'+str(i) for i in range(24)]
    entries=[];rows=[]
    for i,cid in enumerate(ids):
        folder=tmp_path/cid;raw=folder/'recordings/recording_synthetic.h5';receipt=folder/'receipt.json'
        entry=dict(id=cid,recording_directory=str(raw.parent),receipt_path=str(receipt));entries.append(entry)
        if i>=3:continue
        raw.parent.mkdir(parents=True);raw.write_bytes(b'synthetic unit bytes, no driving credit')
        save(receipt,dict(recording=ref(raw),finished_at='2026-12-27T21:40:00-05:00'))
        mechanism=folder/'grade/mechanism-assessment.json'
        save(mechanism,dict(failures=[] if i<2 else ['every_applicable_native_response_phase_not_scored']))
        assessment=folder/'grade/assessment.json'
        save(assessment,dict(id=cid,recording_sha256=file_sha(raw),status='PASS' if i<2 else 'NOT_MET',
            failures=[] if i<2 else ['mechanism'],mechanism_assessment_sha256=file_sha(mechanism)))
        rows.append(dict(id=cid,recording=ref(raw),receipt=ref(receipt),original_assessment=ref(assessment)))
    stop=tmp_path/'STOP.json'
    save(stop,dict(status='STOPPED_FOR_REVIEW',automatic_capture_retry=False,local_time='2026-12-27T21:46:12-05:00'))
    contract=dict(producer_root=str(tmp_path/'producer'),retained_cases=rows,remaining_case_ids=ids[3:],
        registration=dict(sha256='a'*64),acquisition=dict(sha256='b'*64),original_stop=ref(stop),
        created_at='2026-12-28T17:00:00-05:00')
    def acquisition_verified(cell,entry,*args,source_root=None):
        assert source_root==contract['producer_root']
        return json.loads(Path(entry['receipt_path']).read_text())
    monkeypatch.setattr(collector,'verify_acquisition',acquisition_verified)
    return contract,dict(cells=[dict(id=cid) for cid in ids]),dict(cells=entries),save


def test_original_scorer_failure_is_preserved_with_every_remaining_case(retained):
    contract,registration,acquisition,_=retained
    before=deepcopy(contract)
    retained_evidence(contract,registration,acquisition)
    assert contract==before
    original=json.loads(Path(contract['retained_cases'][2]['original_assessment']['path']).read_text())
    assert original['status']=='NOT_MET'


@pytest.mark.parametrize('fault',['drop_remaining','repeat_case','change_raw','functional_failure','different_mechanism',
    'old_remaining_capture','change_original_stop','capture_after_amendment'])
def test_no_missing_coverage_retry_relabel_or_changed_original_bytes(retained,fault):
    contract,registration,acquisition,save=retained
    row=contract['retained_cases'][2]
    if fault=='drop_remaining':contract['remaining_case_ids'].pop()
    elif fault=='repeat_case':contract['retained_cases'][2]=deepcopy(contract['retained_cases'][1])
    elif fault=='change_raw':Path(row['recording']['path']).write_bytes(b'changed')
    elif fault in ('functional_failure','different_mechanism'):
        p=Path(row['original_assessment']['path']);old=json.loads(p.read_text())
        if fault=='functional_failure':old['failures']=['physical']
        else:
            m=p.parent/'mechanism-assessment.json';save(m,dict(failures=['actual_native_bounds_exceeded']))
            old['mechanism_assessment_sha256']=file_sha(m)
        row['original_assessment']=save(p,old)
    elif fault=='old_remaining_capture':
        save(Path(acquisition['cells'][3]['receipt_path']),dict(started_at='2026-12-27T22:00:00-05:00'))
    elif fault=='change_original_stop':Path(contract['original_stop']['path']).write_text('{}')
    else:
        p=Path(row['receipt']['path']);v=json.loads(p.read_text());v['finished_at']='2026-12-28T18:00:00-05:00'
        row['receipt']=save(p,v)
    with pytest.raises(ValueError):retained_evidence(contract,registration,acquisition)


def test_cross_checkout_launch_changes_only_the_bound_producer_script_path(acquisition,tmp_path):
    from tools.response_native_capture import execution_contract,launch_command,ROOT
    registration,plan,_,_,_=acquisition
    cell=registration['cells'][0];entry=plan['cells'][0];execution=execution_contract(registration,cell)
    original=launch_command(registration,cell,entry,execution,350.)
    frozen=tmp_path/'frozen-producer'
    corrected=launch_command(registration,cell,entry,execution,350.,source_root=frozen)
    expected=list(original);expected[expected.index(str(ROOT/'start_av_stack.sh'))]=str(frozen/'start_av_stack.sh')
    assert corrected==expected
