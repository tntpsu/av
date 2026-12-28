"""A scorer correction must not conceal runtime drift or overwrite evidence."""
from pathlib import Path
import hashlib
import pytest
from tools.response_off_startup_revalidation import (
    assert_analysis_paths,assert_scorer_scope,read_ref,revalidate,verify_analysis,
)

ORIGINAL=b'import json\n\ndef assess_off_control(f,domain,lanes,scope,*,native_truth=None):\n    return "original"\n\ndef grade_off_control(x):\n    return "physical-original"\n'


def test_only_the_source_audit_body_can_change():
    assert_scorer_scope(ORIGINAL,ORIGINAL.replace(b'return "original"',b'return "corrected-initialization"'))


@pytest.mark.parametrize('fault',['physical','capture_import','new_function','signature','missing_audit','duplicate_audit'])
def test_scorer_boundary_refuses_other_acceptance_or_global_changes(fault):
    current=ORIGINAL.replace(b'return "original"',b'return "corrected-initialization"')
    if fault=='physical':current=current.replace(b'physical-original',b'weakened')
    elif fault=='capture_import':current=current.replace(b'import json',b'import os')
    elif fault=='new_function':current+=b'\ndef unexpected():\n    return True\n'
    elif fault=='signature':current=current.replace(b'native_truth=None',b'native_truth=True')
    elif fault=='missing_audit':current=current.replace(b'def assess_off_control',b'def other')
    else:current+=b'\ndef assess_off_control(f):\n    return True\n'
    with pytest.raises(ValueError):assert_scorer_scope(ORIGINAL,current)


def test_declared_analysis_changes_leave_runtime_and_case_inputs_outside_scope():
    assert_analysis_paths(['tools/response_selective_design.py','tools/response_off_startup_revalidation.py',
        'tests/test_off_native_initialization.py','docs/agent/current_state.md',
        'data/reports/o4_response_holdout_c31_2026_12_18/off-native-startup/original.json.gz'])


@pytest.mark.parametrize('name',['av_stack/response_prediction.py','behavior/response_hypotheses.py',
    'unity/AVSimulation/Assets/Scripts/CarController.cs','config/av_stack_config.yaml',
    'tools/exit_traffic.py','tests/fixtures/scoring_baselines.json','driver_response_contract.py'])
def test_no_changed_runtime_native_physical_grader_or_baseline_can_reuse_the_drive(name):
    with pytest.raises(ValueError):assert_analysis_paths(['tools/response_selective_design.py',name])


def test_current_report_labels_cannot_replace_exact_original_bytes(tmp_path):
    p=tmp_path/'original.json';p.write_text('{"status":"NOT_MET"}\n')
    ref=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    assert read_ref(ref)==p.read_bytes()
    p.write_text('{"status":"PASS"}\n')
    with pytest.raises(ValueError):read_ref(ref)
    with pytest.raises(ValueError):read_ref(dict(path='relative.json',sha256=ref['sha256']))


def test_revalidation_never_overwrites_an_original_or_existing_output(tmp_path):
    out=tmp_path/'retained';out.mkdir();p=out/'original.txt';p.write_text('unchanged failed evidence')
    with pytest.raises(ValueError,match='must be new'):
        revalidate('/absent/manifest.json','a'*64,'absent',dict(path='/absent/report.json',sha256='b'*64),out)
    assert list(out.iterdir())==[p] and p.read_text()=='unchanged failed evidence'
    with pytest.raises(ValueError,match='manifest'):verify_analysis({'schema':'implicit-rescore'})
