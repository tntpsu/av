"""Actual config assembly and evidence-parser contracts; no simulator launch."""
from copy import deepcopy
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import sys

import pytest

from av_stack.config import load_config
from av_stack.exit_route import ExitRouteRuntime
from behavior.coordination_evidence import production_model_config,production_model_identity,file_sha
from tools import response_design_inputs as inputs
from tools.response_design_scenes import export_design_worlds
from tools.response_holdout_registration import SELECTIVE_DESIGN_SPECS
from behavior.response_operating_profile import DISPLAY_ON_NAME

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def physical_worlds(tmp_path_factory):
    from behavior.driver_response_model import ResponseBounds
    from behavior.response_hypotheses import ResponseDomain
    from av_stack.departure_experiment import idm_speed_ceiling
    from control.acc_controller import ACCParams
    domain=ResponseDomain('traffic/20',tuple(('traffic/'+str(i),9.) for i in range(24)),ResponseBounds(1.5,.75,1.,2.,75.),1.1,.2)
    cfg=load_config();idm=ACCParams.from_config(cfg['acc']);step=.019999992102384567
    scope=dict(physics_step_s=step,maximum_own_speed_mps=13.,actor_lanes=[i//8 for i in range(24)],
        actor_speed_upper_mps=[idm_speed_ceiling(9.,1.5,idm.max_accel_mps2,step)]*24,own_body_length_m=5.,
        actor_body_length_m=5.,body_width_m=2.5,own_station_error_m=.1,actor_station_error_m=1.,
        actor_idm_max_accel_mps2=[idm.max_accel_mps2]*24,idm_comfortable_decel_mps2=idm.comfortable_decel_mps2,
        idm_min_gap_m=idm.min_gap_m,idm_time_headway_s=idm.time_headway_s)
    folder=tmp_path_factory.mktemp('actual-source-world-export')
    worlds=export_design_worlds(ROOT/'tests/fixtures/response_signal_keep.yml',
        ROOT/'tests/fixtures/o4_junction_mounted_surface_spec.yml',folder/'worlds',domain,scope)
    domain_path=folder/'domain.json';domain_path.write_text(json.dumps(dict(schema='driver_response_domain_v1',
        **asdict(domain),actor_lanes=scope['actor_lanes'])))
    return folder,worlds,dict(path=str(domain_path),sha256=file_sha(domain_path)),scope


@pytest.mark.parametrize('kind,regime,profile',[(k,r,None) for k in SELECTIVE_DESIGN_SPECS for r in ('awake','asleep')]+[(k,'awake',DISPLAY_ON_NAME) for k in SELECTIVE_DESIGN_SPECS])
def test_assembled_case_loads_real_world_and_owners_without_qualification(tmp_path,physical_worlds,kind,regime,profile):
    _,worlds,domain,scope=physical_worlds
    cfg=load_config();cfg['behavior']['route_intent']=dict(response_prediction=dict(mode='shadow',domain_path=domain['path'],domain_sha256=domain['sha256']))
    common_cfg=production_model_config(cfg);common=production_model_identity(cfg)
    checkpoint=tmp_path/'synthetic-checkpoint.bin';checkpoint.write_bytes(b'Never loaded or executed')
    pins={};cell,cfg=inputs.assemble_case(tmp_path/'case','synthetic_'+regime+'_'+kind,regime,kind,
        worlds[kind]['assets'],domain,scope,common,common_cfg,'a'*40,pins,
        dict(path=str(checkpoint),sha256=file_sha(checkpoint)),6*1024**3,operating_profile=profile)
    assert cfg['behavior']['route_intent']['response_prediction'].get('operating_profile')==profile
    actual=ExitRouteRuntime(cfg,cell['world']['path'])
    try:
        assert actual.cfg['requested'] is False and actual.cfg['yield_behind'] is False
        if kind=='off_no_request':
            assert cell['permissions']=={} and actual.coordination_runtime is None
            assert 'response_domain_sha256' not in cell['model_configuration']
        else:
            rt=actual.coordination_runtime
            assert rt.qualification is None and rt.activation_experiment is not None and rt.departure_experiment is not None
            assert rt.activation_experiment.value['initial_relative_role']==cell['initial_relative_role']
            assert (rt.return_experiment is not None)==(kind=='behind_recovery')
            assert rt.model_identity==cell['producer_model_identity']
        case=json.loads(Path(cell['validation_case']['path']).read_bytes())
        assert case['native_recording_writer']=='single_owner_hdf5_v1'
        if kind=='behind_recovery':
            assert case['return_source_policy']=='independently_verified_external_purpose_v1'
        else:
            assert 'return_source_policy' not in case
        assert cell['validation_case']['sha256']==file_sha(cell['validation_case']['path'])
        assert all(file_sha(p)==h for p,h in pins.items())
    finally:actual.close()


def test_case_assembly_cannot_silently_change_common_controller_configuration(tmp_path,physical_worlds):
    _,worlds,domain,scope=physical_worlds
    cfg=load_config();cfg['behavior']['route_intent']=dict(response_prediction=dict(mode='shadow',domain_path=domain['path'],domain_sha256=domain['sha256']))
    common_cfg=production_model_config(cfg);common=production_model_identity(cfg)
    changed=deepcopy(common_cfg);changed['acc']['idm_max_accel_mps2']=99.
    checkpoint=tmp_path/'never-used';checkpoint.write_text('synthetic')
    with pytest.raises(ValueError,match='changed frozen numerical configuration'):
        inputs.assemble_case(tmp_path/'case','synthetic_changed','awake','ahead_departure',worlds['ahead_departure']['assets'],
            domain,scope,common,changed,'a'*40,{},dict(path=str(checkpoint),sha256=file_sha(checkpoint)),6*1024**3)


@pytest.mark.parametrize('text,expected',[
    ('9030 passed, 16 skipped, 8 xfailed in 327.0s\n',dict(passed=9030,failed=0,errors=0,skipped=16,xfailed=8,xpassed=0)),
    ('4 passed, 9000 deselected, 1 xpassed in 2.0s\n',dict(passed=4,failed=0,errors=0,skipped=0,xfailed=0,xpassed=1)),
    ('1 error, 5 passed in 2.0s\n',dict(passed=5,failed=0,errors=1,skipped=0,xfailed=0,xpassed=0)),
    ('1 failed, 5 passed in 2.0s\n',dict(passed=5,failed=1,errors=0,skipped=0,xfailed=0,xpassed=0)),
])
@pytest.mark.parametrize('compressed',[False,True])
def test_original_terminal_test_summary_is_parsed_without_losing_failures(tmp_path,text,expected,compressed):
    path=tmp_path/('original.log.gz' if compressed else 'original.log')
    path.write_bytes(gzip.compress(text.encode()) if compressed else text.encode())
    assert inputs.pytest_summary(path)==expected


def test_annotation_pass_without_original_terminal_check_summary_is_rejected(tmp_path):
    path=tmp_path/'claimed-pass.json';path.write_text('{"status":"PASS"}\n')
    with pytest.raises(ValueError,match='terminal pytest summary absent'):inputs.pytest_summary(path)


def test_draft_schema_cannot_be_used_as_qualified_design_registration(tmp_path):
    from tools.response_holdout_registration import load_design_registration,load_registration
    path=tmp_path/'draft.json';path.write_text(json.dumps(dict(schema=inputs.DRAFT_SCHEMA,partition='development')))
    for reader in (load_design_registration,load_registration):
        with pytest.raises(ValueError):reader(path,file_sha(path))


def test_original_evidence_ref_cannot_be_replaced_after_checking(tmp_path):
    path=tmp_path/'original.log';path.write_text('83 passed in 1.0s\n');ref=dict(path=str(path),sha256=file_sha(path))
    assert inputs.read_ref(ref)==path.read_bytes()
    path.write_text('changed original log')
    with pytest.raises(ValueError,match='evidence changed'):inputs.read_ref(ref)


def test_readiness_never_substitutes_hosted_linux_checks_for_required_mac_checks(monkeypatch):
    monkeypatch.setattr(sys,'platform','linux')
    with pytest.raises(ValueError,match='Original Mac checks'):
        inputs.verify_readiness({},dict(cells=[dict(collection=dict(source_revision='a'*40))]))


def test_freeze_refuses_existing_outputs_before_touching_any_draft(tmp_path):
    plan=tmp_path/'preserved.json';plan.write_text('original assessment')
    with pytest.raises(ValueError,match='outputs must be new'):
        inputs.freeze_draft('/absent/draft.json','/absent/checks.json',plan,tmp_path/'acquisition.json','/Volumes/KINGSTON/AV/captures/unrun')
    assert plan.read_text()=='original assessment'
