"""Actual permission/config loading and original native-output negatives."""
from copy import deepcopy
from pathlib import Path
import gzip,json
import pytest

from tools import response_independent_inputs as inputs
from tools.response_native_input_probe import sha,verify_probe
from tools.response_independent_scenes import matrix,scene_key
from tests.test_response_design_inputs import physical_worlds
from behavior.response_operating_profile import DISPLAY_ON_NAME


@pytest.fixture
def native_probe(tmp_path):
    fixture=json.loads(gzip.decompress((Path(__file__).parent/'fixtures/response_independent_native_probe.json.gz').read_bytes()))
    report=fixture['native_report'];worlds={}
    for key,text in fixture['worlds'].items():
        p=tmp_path/(key+'.yml');p.write_text(text)
        worlds[key]=dict(assets=dict(track=str(p),track_sha256=sha(p)))
        next(r for r in report['worlds'] if r['scene_key']==key)['track']=str(p)
    return dict(status='WORLD_ASSETS_ONLY',case_count=48,worlds=worlds),report


def test_original_native_parser_and_all_mechanisms_pass_without_driving_credit(native_probe):
    manifest,report=native_probe
    result=verify_probe(manifest,report)
    assert result['worlds_checked']==24 and result['native_mechanisms_checked']==6
    assert result['drive_started'] is False and result['qualification_issued'] is False


@pytest.mark.parametrize('mutation',[
    lambda m,r:r['worlds'].pop(),
    lambda m,r:r['worlds'][0].update(native_path_length_m=7999.),
    lambda m,r:r['worlds'][0].update(native_path_length_m=float('nan')),
    lambda m,r:r['worlds'][0]['parsed_config'].update(lanes=2),
    lambda m,r:r['worlds'][0]['parsed_config']['trafficActors'].pop(),
    lambda m,r:r['worlds'][0]['parsed_config']['trafficActors'][20].update(speedMps=10.),
    lambda m,r:r['worlds'][0]['speed_limit_samples'].pop(),
    lambda m,r:r['worlds'][0]['speed_limit_samples'][0].update(speed_limit_mps=13.),
    lambda m,r:r['responses'][0].update(speed_change_8s=0.),
    lambda m,r:r['responses'][0].update(final_phase=3),
    lambda m,r:r['responses'][0].update(maximum_absolute_offset_mps=1.6),
    lambda m,r:r['responses'][0].update(speed_change_8s=float('nan')),
    lambda m,r:r.update(drive_started=True),
    lambda m,r:r.update(qualification_issued=True),
    lambda m,r:m.update(case_count=47),
])
def test_native_input_or_response_or_authority_drift_is_rejected(native_probe,mutation):
    manifest,report=native_probe;mutation(manifest,report)
    with pytest.raises(ValueError):verify_probe(manifest,report)


@pytest.mark.parametrize('spec,profile',[(s,None) for s in matrix()]+[(s,DISPLAY_ON_NAME) for s in matrix() if s['regime']=='awake'])
def test_registered_independent_cases_load_real_permissions_without_model_authority(tmp_path,physical_worlds,spec,profile):
    from av_stack.config import load_config
    from av_stack.exit_route import ExitRouteRuntime
    from behavior.coordination_evidence import production_model_config,production_model_identity
    _,worlds,domain,scope=physical_worlds
    kind='ahead_departure' if spec['initial_relative_role']==1 else 'behind_recovery'
    # All48 permission/config contracts use real exported physical assets; the
    # separate world-authoring/native tests exercise each corresponding world.
    cfg=load_config();cfg['behavior']['route_intent']=dict(response_prediction=dict(mode='shadow',domain_path=domain['path'],domain_sha256=domain['sha256']))
    common_cfg=production_model_config(cfg);common=production_model_identity(cfg)
    checkpoint=tmp_path/'never-executed';checkpoint.write_text('synthetic checkpoint; never loaded')
    cid='synthetic_'+spec['regime']+'_'+scene_key(spec);pins={}
    cell,actual_cfg=inputs.assemble_independent_case(tmp_path/'case',cid,spec['regime'],spec,worlds[kind]['assets'],
        domain,scope,common,common_cfg,'a'*40,pins,dict(path=str(checkpoint),sha256=sha(checkpoint)),4*1024**3,operating_profile=profile)
    runtime=ExitRouteRuntime(actual_cfg,cell['world']['path'])
    try:
        rt=runtime.coordination_runtime
        assert rt.qualification is None and runtime.cfg['requested'] is False
        assert rt.settings.get('operating_profile')==profile
        assert rt.activation_experiment.value['initial_relative_role']==spec['initial_relative_role']
        assert (rt.return_experiment is not None)==(spec['family']=='recovery')
        assert cell['collection']['coupled']==spec['coupled']
        case=json.loads(Path(cell['validation_case']['path']).read_bytes())
        assert case['native_recording_writer']=='single_owner_hdf5_v1'
        assert case['partition']=='independent_holdout' and case['duration_s']==350.
        for permission in cell['permissions'].values():
            value=json.loads(Path(permission['path']).read_bytes())
            assert value['partition']=='development' and value['case_id']==cid
        assert all(sha(p)==h for p,h in pins.items())
    finally:runtime.close()


def test_profile_selection_preserves_every_awake_world_and_fresh_disjoint_case_id():
    rows=[dict(id='old_'+s['regime']+'_'+scene_key(s),coverage_key=s,scene_key=scene_key(s)) for s in matrix()]
    manifest=dict(cases=rows)
    original=deepcopy(manifest)
    selected=inputs.prospective_cases(manifest,'fresh_awake',operating_profile=DISPLAY_ON_NAME)
    assert len(selected)==24 and manifest==original
    assert {c['scene_key'] for c in selected}=={c['scene_key'] for c in rows}
    assert all(c['coverage_key']['regime']=='awake' and c['id'].startswith('fresh_awake_awake_') for c in selected)
    assert not {c['id'] for c in rows}&{c['id'] for c in selected}
    assert len(inputs.prospective_cases(manifest))==48
    with pytest.raises(ValueError):inputs.prospective_cases(manifest,operating_profile='unrestricted')


def test_independent_draft_is_rejected_by_original_registration_reader(tmp_path):
    from tools.response_holdout_registration import load_registration
    p=tmp_path/'draft.json';p.write_text(json.dumps(dict(schema=inputs.DRAFT_SCHEMA,partition='independent_holdout')))
    with pytest.raises(ValueError):load_registration(p,sha(p))


def test_freeze_never_overwrites_existing_evidence(tmp_path):
    plan=tmp_path/'plan.json';plan.write_text('original')
    with pytest.raises(ValueError,match='Preserve original'):
        inputs.freeze_draft('/absent','/absent',plan,tmp_path/'acquisition.json','/Volumes/KINGSTON/AV/captures/never')
    assert plan.read_text()=='original'


@pytest.mark.parametrize('failure',['activation','mechanism','clearance','coupling','collision','estop','window'])
def test_nominal_feasibility_cannot_hide_missing_opportunities(failure):
    from tools.response_independent_feasibility import assess_result
    r=dict(activation_time_s=70.,observed_component_roles=[-1],responder_speed_change_8s=-1.,
        clearance_samples=[dict(separated=True,time_s=285.+i*.1) for i in range(201)],
        coupled_component_exercised=True,estop_control_frames=0,minimum_actual_body_gap_m=10.)
    if failure=='activation':r['activation_time_s']=None
    elif failure=='mechanism':r['responder_speed_change_8s']=0.
    elif failure=='clearance':
        for s in r['clearance_samples']:s['separated']=False
    elif failure=='coupling':r['coupled_component_exercised']=False
    elif failure=='collision':r['minimum_actual_body_gap_m']=0.
    elif failure=='estop':r['estop_control_frames']=1
    elif failure=='window':r['clearance_samples'].pop()
    assert assess_result(r,family='departure',coupled=True,mode='open',role=-1)['status']=='NOT_MET'
