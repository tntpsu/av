"""Prospective independent data and permission provenance cannot substitute for one another."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import h5py
import pytest

from av_stack.config import load_config
from av_stack.signal_experiment import base_identity
from behavior.coordination_evidence import (
    MODEL_SOURCES, digest, file_sha, model_config, model_identity,
    production_model_config, production_model_identity,
)
from behavior.response_policy import ORIGINAL_POLICY
from tools.response_holdout_registration import (
    REQUIRED_COVERAGE, PROBE_INPUTS, load_registration, verify_recording, verify_producer_contexts,
)
from tests.test_response_integration import settings
from tests.test_response_hypotheses import history, motion
from tests.test_coordinated_prediction_validation import recording
from tests.test_response_validation import packet

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def registered(tmp_path):
    pins = {str(ROOT / name): file_sha(ROOT / name) for name in MODEL_SOURCES}
    for name in ('response_holdout_registration.py', 'response_prediction_validation.py'):
        pins[str(ROOT / 'tools' / name)] = file_sha(ROOT / 'tools' / name)

    def save(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        ref = dict(path=str(path), sha256=file_sha(path))
        pins[str(path)] = ref['sha256']
        return ref

    cfg = load_config()
    cfg['behavior']['route_intent'] = dict(response_prediction=settings(tmp_path))
    s = cfg['behavior']['route_intent']['response_prediction']
    domain_ref = dict(path=s['domain_path'], sha256=s['domain_sha256'])
    pins[domain_ref['path']] = domain_ref['sha256']
    common_config = production_model_config(cfg)
    common = production_model_identity(cfg)
    worlds = {}
    for branch in ('open','hold','close'):
        track = tmp_path / (branch + '-track.yml')
        track.write_text('traffic_actors:\n  - lane: 2\n    speed_profile: {type: constant, speed_mps: 9.0}\n'
            '  - lane: 2\n    speed_profile: {type: constant, speed_mps: 9.0}\n    gap_response_mode: ' + branch + '\n')
        pins[str(track)] = file_sha(track)
        worlds[branch] = dict(path=str(track),sha256=file_sha(track))
    probe_files = []
    for relative in sorted(PROBE_INPUTS):
        native = ROOT / 'unity/AVSimulation' / relative
        pins[str(native)] = file_sha(native)
        probe_files.append(dict(relative_path=relative,sha256=file_sha(native)))
    probe_ref = save('probe.json', dict(schema='unity_departure_operating_parameters_v1',
        maximum_own_speed_mps=13., physics_step_s=.019999992102384567,
        source_is_editor=True, play_mode=False, drive_started=False, corrected_input_native_parse_pass=True,
        files=probe_files))
    plan = dict(schema='driver_response_holdout_registration_v1', partition='independent_holdout',
        created_at='2026-12-18T12:00:00+00:00', policy=ORIGINAL_POLICY,
        prospective_policy_sha256=digest(ORIGINAL_POLICY), production_model_configuration=common_config,
        production_model_identity=common, domain=domain_ref, native_tree='a'*40,
        native_operating_probe=probe_ref, source_sha256=pins,
        development_recording_sha256=['d'*64], development_case_ids=['old-development'], cells=[])
    for i, (regime, branch, role, family) in enumerate(sorted(REQUIRED_COVERAGE)):
        cid = 'independent-' + str(i)
        case = dict(schema='driver_response_validation_case_v1', partition='independent_holdout',
            id=cid, truth_branch=branch, signal_origin='accepted_command', track_sha256=worlds[branch]['sha256'],
            domain_sha256=s['domain_sha256'], duration_s=350.)
        permissions = {}
        pcfg = deepcopy(common_config)
        kinds = ('signal',) if family == 'keep' else ('departure', 'return') if family == 'recovery' else ('departure',)
        for kind in kinds:
            permission = dict(partition='development', case_id=cid, surface_sha256='c'*64,
                track_sha256=case['track_sha256'], domain_sha256=case['domain_sha256'])
            if kind == 'signal':
                from dataclasses import asdict
                from tests.test_signal_experiment import program
                permission.update(schema='response_keep_signal_experiment_v1',
                    scope='signal_only_no_departure_no_speed_authority', model_identity=common,
                    program=json.loads(json.dumps(asdict(program()))))
                case.update(signal_program=permission['program'])
            else:
                permission.update(model_config_sha256=common['config_sha256'],
                    model_sources_sha256=digest(common['source_sha256']), native_tree=plan['native_tree'])
                if kind == 'departure':
                    permission.update(schema='response_departure_experiment_v1',
                        scope='monitored_development_departure_no_model_authority',
                        physics_step_s=.019999992102384567, maximum_own_speed_mps=13.,
                        origin_lane=1,target_lane=2,lane_count=3,start_time_s=285.,end_time_s=305.,horizon_s=12.,
                        signal_start_time_s=60.,signal_end_time_s=330.,actor_speed_upper_mps=[15.1,15.1],
                        actor_lanes=[2,2],own_body_length_m=5.,actor_body_length_m=5.,body_width_m=2.5,
                        own_station_error_m=.1,actor_station_error_m=1.)
                else:
                    permission.update(schema='response_return_experiment_v1',
                        scope='monitored_development_purpose_withdrawal_no_model_authority',
                        departure_manifest_sha256=permissions['departure']['sha256'],request_condition='resolved_reachable')
            ref = save(cid + '-' + kind + '.json', permission)
            permissions[kind] = ref
            case[kind + '_experiment_sha256'] = ref['sha256']
            pcfg['response_' + kind + '_experiment_sha256'] = ref['sha256']
        case_ref = save(cid + '-case.json', case)
        plan['cells'].append(dict(id=cid, regime=regime, truth_branch=branch,
            initial_relative_role=role, family=family, validation_case=case_ref,
            model_configuration=pcfg, producer_model_identity=dict(common, config_sha256=digest(pcfg)),
            permissions=permissions,world=worlds[branch]))
    path = tmp_path / 'registration.json'
    path.write_text(json.dumps(plan))
    return path, plan, cfg, save


def load(path, plan):
    path.write_text(json.dumps(plan))
    return load_registration(path, file_sha(path))


def actual_config(plan, cfg, cell):
    cfg = deepcopy(cfg)
    s = cfg['behavior']['route_intent']['response_prediction']
    for kind, ref in cell['permissions'].items():
        s[kind + '_experiment_path'] = ref['path']
        s[kind + '_experiment_sha256'] = ref['sha256']
    return cfg


def test_complete_registration_binds_separate_permission_and_data_partitions(registered):
    path, plan, cfg, _ = registered
    assert load(path, plan) == plan
    cell = plan['cells'][0]
    case = json.loads(Path(cell['validation_case']['path']).read_text())
    metadata = dict(recording_provenance=dict(recorded_at_utc='2026-12-18T13:00:00Z', duration_target_s=350.))
    result = verify_recording(plan, file_sha(path), case, cell['validation_case']['sha256'],
        actual_config(plan, cfg, cell), 'f'*64, metadata)
    assert result['registered_cell'] == cell
    assert result['production_model_identity'] == production_model_identity(cfg)
    for ref in cell['permissions'].values():
        assert json.loads(Path(ref['path']).read_text())['partition'] == 'development'


def test_all_twelve_registered_extra_keep_drives_preserve_required_coverage(registered):
    path, plan, _, save = registered
    for old in list(plan['cells']):
        if old['family'] != 'keep':
            continue
        cell = deepcopy(old); cell['id'] += '-coupled'
        case = json.loads(Path(old['validation_case']['path']).read_text())
        case['id'] = cell['id']
        permission = json.loads(Path(old['permissions']['signal']['path']).read_text())
        permission['case_id'] = cell['id']
        ref = save(cell['id'] + '-permission.json', permission)
        cell['permissions']['signal'] = ref
        case['signal_experiment_sha256'] = ref['sha256']
        cell['validation_case'] = save(cell['id'] + '-case.json', case)
        cell['model_configuration']['response_signal_experiment_sha256'] = ref['sha256']
        cell['producer_model_identity']['config_sha256'] = digest(cell['model_configuration'])
        plan['cells'].append(cell)
    assert len(load(path, plan)['cells']) == 48
    # Extras cannot replace one required departure/recovery key.
    plan['cells'] = [c for c in plan['cells'] if c['id'] != 'independent-0']
    with pytest.raises(ValueError, match='36'):
        load(path, plan)


@pytest.mark.parametrize('fault', ['pin', 'source', 'widen', 'missing', 'extra_replaces_missing',
    'duplicate_id', 'boolean_role', 'development_id', 'empty_ledger', 'duplicate_ledger',
    'old_native_limit', 'native_source', 'native_step', 'case_hash', 'case_partition',
    'native_probe_origin', 'case_world', 'case_permission', 'permission_partition',
    'permission_scope', 'permission_model', 'permission_parent', 'common_model', 'producer_model'])
def test_bad_registration_rejects_before_any_recording_is_opened(registered, fault):
    path, plan, _, save = registered
    cell = next(c for c in plan['cells'] if c['family'] == 'recovery')
    if fault == 'pin':
        with pytest.raises(ValueError): load_registration(path, '0'*64)
        return
    if fault == 'source': plan['source_sha256'][str(ROOT / MODEL_SOURCES[0])] = '0'*64
    elif fault == 'widen': plan['policy'] = dict(ORIGINAL_POLICY, actor_speed_mps=.3)
    elif fault == 'missing': plan['cells'].pop()
    elif fault == 'extra_replaces_missing': plan['cells'][0] = deepcopy(plan['cells'][1]); plan['cells'][0]['id'] = 'replacement'
    elif fault == 'duplicate_id': plan['cells'][0]['id'] = plan['cells'][1]['id']
    elif fault == 'boolean_role': cell['initial_relative_role'] = True
    elif fault == 'development_id': plan['development_case_ids'] = [cell['id']]
    elif fault == 'empty_ledger': plan['development_recording_sha256'] = []
    elif fault == 'duplicate_ledger': plan['development_recording_sha256'] *= 2
    elif fault.startswith('native_') or fault == 'old_native_limit':
        if fault == 'native_probe_origin':
            value = json.loads(Path(cell['validation_case']['path']).read_text()); value['signal_origin'] = 'native_probe'
            cell['validation_case'] = save('bad-case.json', value)
        else:
            probe = json.loads(Path(plan['native_operating_probe']['path']).read_text())
            if fault == 'old_native_limit': probe['maximum_own_speed_mps'] = 10.
            elif fault == 'native_source': probe['files'][0]['sha256'] = '0'*64
            else: probe['physics_step_s'] = .02
            plan['native_operating_probe'] = save('bad-probe.json', probe)
    elif fault.startswith('case_'):
        if fault == 'case_hash': cell['validation_case']['sha256'] = '0'*64
        else:
            case = json.loads(Path(cell['validation_case']['path']).read_text())
            field = {'case_partition':'partition', 'case_world':'track_sha256', 'case_permission':'departure_experiment_sha256'}[fault]
            case[field] = 'development' if fault == 'case_partition' else '0'*64
            cell['validation_case'] = save('bad-case.json', case)
    elif fault.startswith('permission_'):
        kind = 'return' if fault == 'permission_parent' else 'departure'
        value = json.loads(Path(cell['permissions'][kind]['path']).read_text())
        field = {'permission_partition':'partition', 'permission_scope':'scope',
                 'permission_model':'model_config_sha256', 'permission_parent':'departure_manifest_sha256'}[fault]
        value[field] = 'independent_holdout' if fault == 'permission_partition' else '0'*64
        ref = save('bad-permission.json', value); cell['permissions'][kind] = ref
        case = json.loads(Path(cell['validation_case']['path']).read_text())
        case[kind + '_experiment_sha256'] = ref['sha256']
        cell['validation_case'] = save('bad-case.json', case)
        cell['model_configuration']['response_' + kind + '_experiment_sha256'] = ref['sha256']
        cell['producer_model_identity']['config_sha256'] = digest(cell['model_configuration'])
    elif fault == 'common_model': plan['production_model_identity']['config_sha256'] = '0'*64
    else: cell['producer_model_identity']['config_sha256'] = '0'*64
    with pytest.raises(ValueError): load(path, plan)


@pytest.mark.parametrize('fault', ['old_raw', 'old_time', 'same_time', 'naive_time', 'missing_time',
    'duration', 'config', 'permission_path', 'case', 'enabled'])
def test_actual_recording_binding_rejects_reuse_and_drift(registered, fault):
    path, plan, cfg, _ = registered
    cell = plan['cells'][0]; case = json.loads(Path(cell['validation_case']['path']).read_text())
    cfg = actual_config(plan, cfg, cell); recording_sha = 'f'*64
    metadata = dict(recording_provenance=dict(recorded_at_utc='2026-12-18T13:00:00Z', duration_target_s=350.))
    p = metadata['recording_provenance']; s = cfg['behavior']['route_intent']['response_prediction']
    if fault == 'old_raw': recording_sha = 'd'*64
    elif fault == 'old_time': p['recorded_at_utc'] = '2026-12-17T13:00:00Z'
    elif fault == 'same_time': p['recorded_at_utc'] = plan['created_at']
    elif fault == 'naive_time': p['recorded_at_utc'] = '2026-12-18T13:00:00'
    elif fault == 'missing_time': p.pop('recorded_at_utc')
    elif fault == 'duration': p['duration_target_s'] = 0.
    elif fault == 'config': cfg['control']['mode'] = 'changed'
    elif fault == 'permission_path': s[next(k for k in s if k.endswith('_experiment_path'))] = '/foreign/input.json'
    elif fault == 'case': case['id'] = 'unregistered'
    else: s['mode'] = 'enabled'
    with pytest.raises(ValueError): verify_recording(plan, file_sha(path), case,
        cell['validation_case']['sha256'], cfg, recording_sha, metadata)


@pytest.mark.parametrize('fault', [None, 'missing', 'identity', 'configuration', 'no_context'])
def test_every_producer_context_is_checked_without_normalizing_away_case_provenance(registered, fault):
    _, plan, _, _ = registered; cell = plan['cells'][0]
    report = dict(missing_model_context_forecasts=0, producer_model_contexts=[dict(
        identity=deepcopy(cell['producer_model_identity']), configuration=deepcopy(cell['model_configuration']))])
    if fault == 'missing': report['missing_model_context_forecasts'] = 1
    elif fault == 'identity': report['producer_model_contexts'][0]['identity']['config_sha256'] = '0'*64
    elif fault == 'configuration': report['producer_model_contexts'][0]['configuration']['control']['mode'] = 'foreign'
    elif fault == 'no_context': report['producer_model_contexts'] = []
    if fault is None: verify_producer_contexts(report, cell)
    else:
        with pytest.raises(ValueError): verify_producer_contexts(report, cell)


def test_permission_metadata_normalization_preserves_all_complete_numerical_forecasts(registered):
    from behavior.response_hypotheses import forecast_all_modes
    _, plan, cfg, _ = registered; other = deepcopy(cfg)
    s = other['behavior']['route_intent']['response_prediction']
    for kind in ('signal', 'preparation', 'departure', 'return'):
        s[kind + '_experiment_path'] = '/registered/' + kind + '.json'
        s[kind + '_experiment_sha256'] = digest(kind)
    before = deepcopy(other)
    assert production_model_identity(cfg) == base_identity(other) == production_model_identity(model_config(other))
    assert model_identity(cfg) != model_identity(other)
    assert other == before
    from av_stack.response_prediction import calculate_response_snapshot
    from tests.test_response_integration import job
    outputs = []
    for config in (cfg, other):
        current = job()
        current.update(response_signal_policy='path_completion', role='executed_commit',
            model_configuration=model_config(config), model_identity=model_identity(config), observation_period_s=.5)
        outputs.append(calculate_response_snapshot(current))
    assert outputs[0]['model_configuration'] != outputs[1]['model_configuration']
    assert outputs[0]['model_identity'] != outputs[1]['model_identity']
    assert outputs[0]['forecasts'] == outputs[1]['forecasts']
    assert set(outputs[0]['forecasts']) == {'open','hold','close'}
    assert all(len(p['trace']) == 241 for p in outputs[0]['forecasts'].values())


@pytest.mark.parametrize('field', ['control', 'acc', 'trajectory', 'safety', 'lane_change', 'response_domain_sha256'])
def test_real_production_configuration_changes_are_never_normalized_away(registered, field):
    _, _, cfg, _ = registered; changed = production_model_config(cfg)
    if field == 'response_domain_sha256': changed[field] = '0'*64
    else: changed[field]['qualification_test_change'] = 1
    assert production_model_identity(changed) != production_model_identity(cfg)


def test_current_source_changes_are_never_normalized_away(registered, tmp_path):
    _, _, cfg, _ = registered
    copy_root = tmp_path / 'changed-source'
    for name in MODEL_SOURCES:
        destination = copy_root / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(ROOT / name)
    source = copy_root / 'behavior/response_hypotheses.py'
    source.unlink()
    source.write_bytes((ROOT / 'behavior/response_hypotheses.py').read_bytes() + b'\n# changed producer\n')
    assert production_model_identity(cfg, copy_root) != production_model_identity(cfg)


def test_independent_label_without_registration_is_rejected_before_opening_data(tmp_path):
    from tools.response_prediction_validation import analyze
    case = tmp_path / 'case.json'
    value = dict(schema='driver_response_validation_case_v1', partition='independent_holdout',
        id='not-registered', truth_branch='open', signal_origin='accepted_command')
    case.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='registration'):
        analyze(tmp_path/'does-not-exist.h5', tmp_path/'out', case, case_sha256=file_sha(case))


@pytest.mark.parametrize('fault', [None, 'producer', 'missing_producer', 'old_recording', 'unregistered_world'])
@pytest.mark.parametrize('source_root', [None, ROOT])
def test_public_hdf_analysis_uses_registration_and_preserves_actual_permission_scope(registered, tmp_path, fault, source_root):
    """Small analyzer fixture; it supplies no native or whole-drive qualification."""
    from tools.response_prediction_validation import analyze
    path, plan, cfg, _ = registered
    cell = next(c for c in plan['cells'] if c['family']=='keep' and c['truth_branch']=='open')
    cfg = actual_config(plan,cfg,cell)
    cfg['track'] = dict(connected_source_yaml=Path(cell['world']['path']).read_text())
    if fault=='unregistered_world': cfg['track']['connected_source_yaml'] += '\n# foreign world\n'
    p = packet()
    permission = json.loads(Path(cell['permissions']['signal']['path']).read_text())
    p.update(model_configuration=cell['model_configuration'], model_identity=deepcopy(cell['producer_model_identity']),
        response_signal_experiment_sha256=cell['permissions']['signal']['sha256'],
        response_signal_policy='keep_signal_program', response_signal_program=permission['program'])
    if fault=='producer': p['model_identity']['config_sha256'] = '0'*64
    elif fault=='missing_producer': p.pop('model_identity')
    for branch in p['forecasts'].values():
        for point in branch['trace']:
            point.update(throttle=.1,brake=0.)
            point['actors'].append(dict(id='traffic/1',station_m=300.+9.*point['time_s'],speed_mps=9.))
    raw = tmp_path/'source.h5'; recording(raw,'executed_keep')
    with h5py.File(raw,'r+') as f:
        rows = [json.loads(x) for x in f['control/route_intent_json'][:]]
        rows[0]['coordination_prediction'] = p
        f['control/route_intent_json'][:] = [json.dumps(x) for x in rows]
        f['meta/runtime_config_json'] = [json.dumps(cfg)]
        f['meta/source_config_json'] = [json.dumps(cfg)]
        for name, values in [('traffic_actor_station_m',[[150.+7.*t,300.+9.*t] for t in (0.,.1,.2)]),
                             ('traffic_actor_speed_mps',[[7.,9.]]*3)]:
            del f['vehicle/'+name]; f['vehicle/'+name] = values
        f['vehicle/traffic_driver_response_audit_json'] = [json.dumps(dict(modes=[0,1],actorIds=[0,1]))]*3
        f['control/throttle'] = [.1]*3; f['control/brake'] = [0.]*3
        f.attrs['metadata'] = json.dumps(dict(recording_provenance=dict(
            recorded_at_utc='2026-12-17T12:00:00Z' if fault=='old_recording' else '2026-12-18T13:00:00Z',
            duration_target_s=350.)))
    before = file_sha(raw)
    kw = dict(case_sha256=cell['validation_case']['sha256'],registration_path=path,registration_sha256=file_sha(path),
        registration_source_root=source_root)
    if fault is not None:
        with pytest.raises(ValueError): analyze(raw,tmp_path/'out',cell['validation_case']['path'],**kw)
    else:
        result = analyze(raw,tmp_path/'out',cell['validation_case']['path'],**kw)
        assert result['status']=='PASS' and result['scored_future_points']==2
        assert result['independent_registration']['registered_cell']['id']==cell['id']
        assert result['command_authority'] is False and result['qualified_for_admission'] is False
        if source_root is not None:
            assert result['offline_revalidation'] == dict(frozen_registration_source_root=str(ROOT), qualification_issued=False)
        else:
            assert 'offline_revalidation' not in result
        assert permission['partition']=='development'
    assert file_sha(raw)==before


def test_development_case_cannot_consume_holdout_registration(registered, tmp_path):
    from tools.response_prediction_validation import analyze
    path, _, _, _ = registered
    case = tmp_path/'development.json'
    case.write_text(json.dumps(dict(schema='driver_response_validation_case_v1',partition='development',
        id='development',truth_branch='open',signal_origin='accepted_command')))
    with pytest.raises(ValueError,match='relabeled'):
        analyze(tmp_path/'absent.h5',tmp_path/'out',case,case_sha256=file_sha(case),
            registration_path=path,registration_sha256=file_sha(path))
