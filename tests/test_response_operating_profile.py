"""Scoped synthetic evidence exercises readers; it supplies no driving credit."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from behavior.coordination_evidence import digest, file_sha
from behavior.response_evidence import verify_qualification
from behavior.response_native_qualification import NativeQualification
from behavior.response_operating_profile import (
    DISPLAY_ON_NAME, DISPLAY_ON_PROFILE, QUALIFICATION_SCHEMA, REGISTRATION_SCHEMA,
    DESIGN_SCHEMA, profile_fields, registered_profile, required_core, required_coupled,
)
from tools.response_holdout_registration import load_registration, load_design_registration
from tests.test_response_holdout_registration import registered
from tests.test_response_native_qualification import qualified, native_packet
from tests.test_response_selective_design import selective, holdout_registered


@pytest.fixture
def scoped(qualified, registered):
    packet, cfg, domain, lanes = qualified
    path, registration, _, save = registered
    registration.update(schema=REGISTRATION_SCHEMA, **profile_fields())
    registration['cells'] = [c for c in registration['cells'] if c['regime'] == 'awake']
    packet['cells'] = [c for c in packet['cells'] if c['regime'] == 'awake']
    for c in registration['cells']: c['collection'] = dict(coupled=False)
    for c in packet['cells']:
        c['coupled'] = False
        c['operating_assessment_sha256'] = digest('operating-' + c['id'])
    for original in list(registration['cells']):
        if original['family'] != 'keep': continue
        extra = deepcopy(original); extra['id'] += '-coupled'
        extra['collection']['coupled'] = True
        case = json.loads(Path(original['validation_case']['path']).read_text())
        case['id'] = extra['id']
        permission = json.loads(Path(original['permissions']['signal']['path']).read_text())
        permission['case_id'] = extra['id']
        ref = save(extra['id'] + '-permission.json', permission)
        extra['permissions']['signal'] = ref
        case['signal_experiment_sha256'] = ref['sha256']
        extra['validation_case'] = save(extra['id'] + '-case.json', case)
        extra['model_configuration']['response_signal_experiment_sha256'] = ref['sha256']
        extra['producer_model_identity']['config_sha256'] = digest(extra['model_configuration'])
        registration['cells'].append(extra)
        row = deepcopy(next(c for c in packet['cells'] if c['id'] == original['id']))
        for key in ('id', 'producer_model_identity', 'model_configuration'):
            row[key] = deepcopy(extra[key])
        row.update(coupled=True, prospective_case_sha256=extra['validation_case']['sha256'],
                   recording_sha256=digest(extra['id']), operating_assessment_sha256=digest('operating-' + extra['id']))
        packet['cells'].append(row)
    packet.update(schema_version=QUALIFICATION_SCHEMA, **profile_fields())
    cfg['behavior']['route_intent']['response_prediction']['operating_profile'] = DISPLAY_ON_NAME
    return path, registration, packet, cfg, domain, lanes


def encode(fixture):
    path, registration, packet, cfg, domain, lanes = fixture
    path.write_text(json.dumps(registration))
    packet.update(registration_json=path.read_text(), registration_sha256=file_sha(path),
                  prospective_cell_ids=[c['id'] for c in packet['cells']])
    return json.dumps(packet).encode()


def verify(fixture):
    raw = encode(fixture); _, _, _, cfg, domain, lanes = fixture
    envelope = verify_qualification(raw, cfg, domain)
    return NativeQualification.from_verified_receipt(raw, envelope, domain, lanes)


def test_new_registration_and_both_receipt_readers_require_all24_scoped_cases(scoped):
    raw = encode(scoped); path, registration, packet, cfg, domain, _ = scoped
    assert load_registration(path, file_sha(path)) == registration
    gate = verify(scoped)
    assert len(packet['cells']) == 24 and gate.operating_profile == DISPLAY_ON_PROFILE
    assert len(required_core(gate.operating_profile)) == 18
    assert len(required_coupled(gate.operating_profile)) == 6
    assert len(required_core()) == 36 and len(required_coupled()) == 12
    assert verify_qualification(raw, cfg, domain).maximum_speed_mps == 13.


@pytest.mark.parametrize('fault', [
    'missing_core', 'missing_coupled', 'core_replaced_by_coupled', 'foreign_regime',
    'profile_missing', 'profile_hash', 'unknown_profile', 'boolean_substitution',
    'configured_profile_missing', 'receipt_profile_changed', 'actual_coupled_changed',
    'future_violation', 'physical_failure', 'short_horizon', 'raw_reuse',
])
def test_scoped_receipt_refuses_missing_foreign_or_relaxed_evidence(scoped, fault):
    _, registration, packet, cfg, _, _ = scoped
    if fault.startswith('missing_'):
        index = next(i for i, c in enumerate(registration['cells'])
                     if c['collection']['coupled'] == (fault == 'missing_coupled'))
        registration['cells'].pop(index); packet['cells'].pop(index)
    elif fault == 'core_replaced_by_coupled':
        index = next(i for i, c in enumerate(registration['cells']) if c['family'] == 'keep' and not c['collection']['coupled'])
        registration['cells'][index]['collection']['coupled'] = True
        packet['cells'][index]['coupled'] = True
    elif fault == 'foreign_regime':
        registration['cells'][0]['regime'] = packet['cells'][0]['regime'] = 'asleep'
    elif fault == 'profile_missing': registration.pop('operating_profile')
    elif fault == 'profile_hash': registration['operating_profile_sha256'] = '0' * 64
    elif fault == 'unknown_profile': registration['operating_profile']['name'] = 'unrestricted'
    elif fault == 'boolean_substitution': registration['operating_profile']['console_unlocked_required'] = 1
    elif fault == 'configured_profile_missing': cfg['behavior']['route_intent']['response_prediction'].pop('operating_profile')
    elif fault == 'receipt_profile_changed': packet['operating_profile']['render_clock'] = 'software'
    elif fault == 'actual_coupled_changed': packet['cells'][0]['coupled'] = True
    elif fault == 'future_violation': packet['cells'][0]['envelope_violations'] = 1
    elif fault == 'physical_failure': packet['cells'][0]['physical_source_pass'] = False
    elif fault == 'short_horizon': packet['cells'][0]['maximum_horizon_s'] = 11.99
    elif fault == 'raw_reuse': packet['cells'][1]['recording_sha256'] = packet['cells'][0]['recording_sha256']
    with pytest.raises(ValueError): verify(scoped)


@pytest.mark.parametrize('version', ['driver_response_holdout_qualification_v1', 'driver_response_holdout_qualification_v2'])
def test_awake_only_data_cannot_be_relabelled_into_legacy_receipt(scoped, version):
    _, registration, packet, cfg, _, _ = scoped
    packet['schema_version'] = version
    # Even removing all profile declarations cannot waive the old asleep keys.
    for value in (packet, registration):
        value.pop('operating_profile'); value.pop('operating_profile_sha256')
    registration['schema'] = 'driver_response_holdout_registration_v1'
    cfg['behavior']['route_intent']['response_prediction'].pop('operating_profile')
    with pytest.raises(ValueError): verify(scoped)


def test_scoped_development_registration_has_all_four_awake_controls(selective):
    path, registration, _ = selective
    registration.update(schema=DESIGN_SCHEMA, **profile_fields())
    registration['cells'] = [c for c in registration['cells'] if c['regime'] == 'awake']
    path.write_text(json.dumps(registration))
    assert load_design_registration(path, file_sha(path)) == registration
    with pytest.raises(ValueError): load_registration(path, file_sha(path))
    registration['cells'].pop(); path.write_text(json.dumps(registration))
    with pytest.raises(ValueError): load_design_registration(path, file_sha(path))


@pytest.mark.parametrize('fault', [None, 'unsupported', 'expired', 'future', 'profile', 'missing_seq', 'boolean_age'])
def test_current_native_operating_observation_is_required(scoped, fault):
    gate = verify(scoped)
    p = native_packet(gate)
    p.update(operating_profile_sha256=digest(DISPLAY_ON_PROFILE), operating_support_valid=True,
             operating_observation_seq=2, operating_observation_age_s=.02)
    if fault == 'unsupported': p['operating_support_valid'] = False
    elif fault == 'expired': p['operating_observation_age_s'] = .200001
    elif fault == 'future': p['operating_observation_age_s'] = -.01
    elif fault == 'profile': p['operating_profile_sha256'] = '0' * 64
    elif fault == 'missing_seq': p.pop('operating_observation_seq')
    elif fault == 'boolean_age': p['operating_observation_age_s'] = True
    raw = dict(responseQualificationJson=json.dumps(p))
    if fault is None: assert gate.check_current(raw, frame=300, time_s=10.) == p
    else:
        with pytest.raises(ValueError): gate.check_current(raw, frame=300, time_s=10.)


def test_native_profile_bytes_match_the_exact_python_profile():
    path = Path(__file__).resolve().parents[1] / 'unity/AVSimulation/Assets/Scripts/ResponseDisplaySupport.cs'
    source = path.read_text().split('public const string ProfileJson=', 1)[1].split(';', 1)[0]
    canonical = json.loads(source)
    assert json.loads(canonical) == DISPLAY_ON_PROFILE
    assert hashlib.sha256(canonical.encode()).hexdigest() == digest(DISPLAY_ON_PROFILE)
