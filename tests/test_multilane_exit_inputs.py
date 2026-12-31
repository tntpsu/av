"""Test input selection and rejection. No substitute qualification is installed."""
from copy import deepcopy
import json

import pytest
import yaml

from behavior.response_operating_profile import DESIGN_SCHEMA, profile_fields
from tests.test_response_holdout_qualification import intended_lab
from tools.multilane_exit_inputs import (
    CASES, TEMPLATE, SURFACE, checked_stage, export, make_world, prepare,
    requested_case, response_settings, route_request, sha,
)


@pytest.mark.parametrize('name', ['no_request', 'feature_off', 'other'])
def test_controls_cannot_be_armed(name):
    with pytest.raises(ValueError, match='Only requested'):
        requested_case(name)


@pytest.mark.parametrize('name', [c.name for c in CASES if c.request and c.coordination])
def test_no_receipt_cannot_enable_a_requested_case(intended_lab, name):
    reg = dict(intended_lab[0], schema=DESIGN_SCHEMA, **profile_fields())
    staged = dict(enabled=True, mode='exit', requested=False)
    with pytest.raises(ValueError, match='Independent response model qualification required'):
        route_request(staged, requested_case(name), 1400., 1000., response_settings(reg))
    assert staged == dict(enabled=True, mode='exit', requested=False)


def test_fixed_late_request_and_single_admission_owner(intended_lab):
    # Only exercise the configuration parser. These files do not exist and
    # no runtime or model loader is given test credentials.
    reg = dict(intended_lab[0], schema=DESIGN_SCHEMA, **profile_fields())
    staged = dict(enabled=True, mode='exit', requested=False, connection_id='exit_1',
                  track_path='track', surface_path='surface', track_sha256='1'*64,
                  surface_sha256='2'*64, specification_sha256='3'*64, localization_sigma_m=.001,
                  joint=dict(station_speed_noise_mps_per_sqrt_hz=.01, station_floor_sigma_m=.001,
                             station_uncertainty_model='test'))
    previous = deepcopy(staged)
    settings = response_settings(reg, dict(path='missing', sha256='0'*64))
    for name, station in [('two_clear', 1000.), ('too_late', 1375.)]:
        r = route_request(staged, requested_case(name), 1400., 1000., settings)
        assert r['request_station_m'] == station and r['requested'] and r['yield_behind']
        assert r['coordination_mode'] == 'off' and r['response_prediction']['mode'] == 'enabled'
    assert staged == previous
    with pytest.raises(ValueError, match='Enabled response'):
        route_request(staged, requested_case('opening'), 1400., 1000., dict(mode='off'))


@pytest.mark.parametrize('status', ['PASS', 'STOPPED_FOR_REVIEW', 'INDEPENDENT_MODEL_QUALIFIED'])
def test_unverified_results_never_publish_a_config(tmp_path, status):
    done = tmp_path / 'DONE.json'
    evidence = tmp_path / 'development.json'
    evidence.write_text(json.dumps(dict(status='PASS', partition='development')))
    done.write_text(json.dumps(dict(status=status, driving_release_complete=False,
                                    qualification=dict(path=str(evidence), sha256=sha(evidence)))))
    output = tmp_path / 'active'
    with pytest.raises(ValueError, match='independent response campaign|Display-on response receipt'):
        prepare(tmp_path / 'deck.json', done, 'opening', output)
    assert not output.exists()


def test_original_world_only_and_no_staging_mutation(tmp_path, intended_lab):
    reg, *_, domain, _, scope = intended_lab
    case = requested_case('opening')
    track = tmp_path / 'opening.yml'
    world = make_world(case.world, yaml.safe_load(TEMPLATE.read_bytes()), domain, scope)
    track.write_text(yaml.safe_dump(world, sort_keys=False))
    files = export(track, SURFACE, tmp_path / 'assets', requested=False)
    item = dict(assets=files, overlay_sha256=sha(files['overlay']), manifest_sha256=sha(files['native_manifest']))
    deck = dict(schema='b05_offline_exit_deck_v1', status='STAGING_ONLY', activation_permitted=False,
                domain_sha256=reg['domain']['sha256'], worlds=dict(opening=item))
    staged, audit, manifest = checked_stage(deck, case, reg)
    assert not staged['requested'] and sha(files['overlay']) == item['overlay_sha256']
    assert audit['inherited_compatibility']['failures'] == ['root_layout']
    assert manifest == files['native_manifest']
    world['traffic_actors'][20]['start_distance_m'] += 1
    track.write_text(yaml.safe_dump(world, sort_keys=False))
    files['track_sha256'] = sha(track)
    with pytest.raises(ValueError, match='traffic or staging files changed'):
        checked_stage(deck, case, reg)
