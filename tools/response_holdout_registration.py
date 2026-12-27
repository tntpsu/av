"""Prospective independent data contracts, separate from experimental authority.

This reader only admits data to offline analysis. It cannot issue a model
qualification or native permission. Physical/source/comfort and error grading
remain mandatory; the eventual collector must verify all of them separately.
"""
from datetime import datetime
import itertools
import json
import math
from pathlib import Path
import yaml

from behavior.coordination_evidence import (
    MODEL_SOURCES, digest, file_sha, model_config, production_model_config, production_model_identity,
)
from behavior.response_policy import ORIGINAL_POLICY
from behavior.response_operating_profile import (
    REGISTRATION_SCHEMA, DESIGN_SCHEMA, PROFILE_FIELDS, registered_profile,
    required_core, verify_scoped_cells,
)


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COVERAGE = frozenset(itertools.product(
    ('awake', 'asleep'), ('open', 'hold', 'close'), (-1, 1),
    ('keep', 'departure', 'recovery')))
PERMISSIONS = {
    'signal': ('response_keep_signal_experiment_v1', 'signal_only_no_departure_no_speed_authority'),
    'preparation': ('response_keep_preparation_experiment_v1', 'signal_and_lowering_only_speed_no_departure'),
    'departure': ('response_departure_experiment_v1', 'monitored_development_departure_no_model_authority'),
    'return': ('response_return_experiment_v1', 'monitored_development_purpose_withdrawal_no_model_authority'),
    'activation': ('response_activation_experiment_v1', 'current_source_initial_role_signal_only_no_model_authority'),
}
PROBE_INPUTS = frozenset((
    'Assets/Scripts/CarController.cs', 'Assets/Scripts/CarController.cs.meta',
    'Assets/Prefabs/CarPrefab.prefab', 'Assets/Prefabs/CarPrefab.prefab.meta',
    'Assets/Scenes/OvalTrackScene.unity', 'ProjectSettings/TimeManager.asset',
    'ProjectSettings/EditorBuildSettings.asset', 'ProjectSettings/ProjectVersion.txt',
))


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _time(value):
    if not isinstance(value, str):
        raise ValueError('Explicit timezone-aware registration/acquisition clock required')
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError('Explicit timezone-aware registration/acquisition clock required')
    return result


def _unique(values, *, hashes=False):
    return (type(values) is list and bool(values)
            and all(_sha(v) if hashes else isinstance(v, str) and bool(v) for v in values)
            and len(set(values)) == len(values))


def coverage_key(cell):
    if type(cell.get('initial_relative_role')) is not int:
        raise ValueError('Registered initial episode role must be an integer sign')
    key = tuple(cell.get(k) for k in ('regime', 'truth_branch', 'initial_relative_role', 'family'))
    if key not in REQUIRED_COVERAGE:
        raise ValueError('Unsupported registered response coverage key')
    return key


def _read_ref(ref, pins):
    if (type(ref) is not dict or set(ref) != {'path', 'sha256'}
            or not isinstance(ref['path'], str) or not Path(ref['path']).is_absolute()
            or not _sha(ref['sha256']) or pins.get(ref['path']) != ref['sha256']):
        raise ValueError('Every registered input needs its original absolute path and source pin')
    if file_sha(ref['path']) != ref['sha256']:
        raise ValueError('Registered response input changed: ' + ref['path'])
    return _json(Path(ref['path']).read_bytes())


def _json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate registration/input JSON field: ' + key)
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique)


def _load_registration(path, expected_sha256, *, root=None, _selective_design=False):
    """Check the complete frozen registration before reading future motion."""
    root = Path(root) if root is not None else ROOT
    if not _sha(expected_sha256) or file_sha(path) != expected_sha256:
        raise ValueError('Prospectively pinned independent registration required')
    p = _json(Path(path).read_bytes())
    keys = {'schema', 'partition', 'created_at', 'policy', 'prospective_policy_sha256',
            'production_model_configuration', 'production_model_identity', 'domain',
            'native_tree', 'native_operating_probe', 'source_sha256',
            'development_recording_sha256', 'development_case_ids', 'cells'}
    schema='driver_response_selective_design_v1' if _selective_design else 'driver_response_holdout_registration_v1'
    scoped_schema=DESIGN_SCHEMA if _selective_design else REGISTRATION_SCHEMA
    if type(p) is dict and p.get('schema')==scoped_schema:
        schema=scoped_schema;keys.update(PROFILE_FIELDS)
    partition='development' if _selective_design else 'independent_holdout'
    if (type(p) is not dict or set(p) != keys
            or p['schema'] != schema
            or p['partition'] != partition
            or p['policy'] != ORIGINAL_POLICY
            or p['prospective_policy_sha256'] != digest(ORIGINAL_POLICY)):
        raise ValueError('Complete prospective registration with its original purpose and error policy required')
    profile=registered_profile(p)
    _time(p['created_at'])
    if (not _unique(p['development_recording_sha256'], hashes=True)
            or not _unique(p['development_case_ids']) or not (isinstance(p['native_tree'],str) and len(p['native_tree'])==40 and all(c in '0123456789abcdef' for c in p['native_tree']))):
        raise ValueError('Frozen development-exclusion ledger and native source identity required')
    pins = p['source_sha256']
    required = {str(root / name) for name in MODEL_SOURCES}
    required.update(str(root / 'tools' / name) for name in
                    ('response_holdout_registration.py', 'response_prediction_validation.py'))
    if type(pins) is not dict or not required <= set(pins):
        raise ValueError('Complete producer and independent reader source pins required')
    for name, expected in pins.items():
        if (not isinstance(name, str) or not Path(name).is_absolute()
                or not _sha(expected) or file_sha(name) != expected):
            raise ValueError('Frozen independent source changed: ' + str(name))
    common = production_model_identity(p['production_model_configuration'], root)
    if (p['production_model_identity'] != common
            or p['production_model_configuration'] != production_model_config(p['production_model_configuration'])):
        raise ValueError('Registered production model source/configuration changed')
    domain = _read_ref(p['domain'], pins)
    from response_prediction_contract import load_domain
    parsed_domain, actor_lanes = load_domain(dict(domain_path=p['domain']['path'], domain_sha256=p['domain']['sha256']))
    if p['production_model_configuration'].get('response_domain_sha256') != p['domain']['sha256']:
        raise ValueError('Registered model and physical response domain differ')
    probe = _read_ref(p['native_operating_probe'], pins)
    step = probe.get('physics_step_s')
    if (probe.get('schema') != 'unity_departure_operating_parameters_v1'
            or probe.get('maximum_own_speed_mps') != parsed_domain.maximum_own_speed_mps
            or type(step) not in (int, float) or not math.isfinite(step) or step <= 0
            or probe.get('source_is_editor') is not True or probe.get('play_mode') is not False
            or probe.get('drive_started') is not False or probe.get('corrected_input_native_parse_pass') is not True
            or type(probe.get('files')) is not list or not probe['files']):
        raise ValueError('Source-bound native operating probe differs from the registered domain')
    names = [item.get('relative_path') for item in probe['files']]
    if set(names) != PROBE_INPUTS or len(names) != len(PROBE_INPUTS):
        raise ValueError('Complete unique native operating-probe input set required')
    for item in probe['files']:
        relative = Path(item['relative_path'])
        name = str(root / 'unity/AVSimulation' / relative)
        if relative.is_absolute() or '..' in relative.parts or pins.get(name) != item['sha256']:
            raise ValueError('Native operating probe inputs missing from the source freeze')
    cells = p['cells']
    if type(cells) is not list or not cells:
        raise ValueError('Complete prospective whole-drive cells required')
    ids = [c.get('id') for c in cells]
    if not _unique(ids) or set(ids) & set(p['development_case_ids']):
        raise ValueError('Unique development-disjoint holdout case IDs required')
    coverage = set();design_coverage=set()
    case_hashes = set()
    for cell in cells:
        key=coverage_key(cell)
        if key not in required_core(profile):
            raise ValueError('Cell display regime is outside the registered operating profile')
        coverage.add(key)
        negative=_selective_design and cell.get('design_kind')=='off_no_request'
        if _selective_design:design_coverage.add(selective_design_key(cell))
        case = _read_ref(cell['validation_case'], pins)
        case_hash = cell['validation_case']['sha256']
        if case_hash in case_hashes:
            raise ValueError('Each whole drive needs a distinct prospective validation case')
        case_hashes.add(case_hash)
        world_ref = cell['world']
        if (type(world_ref) is not dict or set(world_ref) != {'path','sha256'}
                or not isinstance(world_ref['path'], str) or not Path(world_ref['path']).is_absolute()
                or not _sha(world_ref['sha256']) or pins.get(world_ref['path']) != world_ref['sha256']
                or case.get('track_sha256') != world_ref['sha256']):
            raise ValueError('Registered case requires its exact native world source')
        world = yaml.safe_load(Path(world_ref['path']).read_bytes())
        actors = [a for a in world.get('traffic_actors', []) if a.get('enabled',True)]
        if world.get('lead_vehicle',{}).get('enabled',False):
            actors.insert(0,world['lead_vehicle'])
        modes = [a.get('gap_response_mode','off') for a in actors]
        responder = [i for i,m in enumerate(modes) if m != 'off']
        if (len(responder) != 1 or modes[responder[0]] != cell['truth_branch']
                or 'traffic/' + str(responder[0]) != parsed_domain.responder_id
                or tuple(a.get('lane') for a in actors) != actor_lanes
                or any(a.get('speed_profile') != {'type':'constant','speed_mps':base}
                       for a,(_,base) in zip(actors,parsed_domain.base_preferences))):
            raise ValueError('Prospective world must match the registered branch and static actor domain')
        if (case.get('schema') != 'driver_response_validation_case_v1'
                or case.get('partition') != partition
                or case.get('id') != cell['id'] or case.get('truth_branch') != cell['truth_branch']
                or case.get('signal_origin') != 'accepted_command'
                or case.get('domain_sha256') != p['domain']['sha256']
                or not _sha(case.get('track_sha256')) or case['track_sha256'] not in pins.values()
                or type(case.get('duration_s')) not in (int, float)
                or not math.isfinite(case['duration_s']) or case['duration_s'] <= ORIGINAL_POLICY['horizon_s']):
            raise ValueError('Independent case identity/world/duration differs from its registration')
        from data.native_observations import SUPPORTED_POLICIES as NATIVE_OBSERVATION_POLICIES
        if case.get('native_observation_policy') not in (None,*NATIVE_OBSERVATION_POLICIES):
            raise ValueError('Unknown prospectively bound native observation policy')
        cfg = cell['model_configuration']
        actual = dict(common, config_sha256=digest(model_config(cfg)))
        expected_common=dict(p['production_model_configuration'])
        if negative:expected_common.pop('response_domain_sha256',None)
        if (cell.get('producer_model_identity') != actual
                or digest(production_model_config(cfg))!=digest(expected_common)):
            raise ValueError('Case producer differs from the frozen common production model or explicit off control')
        permissions = cell['permissions']
        if negative:
            if permissions!={}:
                raise ValueError('Matched off/no-request control cannot retain experimental permission')
        elif (type(permissions) is not dict or not permissions or set(permissions) - set(PERMISSIONS)
                or len(set(permissions) & {'signal', 'preparation', 'departure'}) != 1
                or set(permissions) & {'return','activation'} and 'departure' not in permissions):
            raise ValueError('One independent experimental command owner required')
        if (cell['family'] in ('departure','recovery') and 'departure' not in permissions
                or cell['family']=='recovery' and 'return' not in permissions):
            raise ValueError('Registered departure/recovery requires its physical experimental owner')
        for kind in PERMISSIONS:
            expected = permissions.get(kind, {}).get('sha256')
            if (case.get(kind + '_experiment_sha256') != expected
                    or cfg.get('response_' + kind + '_experiment_sha256') != expected):
                raise ValueError('Case/model experimental permission identity differs')
            if expected is None:
                continue
            permission = _read_ref(permissions[kind], pins)
            schema, scope = PERMISSIONS[kind]
            if (permission.get('schema') != schema or permission.get('partition') != 'development'
                    or permission.get('scope') != scope or permission.get('case_id') != cell['id']
                    or permission.get('track_sha256') != case['track_sha256']
                    or permission.get('domain_sha256') != case['domain_sha256']):
                raise ValueError('Experimental permission must retain its separate non-authoritative scope')
            if kind in ('departure','return'):
                from av_stack.departure_experiment import KEYS as departure_keys
                from av_stack.return_experiment import KEYS as return_keys
                if set(permission) != (departure_keys if kind=='departure' else return_keys):
                    raise ValueError('Complete original experimental permission contract required')
            if kind in ('signal', 'preparation'):
                if permission.get('model_identity') != common:
                    raise ValueError('Signal permission production model differs')
            elif (permission.get('model_config_sha256') != common['config_sha256']
                    or permission.get('model_sources_sha256') != digest(common['source_sha256'])
                    or permission.get('native_tree') != p['native_tree']):
                raise ValueError('Departure/return permission model/native source differs')
            if kind == 'departure' and (permission.get('physics_step_s') != step
                    or permission.get('maximum_own_speed_mps') != domain['maximum_own_speed_mps']):
                raise ValueError('Departure permission native operating bounds differ')
            if kind == 'activation':
                if str(root/'tools/response_activation_validation.py') not in pins:
                    raise ValueError('Original initial-role auditor source pin required')
                from av_stack.activation_experiment import validate_manifest
                validate_manifest(permission, _read_ref(permissions['departure'], pins), permissions['departure']['sha256'])
                if permission['initial_relative_role'] != cell['initial_relative_role']:
                    raise ValueError('Initial-role child differs from the prospectively registered coverage key')
            if kind == 'return' and permission.get('departure_manifest_sha256') != permissions['departure']['sha256']:
                raise ValueError('Return permission parent differs')
    if _selective_design:
        expected={(r,k) for r,k in SELECTIVE_DESIGN_COVERAGE if profile is None or r=='awake'}
        if len(cells)!=len(expected) or design_coverage!=expected:
            raise ValueError('All eight original selective display/mechanism/control cases required')
        for cell in cells:
            if cell['design_kind']=='off_no_request':
                match=next(c for c in cells if c['regime']==cell['regime'] and c['design_kind']=='behind_recovery')
                if cell['world']!=match['world']:
                    raise ValueError('Off/no-request control must use its exact positive matched world')
    elif coverage != required_core(profile):
        raise ValueError('All 36 mode/role/trajectory/display coverage keys are required')
    if not _selective_design and profile is not None:
        verify_scoped_cells(cells,profile)
    return p



SELECTIVE_DESIGN_SPECS={
    'behind_recovery':('open',-1,'recovery',False),
    'ahead_departure':('close',1,'departure',False),
    'coupled_keep':('close',1,'keep',True),
    'off_no_request':('open',-1,'keep',False),
}
SELECTIVE_DESIGN_COVERAGE=frozenset(itertools.product(('awake','asleep'),SELECTIVE_DESIGN_SPECS))


def selective_design_key(cell):
    key=(cell.get('regime'),cell.get('design_kind'))
    expected=SELECTIVE_DESIGN_SPECS.get(key[1])
    actual=(cell.get('truth_branch'),cell.get('initial_relative_role'),cell.get('family'),cell.get('collection',{}).get('coupled'))
    if (key not in SELECTIVE_DESIGN_COVERAGE or actual!=expected
            or type(cell.get('collection',{}).get('coupled')) is not bool):
        raise ValueError('Original selective design mechanism/display/control identity required')
    return key


def load_registration(path, expected_sha256, *, root=None):
    """Only the complete independent schema/all36+extras enters qualification."""
    return _load_registration(path,expected_sha256,root=root)


def load_design_registration(path, expected_sha256, *, root=None):
    """Parse the separate eight-case development registration, without credit.

    Capture still needs the actual source/player/execution/physical preflight;
    neither this parser nor design grading emits a qualification receipt.
    """
    return _load_registration(path,expected_sha256,root=root,_selective_design=True)


def recorded_producer_configuration(f):
    """Read original complete startup inputs; the dashboard is only a subset."""
    values={}
    for name in ('source_config_json','runtime_config_json'):
        key='meta/'+name
        if key not in f or f[key].shape!=(1,):
            raise ValueError('One original complete startup and runtime configuration required')
        values[name]=_json(f[key][0])
        if type(values[name]) is not dict:
            raise ValueError('Original configuration objects required')
    source=values['source_config_json'];runtime=values['runtime_config_json']
    settings=lambda c:c.get('behavior',{}).get('route_intent',{}).get('response_prediction') or {}
    if digest(settings(source))!=digest(settings(runtime)):
        raise ValueError('Original startup/runtime response settings differ')
    # Dashboard-only derived fields remain diagnostic. Every shared numerical
    # model field must agree with the independently recorded complete source.
    def shared(a,b):
        if type(a) is dict and type(b) is dict:
            return all(shared(a[k],b[k]) for k in a.keys()&b.keys())
        return digest(a)==digest(b)
    try:
        if not shared(model_config(source),model_config(runtime)):
            raise ValueError('Original startup/runtime model settings differ')
    except (KeyError,TypeError,AttributeError) as error:
        raise ValueError('Complete original producer configuration required') from error
    return source


def verify_recording(registration, registration_sha256, case, case_sha256, configuration,
                     recording_sha256, metadata):
    """No future outcome is consulted when selecting this data contract."""
    schemas={'development':'driver_response_selective_design_v1',
        'independent_holdout':'driver_response_holdout_registration_v1'}
    partition=registration.get('partition')
    if registration.get('schema') in (REGISTRATION_SCHEMA,DESIGN_SCHEMA):
        registered_profile(registration)
        schemas={'development':DESIGN_SCHEMA,'independent_holdout':REGISTRATION_SCHEMA}
    if partition not in schemas or registration.get('schema')!=schemas[partition] or case.get('partition')!=partition:
        raise ValueError('Original case and registration data partitions must agree')
    matches = [c for c in registration['cells'] if c['id'] == case['id']]
    if len(matches) != 1 or matches[0]['validation_case']['sha256'] != case_sha256:
        raise ValueError('Recording case is not in the frozen independent registration')
    cell = matches[0]
    if not _sha(recording_sha256) or recording_sha256 in registration['development_recording_sha256']:
        raise ValueError('Independent data cannot reuse a development recording')
    provenance = metadata.get('recording_provenance', {})
    if _time(provenance.get('recorded_at_utc')) <= _time(registration['created_at']):
        raise ValueError('Independent recording must begin after its registration was frozen')
    if provenance.get('duration_target_s') != case['duration_s']:
        raise ValueError('Original recording duration target differs from the prospective case')
    settings = configuration.get('behavior', {}).get('route_intent', {}).get('response_prediction', {})
    profile=registered_profile(registration)
    if profile is not None and settings.get('operating_profile')!=profile['name']:
        raise ValueError('Actual producer operating profile differs from registration')
    if settings.get('mode') != 'shadow' or digest(model_config(configuration)) != digest(cell['model_configuration']):
        raise ValueError('Actual producer differs from the registered shadow experiment')
    for kind, ref in cell['permissions'].items():
        if settings.get(kind + '_experiment_path') != ref['path'] or settings.get(kind + '_experiment_sha256') != ref['sha256']:
            raise ValueError('Actual permission path/hash differs from the frozen experiment')
    return dict(registration_sha256=registration_sha256, registered_cell=cell,
                production_model_identity=registration['production_model_identity'])


def verify_producer_contexts(report, registered_cell):
    contexts = report.get('producer_model_contexts', [])
    if (not contexts or report.get('missing_model_context_forecasts') != 0
            or any(c.get('identity') != registered_cell['producer_model_identity']
                   or model_config(c.get('configuration', {})) != registered_cell['model_configuration']
                   for c in contexts)):
        raise ValueError('Every forecast must retain its exact actual case producer identity')
