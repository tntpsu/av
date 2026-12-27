"""Independent qualification of the unknown-response model; no self promotion."""
from dataclasses import asdict
import hashlib
import itertools
import math
import json
from pathlib import Path

from behavior.coordinated_assessment import ErrorEnvelope
from behavior.coordination_evidence import model_identity,production_model_identity,digest,QualifiedEnvelope

from behavior.response_policy import ORIGINAL_POLICY
from behavior.response_operating_profile import (
    QUALIFICATION_SCHEMA, REGISTRATION_SCHEMA, PROFILE_FIELDS, registered_profile,
    verify_profile, required_core, verify_scoped_cells,
)


def sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def load_qualification(path,config,domain):
    raw=Path(path).read_bytes()
    settings=config.get('behavior',{}).get('route_intent',{}).get('response_prediction',{})
    if not sha(settings.get('qualification_sha256')) or hashlib.sha256(raw).hexdigest()!=settings['qualification_sha256']:
        raise ValueError('Exact configured response qualification hash required')
    return verify_qualification(raw,config,domain)


def verify_qualification(raw,config,domain,*,root=None):
    from behavior.response_native_qualification import parse_json
    p=parse_json(raw)
    version=p.get('schema_version') if isinstance(p,dict) else None
    scoped=version==QUALIFICATION_SCHEMA
    modern=scoped or version=='driver_response_holdout_qualification_v2'
    if not isinstance(p,dict) or version not in ('driver_response_holdout_qualification_v1','driver_response_holdout_qualification_v2',QUALIFICATION_SCHEMA) or p.get('status')!='PASS' or p.get('partition')!='independent_holdout' or p.get('driving_release_complete') is not False:
        raise ValueError('Independent response holdout qualification required')
    identity=production_model_identity(config,root) if modern else model_identity(config,root)
    if p.get('model_identity')!=identity:raise ValueError('Response model/configuration changed since qualification')
    settings=config.get('behavior',{}).get('route_intent',{}).get('response_prediction',{})
    profile=verify_profile(p.get('operating_profile')) if scoped else None
    if scoped:
        if (p.get('operating_profile_sha256')!=digest(profile)
                or settings.get('operating_profile')!=profile['name']):
            raise ValueError('Explicit configured and qualified operating profile must match')
    elif PROFILE_FIELDS.intersection(p) or settings.get('operating_profile') is not None:
        raise ValueError('Legacy response evidence cannot grant a scoped operating profile')
    if not sha(p.get('domain_sha256')) or p['domain_sha256']!=settings.get('domain_sha256') or p.get('response_domain')!=json.loads(json.dumps(asdict(domain))):
        raise ValueError('Registered response domain differs from qualification')
    if p.get('policy')!=ORIGINAL_POLICY or p.get('prospective_policy_sha256')!=digest(ORIGINAL_POLICY):
        raise ValueError('Original prospective error policy required')
    if modern:_verify_v2_registration(p,config,domain,identity)
    cells=p.get('cells');prospective=p.get('prospective_cell_ids')
    if type(cells) is not list or not cells or type(prospective) is not list:
        raise ValueError('Complete prospective response cells required')
    ids=[c.get('id') for c in cells]
    if any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids) or set(ids)!=set(prospective) or len(prospective)!=len(ids):
        raise ValueError('Response holdout cell coverage changed')
    required=required_core(profile)
    actual=set()
    for cell in cells:
        key=(cell.get('regime'),cell.get('truth_branch'),cell.get('initial_relative_role'),cell.get('family'))
        if type(cell.get('initial_relative_role')) is not int or key not in required or version.endswith('v1') and key in actual:
            raise ValueError('Complete unique mode/role/trajectory/display coverage required')
        actual.add(key)
        if cell.get('status')!='PASS' or type(cell.get('envelope_violations')) is not int or cell['envelope_violations']!=0 or cell.get('physical_source_pass') is not True or type(cell.get('scored_future_points')) is not int or cell['scored_future_points']<=0 or not sha(cell.get('recording_sha256')) or not sha(cell.get('assessment_sha256')) or cell.get('signal_origin')!='accepted_command':
            raise ValueError('Every original physical/source and future-error gate must pass')
        roles=set(cell.get('scored_roles',[]))
        needed={'executed_keep'} if key[-1]=='keep' else {'executed_commit','executed_continuation'} if key[-1]=='departure' else {'executed_recovery'}
        if not needed<=roles:raise ValueError('Executed response motion phases missing')
    if actual!=required:raise ValueError('Response model holdout is incomplete')
    raw_sources=[c['recording_sha256'] for c in cells]
    if len(set(raw_sources))!=len(raw_sources) or set(raw_sources)&set(p.get('development_recording_sha256',[])):
        raise ValueError('Response holdout must be disjoint from development recordings')
    return QualifiedEnvelope(ErrorEnvelope(**ORIGINAL_POLICY),hashlib.sha256(raw).hexdigest(),identity,6.,13.,15.)


def _verify_v2_registration(p, config, domain, identity):
    """Runtime checks the frozen receipt; offline collection owns raw grading."""
    from behavior.response_native_qualification import parse_json, verify_scope
    raw = p.get('registration_json')
    if (not isinstance(raw,str) or not sha(p.get('registration_sha256'))
            or hashlib.sha256(raw.encode()).hexdigest()!=p['registration_sha256']):
        raise ValueError('Exact prospective independent registration required')
    r=parse_json(raw)
    scoped=p['schema_version']==QUALIFICATION_SCHEMA
    profile=registered_profile(r)
    if scoped:
        if (profile is None or profile!=p['operating_profile']
                or r.get('operating_profile_sha256')!=p['operating_profile_sha256']):
            raise ValueError('Registered operating profile differs from qualification')
        verify_scoped_cells(r.get('cells',[]),profile)
    if (r.get('schema')!=(REGISTRATION_SCHEMA if scoped else 'driver_response_holdout_registration_v1') or r.get('partition')!='independent_holdout'
            or r.get('policy')!=ORIGINAL_POLICY or r.get('prospective_policy_sha256')!=digest(ORIGINAL_POLICY)
            or r.get('production_model_identity')!=identity or r.get('domain',{}).get('sha256')!=p['domain_sha256']):
        raise ValueError('Registered model/domain/original policy differs from qualification')
    pins=r.get('source_sha256',{})
    if not isinstance(pins,dict) or any(not sha(v) for v in pins.values()):
        raise ValueError('Complete prospective source pins required')
    for name,expected in identity['source_sha256'].items():
        if not any(path.endswith('/'+name) and value==expected for path,value in pins.items()):
            raise ValueError('Registered producer source differs: '+name)
    cells=r.get('cells',[]);ids=[c.get('id') for c in cells]
    if (not cells or any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids)
            or len(p.get('prospective_cell_ids',[]))!=len(ids) or set(ids)!=set(p['prospective_cell_ids'])
            or len(p.get('cells',[]))!=len(ids)):
        raise ValueError('Every registered required and extra whole drive must pass')
    excluded=r.get('development_recording_sha256')
    dev_ids=r.get('development_case_ids')
    if (type(excluded) is not list or not excluded or any(not sha(v) for v in excluded)
            or len(set(excluded))!=len(excluded) or p.get('development_recording_sha256')!=excluded
            or type(dev_ids) is not list or not dev_ids or any(not isinstance(v,str) or not v for v in dev_ids)
            or len(set(dev_ids))!=len(dev_ids) or set(ids)&set(dev_ids)):
        raise ValueError('Original development-exclusion ledger required')
    lookup={c['id']:c for c in cells}
    from behavior.coordination_evidence import model_config,production_model_config
    for actual in p['cells']:
        registered=lookup.get(actual.get('id'))
        if registered is None or any(actual.get(k)!=registered.get(k) for k in ('regime','truth_branch','initial_relative_role','family')):
            raise ValueError('Actual whole-drive coverage differs from registration')
        if scoped and (type(actual.get('coupled')) is not bool
                or actual['coupled']!=registered['collection']['coupled']):
            raise ValueError('Actual core/coupled coverage differs from registration')
        if (actual.get('prospective_case_sha256')!=registered.get('validation_case',{}).get('sha256')
                or actual.get('producer_model_identity')!=registered.get('producer_model_identity')
                or actual.get('model_configuration')!=registered.get('model_configuration')):
            raise ValueError('Exact actual case/producer provenance required')
        cfg=registered['model_configuration'];producer=registered['producer_model_identity']
        if (producer!=dict(identity,config_sha256=digest(model_config(cfg)))
                or digest(production_model_config(cfg))!=identity['config_sha256']):
            raise ValueError('Case permission provenance cannot replace common production identity')
        for name in ('prospective_case_sha256','acquisition_receipt_sha256','physical_assessment_sha256',
                     'source_assessment_sha256','mechanism_assessment_sha256','errors_sha256'):
            if not sha(actual.get(name)):raise ValueError('Complete independent whole-drive evidence hashes required')
        if scoped and not sha(actual.get('operating_assessment_sha256')):
            raise ValueError('Original whole-drive operating-support assessment hash required')
        horizon=actual.get('maximum_horizon_s')
        if type(horizon) not in (int,float) or not math.isfinite(horizon) or horizon<ORIGINAL_POLICY['horizon_s']:
            raise ValueError('Complete original future horizon required')
    raw_probe=p.get('native_operating_probe_json')
    if (not isinstance(raw_probe,str) or hashlib.sha256(raw_probe.encode()).hexdigest()!=r.get('native_operating_probe',{}).get('sha256')):
        raise ValueError('Original native operating probe required')
    from response_prediction_contract import load_domain
    settings=config.get('behavior',{}).get('route_intent',{}).get('response_prediction',{})
    loaded,lanes=load_domain(settings)
    if loaded!=domain:raise ValueError('Actual loaded response domain differs')
    verify_scope(p.get('native_scope'),r,parse_json(raw_probe),domain,identity,lanes)
    return r
