"""Independent qualification of the unknown-response model; no self promotion."""
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path

from behavior.coordinated_assessment import ErrorEnvelope
from behavior.coordination_evidence import model_identity,digest,QualifiedEnvelope

# Exactly the frozen C23 error policy. New response data cannot enlarge it.
ORIGINAL_POLICY=dict(horizon_s=12,own_station_m=.1,own_station_rate_mps=.4,own_station_accel_mps2=0,
    own_speed_mps=1.2,own_speed_rate_mps2=0,actor_station_m=1,actor_station_rate_mps=.05,
    actor_station_accel_mps2=0,actor_speed_mps=.15,actor_speed_rate_mps2=.01)


def sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def load_qualification(path,config,domain):
    return verify_qualification(Path(path).read_bytes(),config,domain)


def verify_qualification(raw,config,domain,*,root=None):
    p=json.loads(raw)
    if not isinstance(p,dict) or p.get('schema_version')!='driver_response_holdout_qualification_v1' or p.get('status')!='PASS' or p.get('partition')!='independent_holdout' or p.get('driving_release_complete') is not False:
        raise ValueError('Independent response holdout qualification required')
    identity=model_identity(config,root)
    if p.get('model_identity')!=identity:raise ValueError('Response model/configuration changed since qualification')
    settings=config.get('behavior',{}).get('route_intent',{}).get('response_prediction',{})
    if not sha(p.get('domain_sha256')) or p['domain_sha256']!=settings.get('domain_sha256') or p.get('response_domain')!=json.loads(json.dumps(asdict(domain))):
        raise ValueError('Registered response domain differs from qualification')
    if p.get('policy')!=ORIGINAL_POLICY or p.get('prospective_policy_sha256')!=digest(ORIGINAL_POLICY):
        raise ValueError('Original prospective error policy required')
    cells=p.get('cells');prospective=p.get('prospective_cell_ids')
    if type(cells) is not list or not cells or type(prospective) is not list:
        raise ValueError('Complete prospective response cells required')
    ids=[c.get('id') for c in cells]
    if any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=len(ids) or set(ids)!=set(prospective) or len(prospective)!=len(ids):
        raise ValueError('Response holdout cell coverage changed')
    required=set(itertools.product(('awake','asleep'),('open','hold','close'),(-1,1),('keep','departure','recovery')))
    actual=set()
    for cell in cells:
        key=(cell.get('regime'),cell.get('truth_branch'),cell.get('initial_relative_role'),cell.get('family'))
        if type(cell.get('initial_relative_role')) is not int or key not in required or key in actual:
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
