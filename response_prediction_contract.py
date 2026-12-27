"""Prospective response-model configuration, separate from native truth modes."""
import hashlib
import json
from pathlib import Path

from behavior.driver_response_model import ResponseBounds
from behavior.response_hypotheses import ResponseDomain


def config(raw):
    if raw is None:return dict(mode='off')
    allowed={'mode','domain_path','domain_sha256','qualification_path','qualification_sha256','signal_experiment_path','signal_experiment_sha256','preparation_experiment_path','preparation_experiment_sha256','departure_experiment_path','departure_experiment_sha256','return_experiment_path','return_experiment_sha256','activation_experiment_path','activation_experiment_sha256','operating_profile'}
    if not isinstance(raw,dict) or set(raw)-allowed or raw.get('mode') not in ('off','shadow','enabled'):
        raise ValueError('Explicit response prediction mode required')
    if 'operating_profile' in raw:
        from behavior.response_operating_profile import DISPLAY_ON_NAME
        if raw['operating_profile'] != DISPLAY_ON_NAME:
            raise ValueError('Explicit supported response operating profile required')
    experiments=[]
    for kind in ('signal','preparation','departure'):
        pair={kind+'_experiment_path',kind+'_experiment_sha256'}
        present=pair & set(raw)
        if not present:continue
        experiments.append(kind)
        h=raw.get(kind+'_experiment_sha256');path=raw.get(kind+'_experiment_path')
        if (present!=pair or raw['mode']!='shadow' or not isinstance(path,str) or not path
            or not isinstance(h,str) or len(h)!=64 or any(c not in '0123456789abcdef' for c in h)):
            raise ValueError('Hash-bound development experiment requires shadow-only prediction')
    if len(experiments)>1:raise ValueError('Only one explicit development command owner permitted')
    pair={'activation_experiment_path','activation_experiment_sha256'}
    present=pair & set(raw)
    if present:
        h=raw.get('activation_experiment_sha256');path=raw.get('activation_experiment_path')
        if (present!=pair or raw['mode']!='shadow' or experiments!=['departure']
            or not isinstance(path,str) or not path or not isinstance(h,str)
            or len(h)!=64 or any(c not in '0123456789abcdef' for c in h)):
            raise ValueError('Hash-bound role activation requires its sole independent departure parent')
    pair={'return_experiment_path','return_experiment_sha256'}
    present=pair & set(raw)
    if present:
        h=raw.get('return_experiment_sha256');path=raw.get('return_experiment_path')
        if (present!=pair or raw['mode']!='shadow' or experiments!=['departure']
            or not isinstance(path,str) or not path or not isinstance(h,str)
            or len(h)!=64 or any(c not in '0123456789abcdef' for c in h)):
            raise ValueError('Hash-bound return intent requires its sole independent departure parent')
    if raw['mode']=='off':return dict(raw)
    if not isinstance(raw.get('domain_path'),str) or not raw['domain_path']:
        raise ValueError('Source-bound response domain required')
    digest=raw.get('domain_sha256')
    if not isinstance(digest,str) or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('Response domain hash required')
    if raw['mode']=='enabled' and (not isinstance(raw.get('qualification_path'),str) or not raw['qualification_path']
        or not isinstance(raw.get('qualification_sha256'),str) or len(raw['qualification_sha256'])!=64
        or any(c not in '0123456789abcdef' for c in raw['qualification_sha256'])):
        raise ValueError('Independent response model qualification required')
    return dict(raw)


def load_domain(settings):
    raw=Path(settings['domain_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=settings['domain_sha256']:
        raise ValueError('Response model domain changed')
    p=json.loads(raw)
    if not isinstance(p,dict) or set(p)!={'schema','responder_id','actor_lanes','base_preferences','bounds','activation_relative_bound_m','maximum_source_gap_s','maximum_own_speed_mps','maximum_actor_speed_mps'} or p['schema']!='driver_response_domain_v1':
        raise ValueError('Explicit response simulation assumptions required')
    lanes=p['actor_lanes']
    if type(lanes) is not list or any(type(l) is not int or l<0 for l in lanes):
        raise ValueError('Complete source-bound actor lane registry required')
    domain=ResponseDomain(p['responder_id'],tuple(tuple(row) for row in p['base_preferences']),ResponseBounds(**p['bounds']),
        p['activation_relative_bound_m'],p['maximum_source_gap_s'],p['maximum_own_speed_mps'],p['maximum_actor_speed_mps'])
    if len(lanes)!=len(domain.base_preferences) or tuple(k for k,_ in domain.base_preferences)!=tuple('traffic/'+str(i) for i in range(len(lanes))):
        raise ValueError('Native spawn-order identity registry required')
    return domain,tuple(lanes)
