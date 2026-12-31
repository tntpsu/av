"""Prospective 36 core plus 12 coupled worlds; no acquisition or qualification.

All actors keep their original constant-base IDM rules. Coupled cases use an
ordinary posted-limit decrease to exercise own speed changes while a real
following platoon reacts. Holding response retains an exactly zero offset.
"""
from copy import deepcopy
from itertools import product
import math

from tools.response_design_scenes import compose_design_world
from tools.response_holdout_qualification import laboratory_world


def matrix():
    core = [dict(regime=r, truth_branch=m, initial_relative_role=role, family=f, coupled=False)
            for r,m,role,f in product(('awake','asleep'), ('open','hold','close'), (-1,1),
                                      ('keep','departure','recovery'))]
    coupled = [dict(regime=r, truth_branch=m, initial_relative_role=role, family='keep', coupled=True)
               for r,m,role in product(('awake','asleep'), ('open','hold','close'), (-1,1))]
    return core + coupled


def scene_key(spec):
    if (type(spec) is not dict or set(spec)!={'regime','truth_branch','initial_relative_role','family','coupled'}
            or spec['regime'] not in ('awake','asleep') or spec['truth_branch'] not in ('open','hold','close')
            or type(spec['initial_relative_role']) is not int or spec['initial_relative_role'] not in (-1,1)
            or spec['family'] not in ('keep','departure','recovery') or type(spec['coupled']) is not bool
            or spec['coupled'] and spec['family']!='keep'):
        raise ValueError('One complete original independent coverage key required')
    return '_'.join((spec['truth_branch'], 'ahead' if spec['initial_relative_role']==1 else 'behind',
                     spec['family'], 'coupled' if spec['coupled'] else 'core'))


def compose(template, spec, domain, scope, *, duration_s=350.):
    key = scene_key(spec)
    if duration_s != 350.:
        raise ValueError('Complete prospective 350-second independent case required')
    role = spec['initial_relative_role']
    world, _ = compose_design_world(template, 'ahead_departure' if role==1 else 'behind_recovery',
                                     domain, scope, duration_s=duration_s)
    world['name'] = 'response_c31_independent_' + key
    actors = world['traffic_actors']
    actors[20]['gap_response_mode'] = spec['truth_branch']
    road_length = sum(s['length'] for s in world['segments'])
    readiness = dict(schema='response_independent_scene_readiness_v1', status='PROSPECTIVE_INPUTS_ONLY',
                     scene_key=key, duration_s=duration_s, actor_count=24,
                     actual_episode_role_verified=False, actual_maneuver_verified=False,
                     camera_and_native_feasibility_proven=False, model_qualification_issued=False,
                     independent_qualification_credit=False, dense_traffic_claim=False)
    if spec['coupled']:
        responder = 1200. if role==1 else 1170.
        for i, station in ((9,900.), (10,800.), (18,750.), (19,responder-100.),
                           (20,responder), (21,responder+100.)):
            actors[i]['start_distance_m'] = station
        world['speed_limit'] = 12.
        world['segments'] = [dict(type='straight',length=2100.,speed_limit=12.),
                             dict(type='straight',length=road_length-2100.,speed_limit=6.5)]
        readiness.update(posted_limit_transition_station_m=2100.,
                         posted_limits_mps=[12.,6.5],
                         coupling_stimulus='current IDM following plus a spatial posted-limit decrease; no actor speed scripts',
                         nominal_component_diagnostic_required=True)
    elif spec['family']=='keep':
        # An ordinary constant-base target-lane body blocks the original
        # full-horizon departure window. Nothing forces a planner state.
        index,station = (19,230.) if role==1 else (21,1790.)
        actors[index]['start_distance_m'] = station
        readiness.update(keep_blocker_actor_id='traffic/'+str(index),
                         keep_blocker_initial_station_m=station)
    parent = {k:deepcopy(scope[k]) for k in ('physics_step_s','maximum_own_speed_mps','actor_lanes',
        'actor_speed_upper_mps','own_body_length_m','actor_body_length_m','body_width_m',
        'own_station_error_m','actor_station_error_m')}
    parent.update(origin_lane=1,target_lane=2,lane_count=3,horizon_s=12.)
    readiness['root_bounds'] = laboratory_world(world,spec,dict(duration_s=duration_s),parent,
                                                domain,tuple(scope['actor_lanes']),scope)
    # Verify every authored initial physical body, including the extra leaders
    # and followers, is separate. This is input geometry, not a driving verdict.
    minimum = math.inf
    for lane in range(3):
        starts = [a['start_distance_m'] for a in actors if a['lane']==lane]
        if lane==world['ego_lane']: starts.append(world['start_distance'])
        starts.sort()
        minimum = min(minimum, *(b-a-scope['actor_body_length_m'] for a,b in zip(starts,starts[1:])))
    if minimum <= 0:
        raise ValueError('Every initial same-lane body must be physically separate')
    readiness['minimum_initial_body_gap_m'] = minimum
    return world, readiness


def export_worlds(template_path, surface_specification, output, domain, scope, *, prefix, development_case_ids=()):
    """Export concrete candidate assets; no validation permissions or capture."""
    from pathlib import Path
    from datetime import datetime, timezone
    import hashlib, json, re
    import yaml
    from tools.export_connected_drive import export
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{2,80}',prefix):
        raise ValueError('A unique simple prospective independent prefix is required')
    specs=matrix()
    ids=[prefix+'_'+s['regime']+'_'+scene_key(s) for s in specs]
    if set(ids)&set(development_case_ids):
        raise ValueError('Prospective independent IDs must be development-disjoint')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    template=yaml.safe_load(Path(template_path).read_bytes());worlds={};cases=[]
    def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    def write(path,value):
        with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')
    for cid,spec in zip(ids,specs):
        key=scene_key(spec)
        if key not in worlds:
            world,ready=compose(template,spec,domain,scope)
            track=out/(key+'.yml')
            with track.open('x') as stream:yaml.safe_dump(world,stream,sort_keys=False)
            assets=export(track,surface_specification,out/(key+'-assets'),requested=False)
            write(out/(key+'-readiness.json'),ready)
            worlds[key]=dict(assets=assets,readiness=ready)
        cases.append(dict(id=cid,coverage_key=spec,scene_key=key,
                          track=worlds[key]['assets']['track'],track_sha256=worlds[key]['assets']['track_sha256']))
    result=dict(schema='prospective_response_independent_world_assets_v1',status='WORLD_ASSETS_ONLY',
        created_at=datetime.now(timezone.utc).isoformat(),case_count=len(cases),physical_world_count=len(worlds),
        authoring_source=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)),
        template=dict(path=str(Path(template_path).resolve()),sha256=sha(template_path)),
        surface_specification=dict(path=str(Path(surface_specification).resolve()),sha256=sha(surface_specification)),
        cases=cases,worlds=worlds,validation_permissions_assembled=False,
        all_native_camera_maneuver_feasibility_proven=False,acquisition_frozen=False,
        capture_started=False,model_qualification_issued=False,driving_release_complete=False)
    write(out/'world-assets.json',result)
    return result


def main():
    import argparse, json
    from pathlib import Path
    from tools.response_holdout_registration import load_design_registration
    from tools.response_holdout_qualification import laboratory_context
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base_plan','base_sha256','base_runtime','template','surface_specification','output','prefix'):
        parser.add_argument('--'+name.replace('_','-'),required=True)
    args=parser.parse_args()
    base=load_design_registration(args.base_plan,args.base_sha256,root=Path(args.base_runtime))
    domain,_,scope=laboratory_context(base)
    result=export_worlds(args.template,args.surface_specification,args.output,domain,scope,prefix=args.prefix,
                         development_case_ids=base['development_case_ids']+[c['id'] for c in base['cells']])
    print(json.dumps(dict(status=result['status'],case_count=result['case_count'],
                         physical_world_count=result['physical_world_count'],acquisition_frozen=False)))


if __name__=='__main__':main()
