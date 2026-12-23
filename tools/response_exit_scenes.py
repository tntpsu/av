"""Author bounded response-exit world assets, never admission or qualification.

The earlier exit fixtures remain regression inputs. Their varying actor bases,
scheduled preferences and larger native limits cannot consume the C31 receipt.
These separate worlds preserve the frozen C31 domain and existing road owners.
"""
from copy import deepcopy
import math
from pathlib import Path

from behavior.response_policy import ORIGINAL_POLICY
from tools.response_design_scenes import compose_design_world

MODES=('open','hold','close')
TRAFFIC_REGISTRY=Path(__file__).resolve().parents[1]/'tracks/exits/traffic_levels.json'


def traffic_preparation_context(template,world):
    """Bind unchanged density thresholds to the translated root coordinates.

    Initial neighbours are necessary stimulus only. Actual moving duration,
    time/frame fractions and native IDM response still require full recordings.
    """
    import hashlib,json
    raw=TRAFFIC_REGISTRY.read_bytes();registry=json.loads(raw)
    old=template['route_topology']['connections'][0];current=world['route_topology']['connections'][0]
    shift=world['start_distance']-template['start_distance']
    cutoff=registry['preparation_end_station_m']+shift
    if (registry.get('schema_version')!='exit_traffic_levels_v1'
            or registry['preparation_end_station_m']!=old['decision_station_m']
            or cutoff!=current['decision_station_m'] or cutoff<=world['start_distance']):
        raise ValueError('Original heavy-traffic preparation window must translate exactly')
    # Desired flow/head speeds describe the older fixture construction, not
    # density thresholds. The new actor preferences remain the C31 domain's9.
    thresholds={k:deepcopy(v) for k,v in registry['levels']['heavy'].items()
                if k not in ('desired_flow_speed_mps','platoon_head_desired_speed_mps')}
    station_bound=1.  # Existing tools.exit_traffic.traffic_evidence projection bound.
    near=[(i,a['lane']) for i,a in enumerate(world['traffic_actors'])
          if abs(a['start_distance_m']-world['start_distance'])+station_bound<=thresholds['nearby_radius_m']]
    lanes=sorted({lane for _,lane in near})
    return dict(schema='prospective_exit_density_context_v1',status='NECESSARY_INPUTS_ONLY',
        source_registry=dict(path=str(TRAFFIC_REGISTRY),sha256=hashlib.sha256(raw).hexdigest()),
        unchanged_heavy_density_thresholds=thresholds,station_projection_bound_m=station_bound,
        source_preparation_end_station_m=registry['preparation_end_station_m'],station_translation_m=shift,
        preparation_end_station_m=cutoff,initial_definitely_nearby_actor_ids=['traffic/'+str(i) for i,_ in near],
        initial_definitely_nearby_actor_count=len(near),initial_nearby_lanes=lanes,
        all_lane_neighbours_present=lanes==[0,1,2],
        actual_moving_density_verified=False,native_reactive_interaction_verified=False)


def compatibility(world,domain,scope):
    """Conservative authoring audit, not the native receipt parser or a verdict."""
    failures=[]
    if (world.get('loop') is not False or world.get('lane_change_permitted') is not True
            or world.get('lanes')!=3 or world.get('ego_lane')!=1):failures.append('root_layout')
    segments=world.get('segments',[])
    if not segments or any(s.get('type')!='straight' or s.get('grade',0)!=0 for s in segments):
        failures.append('straight_flat_root')
    limits=[world.get('speed_limit')]+[s['speed_limit'] for s in segments if 'speed_limit' in s]
    if any(type(v) not in (int,float) or not math.isfinite(v) or not 0<v<=domain.maximum_own_speed_mps for v in limits):
        failures.append('native_speed_limit')
    actors=[a for a in world.get('traffic_actors',[]) if a.get('enabled',True)]
    lead=world.get('lead_vehicle',{})
    if lead.get('enabled',False):actors.insert(0,lead)
    if len(actors)!=len(domain.base_preferences):failures.append('actor_registry')
    else:
        responders=[]
        for i,(actor,(identity,base),lane) in enumerate(zip(actors,domain.base_preferences,scope['actor_lanes'])):
            if (identity!='traffic/'+str(i) or actor.get('reaction')!='idm' or actor.get('travel_direction','same')!='same'
                    or actor.get('lane')!=lane or actor.get('speed_profile')!=dict(type='constant',speed_mps=base)):
                failures.append('constant_base_registry')
            expected=dict(idm_max_accel_mps2=scope['actor_idm_max_accel_mps2'][i],
                idm_comfortable_decel_mps2=scope['idm_comfortable_decel_mps2'],idm_min_gap_m=scope['idm_min_gap_m'],
                idm_time_headway_s=scope['idm_time_headway_s'])
            if any(actor.get(k)!=v for k,v in expected.items()):failures.append('idm_traits')
            if actor.get('gap_response_mode','off')!='off':
                responders.append(identity)
                expected=dict(gap_response_delta_speed_mps=domain.bounds.delta_mps,gap_response_delay_s=domain.bounds.delay_s,
                    gap_response_rate_mps2=domain.bounds.rate_mps2,gap_response_jerk_mps3=domain.bounds.jerk_mps3,
                    gap_response_range_m=domain.bounds.range_m)
                if actor.get('gap_response_mode') not in MODES or any(actor.get(k)!=v for k,v in expected.items()):
                    failures.append('response_traits')
        if responders!=[domain.responder_id]:failures.append('potential_responder_registry')
    return dict(status='COMPATIBLE_INPUTS_ONLY' if not failures else 'INCOMPATIBLE_INPUTS',
        failures=sorted(set(failures)),native_parse_verified=False,model_qualification_issued=False)


def compose(template,mode,domain,scope,*,duration_s=120.):
    if mode not in MODES or duration_s!=120.:
        raise ValueError('A registered response mode and full120s exit design duration required')
    # Reuse the source-bound actor physics constructor. Its characterization
    # world remains untouched; only this new exit world receives a new layout.
    world,_=compose_design_world(template,'behind_recovery',domain,scope)
    start=world['start_distance']
    world.update(name='response_exit_staging_'+mode,speed_limit=domain.maximum_own_speed_mps)
    for i,actor in enumerate(world['traffic_actors']):
        lane=i//8;slot=i%8
        offsets=([-100.,-75.,-50.,-25.,0.,25.,50.,75.] if lane==0 else
                 [-50.,60.,85.,110.,135.,160.,185.,210.] if lane==1 else
                 [-150.,-125.,-100.,-75.,0.,25.,50.,75.])
        actor['start_distance_m']=start+offsets[slot]
        actor['gap_response_mode']=mode if i==20 else 'off'
    # Keep the template's initial exit distance and original no-cross span.
    original=template['route_topology']['connections'][0]
    approach=original['from_station_m']-template['start_distance']
    no_cross=original['from_station_m']-original['decision_station_m']
    connection=world['route_topology']['connections'][0]
    connection.update(from_station_m=start+approach,decision_station_m=start+approach-no_cross)
    for area in world['route_topology'].get('no_cross_areas',[]):
        if area['road']==connection['from_road']:
            area.update(start_m=connection['decision_station_m'],end_m=connection['from_station_m'])
    horizon=duration_s+ORIGINAL_POLICY['horizon_s']
    own_margin=math.hypot(scope['own_body_length_m'],scope['body_width_m'])/2+scope['own_station_error_m']
    actor_margin=math.hypot(scope['actor_body_length_m'],scope['body_width_m'])/2+scope['actor_station_error_m']
    required=max(start+domain.maximum_own_speed_mps*horizon+own_margin,
        *(a['start_distance_m']+cap*horizon+actor_margin for a,cap in zip(world['traffic_actors'],scope['actor_speed_upper_mps'])))
    # Retain the first prospective world's complete3100m root. Bringing the
    # origin-lane traffic closer must not shorten its physical road geometry.
    length=max(3100.,100.*math.ceil(required/100.)+100.)
    world['segments']=[dict(type='straight',length=length)]
    root=world['route_topology']['roads'][world['route_topology']['root_road_id']]
    root['sections'][0].update(start_m=0.,end_m=length)
    gaps=[]
    for lane in range(3):
        values=[a['start_distance_m'] for a in world['traffic_actors'] if a['lane']==lane]
        if lane==world['ego_lane']:values.append(start)
        values.sort();gaps.extend(b-a-scope['actor_body_length_m'] for a,b in zip(values,values[1:]))
    audit=compatibility(world,domain,scope)
    density=traffic_preparation_context(template,world)
    if (audit['failures'] or min(gaps)<=0 or not density['all_lane_neighbours_present']
            or density['initial_definitely_nearby_actor_count']<density['unchanged_heavy_density_thresholds']['minimum_nearby_cars']):
        raise ValueError('Every source-bound actor/body and necessary heavy-traffic input must remain valid')
    return world,dict(schema='response_exit_world_readiness_v1',status='PROSPECTIVE_INPUTS_ONLY',
        duration_s=duration_s,root_length_m=length,required_open_root_length_m=required,
        minimum_initial_same_lane_body_gap_m=min(gaps),
        initial_nearby_actor_count=density['initial_definitely_nearby_actor_count'],traffic_preparation=density,
        blocker_actor_id=domain.responder_id,blocker_initial_station_m=world['traffic_actors'][20]['start_distance_m'],
        own_initial_station_m=start,exit_station_m=connection['from_station_m'],
        original_approach_distance_m=approach,original_no_cross_length_m=no_cross,compatibility=audit,
        actual_initial_blocking_verified=False,moving_traffic_density_verified=False,
        same_blocker_passage_verified=False,actual_exit_verified=False,camera_and_native_feasibility_proven=False,
        model_qualification_issued=False,driving_release_complete=False)


def export_worlds(template_path,specification_path,output,domain,scope,*,prefix,base_registration):
    from datetime import datetime,timezone
    import hashlib,json,re
    import yaml
    from tools.export_connected_drive import export
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{2,80}',prefix):raise ValueError('Unique simple prospective world prefix required')
    out=Path(output).resolve()
    if out.exists():raise ValueError('New output required; preserve original inputs')
    template=yaml.safe_load(Path(template_path).read_bytes());out.mkdir(parents=True)
    def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def ref(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
    def write(p,v):
        with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
    worlds={}
    for mode in MODES:
        world,ready=compose(template,mode,domain,scope)
        track=out/(prefix+'_'+mode+'.yml');track.write_text(yaml.safe_dump(world,sort_keys=False))
        # This is a no-request staging overlay. No enabled config/permission or
        # acquisition contract is emitted before a genuine matching receipt.
        assets=export(track,specification_path,out/(mode+'-assets'),requested=False)
        write(out/(mode+'-readiness.json'),ready);worlds[mode]=dict(track=ref(track),assets=assets,readiness=ready)
    result=dict(schema='prospective_response_exit_world_assets_v1',status='WORLD_ASSETS_ONLY',
        created_at=datetime.now(timezone.utc).isoformat(),worlds=worlds,authoring_source=ref(__file__),
        template=ref(template_path),surface_specification=ref(specification_path),base_registration=ref(base_registration),
        intended_supported_domain='C31 straight flat root;24constant-base9 IDM actors;one traffic/20 responder;native own limit13mps',
        historical_exit_fixtures_modified=False,staging_overlays_request_exit=False,
        enabled_runtime_config_assembled=False,matching_qualification_required=True,
        capture_started=False,qualification_issued=False,driving_release_complete=False)
    write(out/'world-assets.json',result);return result


def main():
    import argparse,json
    from tools.response_holdout_registration import load_design_registration
    from tools.response_holdout_qualification import laboratory_context
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('base_plan','base_sha256','base_runtime','template','surface_specification','output','prefix'):
        p.add_argument('--'+name.replace('_','-'),required=True)
    a=p.parse_args();base=load_design_registration(a.base_plan,a.base_sha256,root=Path(a.base_runtime))
    domain,_,scope=laboratory_context(base)
    result=export_worlds(a.template,a.surface_specification,a.output,domain,scope,prefix=a.prefix,base_registration=a.base_plan)
    print(json.dumps(dict(status=result['status'],physical_worlds=len(result['worlds']),enabled_runtime_config_assembled=False)))


if __name__=='__main__':main()
