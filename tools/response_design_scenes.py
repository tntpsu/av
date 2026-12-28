"""Author the three physical worlds shared by the fixed eight design drives.

These are prospective source inputs, not evidence of actual episode roles,
feasibility, model accuracy, dense traffic, or a completed maneuver.
"""
from copy import deepcopy
import math
from pathlib import Path

from behavior.response_policy import ORIGINAL_POLICY
from tools.response_holdout_qualification import laboratory_world


def compose_design_world(template,kind,domain,scope,*,duration_s=350.):
    if kind=='off_no_request':kind='behind_recovery'
    settings={'behind_recovery':('open',1170.,12.),'ahead_departure':('close',830.,6.5),
        'coupled_keep':('close',1190.,12.)}
    if kind not in settings or duration_s!=350.:
        raise ValueError('Original selective mechanism and complete350s duration required')
    if (domain.responder_id!='traffic/20' or domain.base_preferences!=tuple(('traffic/'+str(i),9.) for i in range(24))
            or scope['actor_lanes']!=[i//8 for i in range(24)] or scope['maximum_own_speed_mps']!=13.):
        raise ValueError('Intended24actor/traffic20/base9/13mps source domain required')
    mode,responder_start,own_limit=settings[kind]
    world=deepcopy(template)
    world.update(name='response_c31_design_'+kind,lanes=3,ego_lane=1,lane_change_permitted=True,loop=False,
        start_distance=1000.,speed_limit=own_limit,ego_initial_speed_mps=0.,lead_vehicle=dict(enabled=False))
    world.pop('start_t',None);world.pop('driver_signal_probe_lane',None);world.pop('driver_signal_probe_station_m',None)
    actors=[]
    for i in range(24):
        actors.append(dict(enabled=True,reaction='idm',lane=i//8,start_distance_m=2300.+250.*(i%8),travel_direction='same',
            speed_profile=dict(type='constant',speed_mps=9.),gap_response_mode=mode if i==20 else 'off',
            gap_response_delta_speed_mps=domain.bounds.delta_mps,gap_response_delay_s=domain.bounds.delay_s,
            gap_response_rate_mps2=domain.bounds.rate_mps2,gap_response_jerk_mps3=domain.bounds.jerk_mps3,
            gap_response_range_m=domain.bounds.range_m,idm_max_accel_mps2=scope['actor_idm_max_accel_mps2'][i],
            idm_comfortable_decel_mps2=scope['idm_comfortable_decel_mps2'],idm_min_gap_m=scope['idm_min_gap_m'],
            idm_time_headway_s=scope['idm_time_headway_s']))
    actors[20]['start_distance_m']=responder_start
    if kind=='coupled_keep':
        # Ego catches a real constant-base own-lane lead during the source
        # window. A real target-lane follower later encounters the responder's
        # slowing body. No actor schedule, removal, teleport or forced state.
        actors[8]['start_distance_m']=1200.
        actors[9]['start_distance_m']=900.
        actors[19]['start_distance_m']=1090.
    world['traffic_actors']=actors
    future=duration_s+ORIGINAL_POLICY['horizon_s']
    own_margin=math.hypot(scope['own_body_length_m'],scope['body_width_m'])/2+scope['own_station_error_m']
    actor_margin=math.hypot(scope['actor_body_length_m'],scope['body_width_m'])/2+scope['actor_station_error_m']
    own_end=world['start_distance']+scope['maximum_own_speed_mps']*future+own_margin
    required=max(own_end,*(a['start_distance_m']+cap*future+actor_margin for a,cap in zip(actors,scope['actor_speed_upper_mps'])))
    length=100.*math.ceil(required/100.)+100.
    world['segments']=[dict(type='straight',length=length)]
    root=world['route_topology']['root_road_id'];road=world['route_topology']['roads'][root]
    if len(road['sections'])!=1:raise ValueError('Original single uniform root section required')
    road.pop('segments',None);road['sections'][0].update(start_m=0.,end_m=length)
    connections=world['route_topology']['connections']
    if len(connections)!=1 or connections[0]['from_road']!=root:
        raise ValueError('Original single root-to-exit topology required')
    connection=connections[0];station=100.*math.ceil(own_end/100.)+500.
    connection.update(from_station_m=station,decision_station_m=station-100.)
    for area in world['route_topology'].get('no_cross_areas',[]):
        if area['road']==root:area.update(start_m=station-100.,end_m=station)
    parent={k:deepcopy(scope[k]) for k in ('physics_step_s','maximum_own_speed_mps','actor_lanes','actor_speed_upper_mps',
        'own_body_length_m','actor_body_length_m','body_width_m','own_station_error_m','actor_station_error_m')}
    parent.update(origin_lane=1,target_lane=2,lane_count=3,horizon_s=12.)
    proof=laboratory_world(world,dict(truth_branch=mode),dict(duration_s=duration_s),parent,domain,
        tuple(scope['actor_lanes']),scope)
    return world,dict(schema='response_design_scene_readiness_v1',status='PROSPECTIVE_INPUTS_ONLY',kind=kind,
        duration_s=duration_s,root_bounds=proof,maximum_supported_ego_end_m=own_end,
        connection_station_m=station,actual_episode_role_verified=False,actual_maneuver_verified=False,
        model_qualification_issued=False,dense_traffic_claim=False)


def export_design_worlds(template_path,specification_path,output,domain,scope):
    """Write new source-bound assets only; never launch or freeze a campaign."""
    import json
    import yaml
    from tools.export_connected_drive import export
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    template=yaml.safe_load(Path(template_path).read_bytes());result={}
    for kind in ('behind_recovery','ahead_departure','coupled_keep'):
        world,readiness=compose_design_world(template,kind,domain,scope)
        track=out/(kind+'.yml');track.write_text(yaml.safe_dump(world,sort_keys=False))
        assets=export(track,specification_path,out/(kind+'-assets'),requested=False)
        (out/(kind+'-readiness.json')).write_text(json.dumps(readiness,indent=2)+'\n')
        result[kind]=dict(assets=assets,readiness=readiness)
    # Exact shared physical input for its positive/off comparison.
    result['off_no_request']=deepcopy(result['behind_recovery'])
    return result
