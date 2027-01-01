"""Prospective component-only scene diagnosis; never qualification or driving.

Uses freshly constructed production ACC/PID/radar owners and the unchanged
identified point-mass/actor models. It omits camera, full native ego physics,
    lateral maneuvers, source transport and native permission. No archived snapshots
or future recordings are loaded. Any favorable result still needs actual drives.
"""
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import argparse, hashlib, json, math, sys

ROOT = Path(__file__).resolve().parents[1]
from av_stack.config import load_config
from behavior.coordinated_prediction import actor_step, predicted_forward_radar
from behavior.exit_yield import YieldActor
from behavior.lane_change import LaneChangeConfig
from behavior.driver_response_model import DriverResponse, ResponseMode, ResponseBounds
from control.radar_sensor import ForwardRadarSensor
from control.longitudinal_plant import PointMassPlant
from tests.acc_closedloop_harness import build_acc_controller, build_longitudinal_controller


def simulate(spec, *, world=None, scope=None):
    cfg = load_config(); lon_cfg = cfg['control']['longitudinal']
    acc = build_acc_controller(cfg); lon = build_longitudinal_controller(cfg)
    lon.seed_speed_filter_on_first_frame = True
    radar = ForwardRadarSensor(gap_alpha=cfg['acc']['gap_alpha'], rate_alpha=cfg['acc']['rate_alpha'],
                               range_offset_m=cfg['acc']['radar_range_offset_m'])
    plant = PointMassPlant(); lane_cfg = LaneChangeConfig.from_config(cfg)
    obs = SimpleNamespace(lane_count=3, lane_width_m=3.6)
    starts = [2300.+250.*(i%8) for i in range(24)]
    starts[20] = spec['responder']
    for index, key in [(8, 'lead'), (9, 'follower'), (10, 'second_follower'),
                       (18, 'target_blocker'), (19, 'target_follower'), (21, 'target_lead')]:
        if key in spec: starts[index] = spec[key]
    if 'own_cluster' in spec:
        assert len(spec['own_cluster'])==8
        starts[8:16]=spec['own_cluster']
    if world is not None:
        starts = [a['start_distance_m'] for a in world['traffic_actors']]
    actors = tuple(YieldActor('traffic/'+str(i), i//8, s, 9., 9., True) for i,s in enumerate(starts))
    driver = DriverResponse(ResponseMode[spec['mode'].upper()], ResponseBounds(1.5,.75,1.,2.,75.))
    s = 1000.; v = 0.; dt = .02; throttle = brake = 0.; active_start = None
    following = [0.]*24; ego_following = 0.; speeds = []; minimum_gap = math.inf
    response_before = response_after = None; estops = 0; roles = set(); diagnostic_samples = []; clearance_samples = []
    for k in range(17501):
        t = k*dt
        if world is not None and 285. <= t <= 305. and k%5==0:
            from behavior.characterization_clearance import BoundedBody,BodyBox,SpeedBox,assess_separation
            own=BoundedBody('ego',s,v,SpeedBox(0.,scope['maximum_own_speed_mps']),
                BodyBox(scope['own_body_length_m'],scope['body_width_m'],scope['own_station_error_m']))
            bodies=tuple(BoundedBody(a.id,a.station_m,a.speed_mps,SpeedBox(0.,cap),
                BodyBox(scope['actor_body_length_m'],scope['body_width_m'],scope['actor_station_error_m']))
                for a,cap in zip(actors,scope['actor_speed_upper_mps']))
            separation=assess_separation(own,bodies,actor_ids=tuple(a.id for a in actors),horizon_s=12.)
            clearance_samples.append(dict(time_s=t,ego_station_m=s,ego_speed_mps=v,
                separated=separation['state']=='kinematically_separated',
                minimum_body_clearance_lower_m=min(a['minimum_body_clearance_lower_m'] for a in separation['actors'])))
        gap = actors[20].station_m-s
        if active_start is None and 60. <= t <= 100. and 3. <= spec['role']*gap <= 72.:
            active_start = t; response_before = actors[20].speed_mps
        active = active_start is not None and t < 330.
        driver.observe(active, 2 if active else -1, 2, True, gap)
        preference = driver.step(9., dt)
        actors = tuple(replace(a, desired_speed_mps=preference) if i==20 else a for i,a in enumerate(actors))
        # Existing native trafficStationContinuous=false: nearest 1m road
        # sample for BOTH ends of each leader/radar gap. Physical actor advance
        # remains continuous; never replace its position with the sensed grid.
        sampled = spec.get('sampled_traffic_station',True)
        project = (lambda value:float(math.ceil(value-.5))) if sampled else float
        sensed = tuple(replace(a,station_m=project(a.station_m)) for a in actors)
        sensed_ego = project(s)
        kinds = []
        for a in sensed:
            ahead = [b for b in sensed if b.lane==a.lane and b.station_m>a.station_m]
            leader = min(ahead, key=lambda b:b.station_m, default=None)
            leader_gap = leader.station_m-a.station_m if leader else math.inf
            ego = a.lane==1 and 0 < sensed_ego-a.station_m < leader_gap
            kinds.append(2 if ego else 1 if leader else 0)
            if leader: minimum_gap = min(minimum_gap, leader_gap-4.43)
            if a.lane==1:minimum_gap = min(minimum_gap, abs(s-a.station_m)-4.43)
        if k%2==0:
            ceiling = (spec['limit_after'] if 'limit_transition_station' in spec and s>=spec['limit_transition_station']
                       else spec.get('limit',12.))
            reading = radar.read_frame(predicted_forward_radar(sensed,sensed_ego,v,0.,0.,3,3.6,1))
            ao = acc.compute_target_speed(v, ceiling, reading,
                                          .04 if cfg['acc'].get('use_measured_dt') else 1/30)
            state = ao.state.value; idm = ao.idm_accel_mps2
            active_acc = state not in ('','FREE_FLOW','DETECTION_LOSS','CUTOUT') or ao.request_estop
            target = min(ceiling,max(0.,ao.target_speed)) if active_acc else ceiling
            routed = bool(lon_cfg.get('acc_idm_accel_routing_enabled') and not lon_cfg.get('acc_idm_accel_routing_shadow_mode',True)
                          and ao.acc_active and (idm<0 or lon_cfg.get('acc_idm_accel_routing_positive')))
            throttle,brake = lon.compute_control(current_speed=v,reference_velocity=target,
                reference_accel=idm if routed else None,reference_accel_is_idm=routed,dt=.04,
                current_curvature=0.,grade_rad=0.,acc_state_code=state,idm_accel_mps2=idm,
                emergency_relax_enabled=bool(lon_cfg.get('acc_idm_accel_routing_emergency_relax_in_estate',False)),
                emergency_decel_floor=lon_cfg.get('acc_idm_accel_routing_emergency_decel_floor',-3.),
                emergency_jerk_max=lon_cfg.get('acc_idm_accel_routing_emergency_jerk_max',4.),
                acc_idm_accel_floor_mode=lon_cfg.get('acc_idm_accel_floor_mode','off'),
                acc_idm_accel_floor_states=tuple(lon_cfg.get('acc_idm_accel_floor_states',()) or ()),
                acc_idm_accel_floor_min_negative=lon_cfg.get('acc_idm_accel_floor_min_negative',0.))
            if ao.request_estop:throttle,brake=0.,1.;estops+=1
        stepped, demands = actor_step(sensed,sensed_ego,v,0.,obs,lane_cfg,dt)
        advanced = tuple(replace(a,station_m=a.station_m+b.speed_mps*dt,speed_mps=b.speed_mps)
                         for a,b in zip(actors,stepped))
        if k in (4000,6000,8000):
            diagnostic_samples.append(dict(time_s=t,ego_speed=v,ego_station=s,response_phase=driver.phase,
                actors=[dict(id=actors[i].id,s=actors[i].station_m,v=actors[i].speed_mps,
                    desired=actors[i].desired_speed_mps,kind=kinds[i],accel=demands[i]) for i in (9,10,19,20,21)]))
        if active:
            speeds.append(v);roles.add(driver.role)
            for i,(a,demand,kind) in enumerate(zip(actors,demands,kinds)):
                if kind==1 and a.desired_speed_mps-a.speed_mps>=.25 and demand<-.05:following[i]+=dt
            if any(kind==2 for kind in kinds):ego_following+=dt
            if response_after is None and t>=active_start+8.:response_after=actors[20].speed_mps
        v=plant.step(v,throttle,brake,0.,dt);s+=v*dt;actors=advanced
    span=max(speeds)-min(speeds) if speeds else 0.
    return dict(spec=spec,activation_time_s=active_start,observed_component_roles=sorted(roles),
        responder_speed_change_8s=None if response_after is None else response_after-response_before,
        actor_following_response_s=following,actor_following_ego_s=ego_following,active_ego_speed_span_mps=span,
        coupled_component_exercised=max(following)>=.5 and ego_following>=.5 and span>=.25,
        minimum_actual_body_gap_m=minimum_gap,estop_control_frames=estops,
        diagnostic_samples=diagnostic_samples, clearance_samples=clearance_samples,
        evidence_scope='prospective_nominal_component_diagnostic_only',actual_drive=False,
        full_native_or_camera_feasibility_proven=False,qualification_credit=False)


def assess_result(result, *, family, coupled, mode, role):
    """Reject unusable prospective inputs without changing maneuver gates."""
    failures=[]
    if result['activation_time_s'] is None or role not in result['observed_component_roles']:
        failures.append('initial_role_signal_opportunity')
    change=result['responder_speed_change_8s']
    sign=role*(1 if mode=='open' else -1)
    if change is None or (abs(change)>.1 if mode=='hold' else sign*change<.25):
        failures.append('response_mechanism_opportunity')
    samples=result['clearance_samples']
    if len(samples)!=201:failures.append('complete_preparation_window')
    separated=[s for s in samples if s['separated']]
    if family=='keep' and separated:failures.append('keep_control_has_clearance')
    if family!='keep' and not separated:failures.append('no_original_full_horizon_clearance')
    if coupled and not result['coupled_component_exercised']:failures.append('coupled_mechanisms_not_exercised')
    if result['estop_control_frames'] or result['minimum_actual_body_gap_m']<=0:
        failures.append('nominal_collision_or_estop')
    return dict(status='PASS' if not failures else 'NOT_MET',failures=failures,
        nominal_clearance_opportunities=len(separated),
        first_clearance_time_s=None if not separated else separated[0]['time_s'],
        actual_driving_or_camera_feasibility_proven=False,qualification_issued=False)


def run(world_manifest, base_plan, output):
    import yaml
    from tools.response_native_input_probe import sha,ref,write
    from tools.response_holdout_qualification import laboratory_context
    from tools.response_native_capture import exclusive_host
    exclusive_host()
    manifest=json.loads(Path(world_manifest).read_bytes());base=json.loads(Path(base_plan).read_bytes())
    if manifest.get('status')!='WORLD_ASSETS_ONLY' or len(manifest['worlds'])!=24 or manifest.get('case_count')!=48:
        raise ValueError('Complete prospective 24-world roster required')
    _,_,scope=laboratory_context(base)
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);rows=[]
    for key,value in manifest['worlds'].items():
        assets=value['assets']
        if sha(assets['track'])!=assets['track_sha256']:raise ValueError('Prospective world changed')
        world=yaml.safe_load(Path(assets['track']).read_bytes())
        case=next(c for c in manifest['cases'] if c['scene_key']==key);coverage=case['coverage_key']
        spec=dict(mode=coverage['truth_branch'],role=coverage['initial_relative_role'],
            responder=world['traffic_actors'][20]['start_distance_m'],limit=world['speed_limit'])
        if len(world['segments'])>1:
            spec.update(limit_transition_station=world['segments'][0]['length'],limit_after=world['segments'][1]['speed_limit'])
        result=simulate(spec,world=world,scope=scope)
        assessment=assess_result(result,family=coverage['family'],coupled=coverage['coupled'],
            mode=coverage['truth_branch'],role=coverage['initial_relative_role'])
        row=dict(scene_key=key,track=ref(assets['track']),coverage_key=coverage,result=result,assessment=assessment)
        write(out/(key+'.json'),row);rows.append(row)
        print(json.dumps(dict(scene_key=key,**assessment)),flush=True)
    report=dict(schema='prospective_independent_feasibility_v1',
        status='PASS' if all(r['assessment']['status']=='PASS' for r in rows) else 'NOT_MET',
        world_manifest=ref(world_manifest),base_plan=ref(base_plan),helper=ref(__file__),
        source_scope='fresh production ACC/PID/radar, identified point mass, native-equivalent actor kernel; sampled station',
        original_clearance_scope=scope,worlds=[dict(scene_key=r['scene_key'],report=ref(out/(r['scene_key']+'.json')),
            assessment=r['assessment']) for r in rows],
        full_native_ego_camera_maneuver_feasibility_proven=False,qualification_issued=False)
    write(out/'feasibility.json',report);return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('world_manifest','base_plan','output'):parser.add_argument('--'+name.replace('_','-'),required=True)
    args=parser.parse_args();result=run(args.world_manifest,args.base_plan,args.output)
    print(json.dumps(dict(status=result['status'],worlds_checked=len(result['worlds']),qualification_issued=False)),flush=True)
    raise SystemExit(0 if result['status']=='PASS' else 3)


if __name__=='__main__':main()

