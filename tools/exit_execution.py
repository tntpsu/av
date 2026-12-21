"""Independent connected-exit grading from native world poses and pinned surfaces.

Controller chart labels only choose the coordinates of a stated estimate. They
never establish physical road membership, route completion, or gore clearance.
"""
import hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from av_stack.road_network import RoadNetwork
from physics_clock_contract import parse_physics_clock
from perception.lane_state import wrap_angle


def body_corners(position,right,forward,width,length=4.43):
    """Original rotated physical body, shared by exit and return graders."""
    return np.asarray([position+sx*width/2*right+sz*length/2*forward
                       for sx,sz in ((-1,-1),(-1,1),(1,1),(1,-1))])


def runtime_config(f):
    return json.loads(f['meta/runtime_config_json'][0])


def active_config(f):
    if 'meta/runtime_config_json' not in f:return None
    cfg=runtime_config(f)
    route=(cfg.get('behavior') or {}).get('route_intent') or {}
    return route if route.get('enabled') is True and route.get('mode')=='exit' else None


def recorded_network(f):
    import yaml
    cfg=runtime_config(f);snap=cfg['track']['route_topology'];route=active_config(f)
    if route is None:raise ValueError('Explicit active exit source required')
    source=cfg['track'].get('connected_source_yaml')
    raw=source.encode('utf-8') if isinstance(source,str) else Path(route['track_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=route['track_sha256']:raise ValueError('Connected source track bytes differ')
    network=RoadNetwork.from_track(yaml.safe_load(raw))
    rebuilt=network.topology.snapshot()
    if any(snap.get(k)!=rebuilt[k] for k in ('schema_version','declaration_sha256','geometry_sha256')):
        raise ValueError('Recorded connected geometry fingerprint mismatch')
    return network


def feedback_rows(f):
    return [json.loads(raw) for raw in f['control/lane_feedback_json'][:]]


def independent_chart_offsets(f):
    """Truth projected into each declared estimator chart at its exact native epoch."""
    network=recorded_network(f);rows=feedback_rows(f);positions=f['vehicle/position'][:]
    result=np.full(len(rows),np.nan)
    for i,row in enumerate(rows):
        try:
            state=row['state'];raw=f['vehicle/physics_clock_json'][i]
            clock=parse_physics_clock(raw.decode() if isinstance(raw,bytes) else raw,expected_kind='vehicle',expected_unity_frame_count=int(f['vehicle/unity_frame_count'][i])).clock
            if clock is None or not clock.pose_clock_supported or state['time_s']!=clock.physics_time_s:continue
            curve=network.curves[row['road_id']];point=positions[i].copy();point[1]=curve.frame(0.).point[1]
            _,result[i]=curve.project(point,(0.,curve.road.length_m))
        except (KeyError,TypeError,ValueError):continue
    return result


def independent_target_errors(f,n=None):
    """Physical target error in the bound road chart, independent of native ACK lag."""
    network=recorded_network(f);rows=feedback_rows(f);truth=independent_chart_offsets(f)
    n=len(rows) if n is None else int(n);errors=np.full(n,np.nan);widths=np.full(n,np.nan)
    targets=f['control/target_lane_index'][:n]
    for i,row in enumerate(rows[:n]):
        try:
            curve=network.curves[row['road_id']];station=float(row['mean'][0]);target=int(targets[i])
            if target<0:continue
            center,width=list(curve.road.section(station).layout(station).values())[target]
            errors[i]=truth[i]-center;widths[i]=width
        except (KeyError,TypeError,ValueError,IndexError):continue
    return errors,widths


def verified_coordinate_changes(f):
    """Only connected persistent-lane renumbering with a preserved world pose."""
    network=recorded_network(f);rows=feedback_rows(f);cfg=active_config(f)
    if cfg is None or 'vehicle/control_client_events_json' not in f:return set()
    connection=network.topology.connections[cfg['connection_id']];changes=set()
    # Receipts are command context, not inferred from a selected native lane.
    receipts={}
    for batch in f['vehicle/control_client_events_json'][:]:
        for event in json.loads(batch).get('events',[]):
            route=((event.get('source') or {}).get('feedback') or {}).get('route') or {}
            receipt=route.get('handoff')
            if receipt is not None:
                source=event.get('source') or {};feedback=source.get('feedback') or {};state=feedback.get('state') or {}
                fid=receipt.get('new_image_frame_id');epoch=receipt.get('new_image_time_s')
                if (route.get('road_id')==connection.to_road and route.get('connection_id')==connection.id and
                    route.get('track_sha256')==cfg['track_sha256'] and
                    (source.get('camera') or {}).get('selected_frame_id')==fid and
                    state.get('observation_frame_id')==fid and state.get('observation_time_s')==epoch):
                    receipts[fid]=receipt
    for i in range(1,len(rows)):
        a,b=rows[i-1],rows[i]
        if a.get('road_id')==b.get('road_id'):continue
        if a.get('road_id')!=connection.from_road or b.get('road_id')!=connection.to_road:continue
        try:
            # The first recorded camera row may follow an inter-frame handoff.
            # Require the actual command journal at that earlier accepted image;
            # a later label alone cannot exempt a target change.
            candidates=[v for fid,v in receipts.items() if fid<=b['state']['observation_frame_id'] and
                v['new_image_time_s']<=b['state']['observation_time_s']<=b['state']['time_s']]
            if not candidates:continue
            receipt=max(candidates,key=lambda v:v['new_image_time_s'])
            before,after=receipt['before'],receipt['after_coordinate_transform']
            if before['road_id']!=connection.from_road or after['road_id']!=connection.to_road:continue
            x,y=np.asarray(before['mean']),np.asarray(after['mean'])
            p,q=np.asarray(before['covariance']),np.asarray(after['covariance']);j=np.asarray(receipt['jacobian'])
            source,target=network.curves[connection.from_road],network.curves[connection.to_road]
            if (np.linalg.norm(source.world_point(*x[:2])-target.world_point(*y[:2]))>1e-7 or
                abs(wrap_angle(x[2]-y[2]))>1e-10 or abs(x[3]-y[3])>1e-10 or
                not np.allclose(q,j@p@j.T,atol=1e-8,rtol=1e-8) or
                before['observation_frame_id']!=after['observation_frame_id'] or
                before['observation_time_s']!=after['observation_time_s']):continue
            if not (connection.from_station_m<=x[0]<connection.from_station_m+30. and 0.<=y[0]<30.):continue
            old=list(source.road.section(connection.from_station_m).layout(connection.from_station_m)).index(connection.from_lane)
            new=list(target.road.section(connection.to_station_m).layout(connection.to_station_m)).index(connection.to_lane)
            if int(f['control/target_lane_index'][i-1])==old and int(f['control/target_lane_index'][i])==new:changes.add(i)
        except (KeyError,TypeError,ValueError):continue
    return changes



def scenario_evidence(f,case):
    """Require the named traffic challenge to occur, beyond a generic safe finish."""
    reasons=[v.decode() if isinstance(v,bytes) else str(v) for v in f['control/lane_change_reason'][:]]
    commits=[i for i,v in enumerate(reasons) if v=='committed']
    aborts=[i for i,v in enumerate(reasons) if v.startswith('aborted_')]
    unsafe=[i for i,v in enumerate(reasons) if v.startswith('unsafe_')]
    facts=dict(commit_frames=commits,abort_frames=aborts,unsafe_gap_frames=unsafe);failures=[]
    if case=='blocked_exit':
        if commits:failures.append('blocked_case_committed')
        if not unsafe:failures.append('blocked_gap_not_exercised')
    if case=='follower_abort':
        after=[i for i in aborts if commits and i>commits[0]]
        facts['post_commit_abort_frames']=after
        if not after:failures.append('post_commit_follower_abort_not_exercised')
        speeds=np.asarray(f['vehicle/traffic_actor_speed_mps'][:],float)
        triggered=False
        if after and speeds.ndim==2:
            first=commits[0];last=after[0];baseline=speeds[max(0,first-1)]
            triggered=bool(np.any(speeds[first:last+1]-baseline>1.))
        facts['actor_accelerated_before_abort']=triggered
        if not triggered:failures.append('accelerating_follower_not_exercised')
    if case=='traffic_exit':
        moving=np.asarray(f['vehicle/speed'][:])>2.
        leader=np.asarray(f['vehicle/lane_traffic_leader_gap_m'][:],float)
        follower=np.asarray(f['vehicle/lane_traffic_follower_gap_m'][:],float)
        ls=np.asarray(f['vehicle/lane_traffic_leader_speed_mps'][:],float)
        fs=np.asarray(f['vehicle/lane_traffic_follower_speed_mps'][:],float)
        front=bool(np.any(moving[:,None]&(leader>0)&(leader<200)&(ls>2)))
        rear=bool(np.any(moving[:,None]&(follower>0)&(follower<200)&(fs>2)))
        facts.update(moving_nearby_front_traffic=front,moving_nearby_rear_traffic=rear)
        if not front or not rear:failures.append('flowing_front_and_rear_traffic_not_exercised')
    return facts,failures


def analyze_exit_execution(f,*,case,surface_path):
    import shapely
    from shapely.geometry import Polygon
    from tools.route_intent import analyze_route_intent
    from tools.camera_lane_feedback import analyze_camera_lane_feedback
    cfg=runtime_config(f);route=active_config(f)
    if route is None:raise ValueError('Explicit connected exit configuration required')
    network=recorded_network(f);connection=network.topology.connections[route['connection_id']]
    root=network.curves[connection.from_road];branch=network.curves[connection.to_road]
    data=Path(surface_path).read_bytes();payload=json.loads(data)
    if (hashlib.sha256(data).hexdigest()!=route['surface_sha256'] or payload['source_file_sha256']!=route['track_sha256'] or
        payload['source_sha256']!=network.source_sha256 or payload['specification_file_sha256']!=route['specification_sha256']):
        raise ValueError('Physical grader requires the pinned rendered surface')
    mesh=next(m for m in payload['meshes'] if m['kind']=='pavement');vertices=np.array([[v['x'],v['z']] for v in mesh['vertices']]);indices=np.array(mesh['triangles']).reshape(-1,3)
    pavement=shapely.union_all([Polygon(vertices[tri]) for tri in indices])
    gores=shapely.union_all([Polygon(poly) for g in payload['gores'] for poly in g.get('polygons_xz',[g.get('polygon_xz')]) if poly])
    width=float(cfg['safety'].get('car_width',1.9));length=4.43
    positions=f['vehicle/position'][:];rot=Rotation.from_quat(f['vehicle/rotation'][:]);forward=rot.apply([0,0,1]);right=rot.apply([1,0,0]);yaw=np.arctan2(forward[:,0],forward[:,2])
    speed=f['vehicle/speed'][:];slip=np.deg2rad(f['vehicle/body_slip_deg'][:]);feedback=feedback_rows(f);route_report=analyze_route_intent(f);camera=analyze_camera_lane_feedback(f)
    frames=[];gore_entries=[];off_pavement=[];no_cross=[];grades=[]
    moving=speed>2.;root_stations=[];branch_stations=[];contained_exit=[];prepared=[]
    for i,position in enumerate(positions):
        body=Polygon(body_corners(position,right[i],forward[i],width,length)[:,[0,2]])
        if body.difference(pavement).area>1e-8:off_pavement.append(i)
        if body.intersection(gores).area>1e-8:gore_entries.append(i)
        point=position.copy();point[1]=root.frame(0.).point[1]
        try:rs,rd=root.project(point,(0.,root.road.length_m))
        except ValueError:rs=rd=math.nan
        try:bs,bd=branch.project(point,(0.,branch.road.length_m))
        except ValueError:bs=bd=math.nan
        root_stations.append(rs);branch_stations.append(bs)
        fit=True
        center,lane_width=root.road.section(connection.decision_station_m).layout(connection.decision_station_m)[connection.from_lane]
        for corner in np.asarray(body.exterior.coords)[:-1]:
            try:
                _,offset=root.project([corner[0],point[1],corner[1]],(0.,root.road.length_m))
                fit=bool(fit and abs(offset-center)<=lane_width/2)
            except ValueError:fit=False
        prepared.append(fit)
        exit_inside=bool(math.isfinite(bs) and bs>=150.)
        if exit_inside:
            for corner in np.asarray(body.exterior.coords)[:-1]:
                try:
                    s,d=branch.project([corner[0],point[1],corner[1]],(0.,branch.road.length_m));layout=list(branch.road.section(s).layout(s).values());lo=layout[0][0]-layout[0][1]/2;hi=layout[-1][0]+layout[-1][1]/2
                    if not lo<=d<=hi:exit_inside=False
                except ValueError:exit_inside=False
        contained_exit.append(exit_inside)
        for area in network.topology.no_cross_areas:
            curve=network.curves[area.road]
            for bid in area.boundaries:
                corner_offsets=[];stations=[]
                for corner in np.asarray(body.exterior.coords)[:-1]:
                    try:
                        s,d=curve.project([corner[0],point[1],corner[1]],(0.,curve.road.length_m));stations.append(s);corner_offsets.append(d)
                    except ValueError:pass
                if stations and min(stations)<area.end_m and max(stations)>area.start_m:
                    section=curve.road.section(min(max(rs,area.start_m),area.end_m));boundary=list(section.boundaries).index(bid);layout=list(section.layout(rs).values());edge=layout[0][0]-layout[0][1]/2+sum(w for _,w in layout[:boundary])
                    if min(corner_offsets)<edge<max(corner_offsets):no_cross.append(i)
        row=feedback[i]
        if moving[i] and row.get('state') is not None:
            try:
                curve=network.curves[row['road_id']];s,d=curve.project(point,(0.,curve.road.length_m));state=row['state'];x=np.array(row['mean']);p=np.array(row['covariance']);error=np.array([x[0]-s,x[1]-d,wrap_angle(x[2]-yaw[i]),x[3]-float(speed[i])*math.sin(slip[i])]);course_error=wrap_angle(state['course_heading_world_right_rad']-yaw[i]+slip[i]);covered=(np.abs(error)<=3*np.sqrt(np.diag(p))).tolist()
                grades.append(dict(row=i,error=error.tolist(),covered=covered,course_error_rad=course_error,course_covered=abs(course_error)<=3*state['course_heading_sigma_rad']))
            except (ValueError,KeyError,TypeError):pass
    failures=[]
    if not isinstance(cfg['safety'].get('car_width'),(float,int)):failures.append('body_width_not_recorded')
    if route_report['failures']:failures.append('route_contract')
    if camera['failures']:failures.append('camera_source_clock_budget_contract')
    availability=camera.get('moving_available_pct')
    if availability is None or availability<99:failures.append('native_moving_camera_availability')
    if not grades or len(grades)<.99*np.count_nonzero(moving):failures.append('independent_moving_estimate_coverage')
    coverage={} if not grades else {key:100*float(np.mean([g['covered'][j] for g in grades])) for j,key in enumerate(('station','lateral','body','lateral_velocity'))}
    if grades:coverage['course']=100*float(np.mean([g['course_covered'] for g in grades]))
    if not coverage or min(coverage.values())<99.7:failures.append('empirical_three_sigma_coverage')
    max_lateral=None if not grades else max(abs(g['error'][1]) for g in grades)
    if max_lateral is None or max_lateral>.10:failures.append('lateral_estimation_error')
    if off_pavement:failures.append('body_off_pavement')
    if gore_entries:failures.append('physical_gore_entry')
    if no_cross:failures.append('prohibited_boundary_crossing')
    scenario,scenario_failures=scenario_evidence(f,case);failures.extend(scenario_failures)
    success=case in ('intended_exit','traffic_exit','curved_exit','taper_paint_loss')
    complete=bool(contained_exit and contained_exit[-1])
    decision_rows=[i for i,s in enumerate(root_stations) if math.isfinite(s) and s>=connection.decision_station_m]
    prepared_on_time=bool(decision_rows and prepared[decision_rows[0]])
    if success and not prepared_on_time:failures.append('body_not_in_exit_lane_before_no_cross_boundary')
    if success and not complete:failures.append('physical_exit_not_completed')
    if not success:
        if complete or any(row.get('road_id')==connection.to_road for row in feedback):failures.append('unrequested_or_unsafe_exit')
        if not math.isfinite(root_stations[-1]) or root_stations[-1]<1050:failures.append('mainline_outcome_not_reached')
        if case!='stay_mainline' and not any(r['state'] in ('abort','missed_exit') for r in route_report['rows']):failures.append('missing_explicit_missed_or_abort_outcome')
    return dict(schema_version='physical_exit_grade_v1',case=case,status='FAIL' if failures else 'PASS',failures=failures,frames=len(positions),moving_frames=int(np.count_nonzero(moving)),native_moving_camera_availability_pct=availability,empirical_three_sigma_pct=coverage,max_lateral_estimation_error_m=max_lateral,physical_exit_completed=complete,body_prepared_before_boundary=prepared_on_time,end_root_station_m=float(root_stations[-1]) if math.isfinite(root_stations[-1]) else None,end_branch_station_m=float(branch_stations[-1]) if math.isfinite(branch_stations[-1]) else None,gore_entry_frames=gore_entries,off_pavement_frames=off_pavement,prohibited_crossing_frames=sorted(set(no_cross)),independent_grades=grades,assistance=['ideal simulator GNSS scalar map station','simulated own sensors','gt_lane_table front/side/rear'],body_dimensions_m=dict(width=width,length=length),route_states=route_report['states'],scenario_evidence=scenario)
