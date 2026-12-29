"""Independent current native source and actual ordinary-command evidence."""
from pathlib import Path
import json,math
import h5py,numpy as np,yaml


def valid_source(*,station,speed,bound,origin,target,actors,normal,applied,owner,proposal):
    cars=[a for a in actors if a['lane']==target]
    return bool(cars and proposal.get('cap_mps') is None and
        proposal.get('lane_change_authority') is False and
        owner in ('speed_governor','acc') and
        np.float32(normal)==np.float32(applied) and
        all(a['station']<station-bound and
            max(a['speed'],a['desired'])<min(speed,normal) for a in cars) and
        not any(a['lane']==origin and a['station']>=station-bound for a in actors))


def analyze(recording):
    frames=[];failures=[]
    with h5py.File(recording,'r') as f:
        cfg=json.loads(f['meta/runtime_config_json'][0]);track=yaml.safe_load(cfg['track']['connected_source_yaml'])
        lanes=[a['lane'] for a in track['traffic_actors'] if a.get('enabled',True)]
        rows=[json.loads(x) for x in f['control/route_intent_json'][:]]
        feedback=[json.loads(x) for x in f['control/lane_feedback_json'][:]]
        for i,row in enumerate(rows):
            y=row.get('yield_plan') or {}
            if y.get('reason')!='ordinary_motion_opens_gap':continue
            actors=[dict(lane=lane,station=float(f['vehicle/traffic_actor_station_m'][i,j]),
                speed=float(f['vehicle/traffic_actor_speed_mps'][i,j]),
                desired=float(f['vehicle/traffic_actor_desired_speed_mps'][i,j])) for j,lane in enumerate(lanes)]
            owner=f['control/final_longitudinal_owner_code'][i]
            if isinstance(owner,bytes):owner=owner.decode()
            cam=feedback[i]
            good=(int(f['vehicle/lane_traffic_desired_speed_schema'][i])==1 and
                valid_source(station=float(cam['mean'][0]),speed=float(f['vehicle/speed'][i]),
                bound=1.+3*math.sqrt(cam['covariance'][0][0]),origin=1,target=2,
                actors=actors,normal=y['normal_target_mps'],
                applied=float(f['control/final_longitudinal_target_mps'][i]),
                owner=owner,proposal=y))
            if not good:failures.append('ordinary_source_or_actual_command:'+str(i))
            frames.append(i)
    if not frames:failures.append('ordinary_flow_not_exercised')
    return dict(status='NOT_MET' if failures else 'PASS',failures=failures,
        actual_ordinary_source_frames=frames,scope='Current native source and actual normal-command proof only; every original whole-drive/model/replay gate remains',follower_hazard_coverage=False)
