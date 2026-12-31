"""Read the native lane-table contract without inventing driver preferences."""
import numpy as np
from behavior.lane_change import LaneTraffic


def native_lane_traffic(f,frame,lane_count):
    if type(lane_count) is not int or lane_count < 1:
        raise ValueError('Declared lane count required')
    pairs=(('gtLaneLeaderGapM','lane_traffic_leader_gap_m'),
           ('gtLaneLeaderSpeedMps','lane_traffic_leader_speed_mps'),
           ('gtLaneFollowerGapM','lane_traffic_follower_gap_m'),
           ('gtLaneFollowerSpeedMps','lane_traffic_follower_speed_mps'))
    data={}
    for key,field in pairs:
        path='vehicle/'+field
        if path not in f:raise ValueError('Incomplete original lane traffic source')
        a=np.asarray(f[path][frame],float)
        if a.ndim!=1 or len(a)<lane_count or not np.isfinite(a).all() or np.any(a[:lane_count]<-1):
            raise ValueError('Incomplete original lane traffic source')
        data[key]=a[:lane_count].tolist()
    for side in ('Leader','Follower'):
        if any(g>=0 and v<0 for g,v in zip(data['gtLane'+side+'GapM'],data['gtLane'+side+'SpeedMps'])):
            raise ValueError('Present native vehicle has no measured speed')
    path='vehicle/lane_traffic_desired_speed_schema'
    version=f[path][frame] if path in f else 0
    if not np.isfinite(version) or version!=int(version) or int(version) not in (0,1):
        raise ValueError('Unsupported recorded lane traffic desired-speed schema')
    if int(version)==1:
        data['gtLaneDesiredSpeedSchema']=1
        for side in ('Leader','Follower'):
            path='vehicle/lane_traffic_'+side.lower()+'_desired_speed_mps'
            if path not in f:raise ValueError('Claimed driver preference source is incomplete')
            values=np.asarray(f[path][frame],float)
            if values.ndim!=1 or len(values)<lane_count or not np.isfinite(values).all():
                raise ValueError('Invalid recorded driver preferences')
            data['gtLane'+side+'DesiredSpeedMps']=values[:lane_count].tolist()
        LaneTraffic.from_gt_lane_table(data,range_offset_m=0.)
    return data
