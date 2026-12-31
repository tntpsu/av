"""Observed native lead retention, without filtering any future error samples."""
import math

def coverage(samples):
    accepted={}
    for s in samples:
        numbers=[s.get(k) for k in ('time_s','offset_m','body_half_width_m','lane_width_m','track_age_ms')]
        if not all(type(v) in (int,float) and math.isfinite(v) for v in numbers):continue
        t,offset,extent,width,age=numbers
        if (s.get('qualified') is True and s.get('role')=='executed_continuation'
            and s.get('changing') is True and s.get('target_lane')==2
            and s.get('radar_detected') is True and s.get('radar_lane')==1 and age==0.
            and t>=0 and width>0 and extent>0
            and width/2 < offset < width/2+extent):
            accepted[s['frame']]=t
    span=max(accepted.values())-min(accepted.values()) if accepted else 0.
    return dict(pass_coverage=len(accepted)>=2 and span>=.5,
        qualified_source_frames=sorted(accepted),span_s=span,
        scope='Additional native executed body-overlap coverage only; all original whole-drive and future-error gates remain mandatory')

def from_recording(recording,report,frames):
    import h5py,numpy as np
    from scipy.spatial.transform import Rotation
    from tools.exit_execution import recorded_network
    def measured_lane(offset, layout):
        if not math.isfinite(offset):return -1
        return next((i for i,(c,w) in enumerate(layout) if c-w/2 <= offset < c+w/2),-1)
    with h5py.File(recording,'r') as f:
        network=recorded_network(f);root=network.curves[network.topology.root_road_id]
        assert root.segments[0].curvature_right_per_m==0
        road=root.frame(0.);right=np.asarray(road.right);tangent=np.asarray(road.tangent)
        layout=list(root.road.section(0.).layout(0.).values())
        center,width=layout[1]
        assert width==3.6  # source-bound road width; use its actual computed centre
        positions=np.asarray(f['vehicle/position'][:],float)
        rotations=Rotation.from_quat(f['vehicle/rotation'][:])
        extent=.95*np.abs(rotations.apply([1,0,0])@right)+2.215*np.abs(rotations.apply([0,0,1])@right)
        offsets=(positions-road.point)@right;stations=(positions-road.point)@tangent
        rows=[]
        for p in report['forecasts']:
            i=p['frame'];state=f['control/lane_change_state'][i]
            if isinstance(state,bytes):state=state.decode()
            rows.append(dict(frame=i,time_s=p['source_time_s'],role=p['role'],
                qualified=bool(i in frames and p['scored_points']>0 and 0<=stations[i]<=root.segments[0].end_m),
                changing=state=='changing',offset_m=float(offsets[i]-center),body_half_width_m=float(extent[i]),
                lane_width_m=width,target_lane=int(f['control/target_lane_index'][i]),
                radar_lane=measured_lane(float(f['vehicle/radar_fwd_target_lane_offset_m'][i]),layout),
                radar_detected=bool(f['vehicle/radar_fwd_detected'][i]),
                track_age_ms=float(f['vehicle/radar_fwd_track_age_ms'][i])))
    return coverage(rows)
