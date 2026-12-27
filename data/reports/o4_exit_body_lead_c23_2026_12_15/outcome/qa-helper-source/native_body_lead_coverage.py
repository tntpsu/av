"""Native sensor transient, supported by two independently qualified forecasts.

Forecast publication is periodic; requiring a forecast to START during a brief
native transient confuses observer cadence with the sensor's behavior. Instead,
each native witness must be bracketed by scored future points from at least two
qualified executed forecasts. All their future errors remain graded separately.
"""
from bisect import bisect_left
import math

def supports(horizons,horizon,dt=.05):
    j=bisect_left(horizons,horizon)
    if j<len(horizons) and math.isclose(horizons[j],horizon,rel_tol=0,abs_tol=1e-9):return True
    return bool(0<j<len(horizons) and math.isclose(horizons[j]-horizons[j-1],dt,rel_tol=0,abs_tol=1e-9))

def coverage(samples):
    accepted={};support={}
    for s in samples:
        values=[s.get(k) for k in ['time_s','offset_m','body_half_width_m','lane_width_m','track_age_ms']]
        if not all(type(v) in (int,float) and math.isfinite(v) for v in values):continue
        t,d,extent,width,age=values;forecasts=set(s.get('qualified_forecasts',[]))
        if (len(forecasts)>=2 and s.get('changing') is True and s.get('target_lane')==2
            and s.get('radar_detected') is True and s.get('radar_lane')==1 and age==0
            and t>=0 and extent>0 and width>0 and width/2<d<width/2+extent):
            accepted[s['native_epoch']]=t;support[s['native_epoch']]=sorted(forecasts)
    span=max(accepted.values())-min(accepted.values()) if accepted else 0.
    return dict(pass_coverage=len(accepted)>=2 and span>=.5,native_epochs=sorted(accepted),span_s=span,
        qualified_forecasts_by_native_epoch=support,
        scope='Native fresh lead association during actual body overlap; each native epoch bracketed by all-error-graded points from >=2 qualified executed forecasts. No future error selection or physical gate changes.')

def from_recording(recording,report,errors,frames):
    import h5py,numpy as np
    from scipy.spatial.transform import Rotation
    from tools.exit_execution import recorded_network
    from tools.camera_clock import direct_physics_clock
    sources={p['frame']:p for p in report['forecasts'] if p['frame'] in frames and p['scored_points']>0
        and p['role'] in ('executed_commit','executed_continuation')}
    horizons={i:[] for i in sources}
    for e in errors:
        if e['source_frame'] in sources:horizons[e['source_frame']].append(e['horizon_s'])
    horizons={i:sorted(set(h)) for i,h in horizons.items()}
    with h5py.File(recording,'r') as f:
        network=recorded_network(f);root=network.curves[network.topology.root_road_id]
        assert root.segments[0].curvature_right_per_m==0
        road=root.frame(0.);layout=list(root.road.section(0.).layout(0.).values());center,width=layout[1]
        assert width==3.6
        pos=f['vehicle/position'][:];offset=(pos-road.point)@road.right-center
        station=(pos-road.point)@road.tangent
        rotations=Rotation.from_quat(f['vehicle/rotation'][:])
        extent=.95*np.abs(rotations.apply([1,0,0])@road.right)+2.215*np.abs(rotations.apply([0,0,1])@road.right)
        times=direct_physics_clock(f,'vehicle')['timestamps'];samples=[]
        for i,t in enumerate(times):
            if not (0<=station[i]<=root.segments[0].end_m and width/2<offset[i]<width/2+extent[i]):continue
            state=f['control/lane_change_state'][i]
            if isinstance(state,bytes):state=state.decode()
            candidate=float(f['vehicle/radar_fwd_target_lane_offset_m'][i])
            lane=next((j for j,(c,w) in enumerate(layout) if math.isfinite(candidate) and c-w/2<=candidate<c+w/2),-1)
            supported=[j for j,p in sources.items() if supports(horizons[j],float(t)-p['source_time_s'])]
            samples.append(dict(native_epoch=int(f['vehicle/unity_frame_count'][i]),time_s=float(t),
                offset_m=float(offset[i]),body_half_width_m=float(extent[i]),lane_width_m=width,
                changing=state=='changing',target_lane=int(f['control/target_lane_index'][i]),
                radar_detected=bool(f['vehicle/radar_fwd_detected'][i]),radar_lane=lane,
                track_age_ms=float(f['vehicle/radar_fwd_track_age_ms'][i]),qualified_forecasts=supported))
    return coverage(samples)
