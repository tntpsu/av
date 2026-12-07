"""Camera command algebra uses its estimate; tracking quality uses actual position."""
import json
import h5py,numpy as np
from tools import lane_change_analysis as lc


def test_camera_reference_replay_and_physical_grader_are_independent(tmp_path):
    p=tmp_path/'camera.h5';n=5
    with h5py.File(p,'w') as f:
        arrays={lc.F_TARGET:[2,2,1,1,1],lc.F_REF_CT:[.02]*n,lc.F_REF_OFF:[1.8]*n,lc.F_RFO:[2.0]*n,
                lc.F_TIME:[0.,.05,.1,.15,.2],'control/steering':[0.]*n}
        for k,v in arrays.items():f[k]=np.array(v)
        f.create_dataset(lc.F_REF_SRC,data=['camera_lane_map_context_change_path']*n,dtype=h5py.string_dtype())
        f.create_dataset('control/lane_feedback_json',data=[json.dumps({'state':{'road_offset_right_m':1.82}})]*n,dtype=h5py.string_dtype())
        r=lc.reference_replay(f)
        assert r['status']=='ok' and r['n_bad']==0
        assert np.allclose(lc._graded_path_error(f,n),.2)
        graded,info=lc.scored_at_car_series(f,np.ones(n)*9.,mode='planner_reference')
        assert info['substituted_frames']==3
        assert np.allclose(graded[2:],.2)
        del f['control/lane_feedback_json']
        assert lc.reference_replay(f)['n_bad']==n
        assert np.allclose(lc._graded_path_error(f,n),.2)
        del f[lc.F_RFO]
        graded,_=lc.scored_at_car_series(f,np.ones(n)*9.,mode='planner_reference')
        assert np.isnan(graded[2:]).all()


def test_legacy_reference_and_grading_stay_unchanged(tmp_path):
    with h5py.File(tmp_path/'legacy.h5','w') as f:
        for k,v in {lc.F_TARGET:[2,1,1],lc.F_REF_CT:[.03]*3,lc.F_REF_OFF:[1.8]*3,lc.F_RFO:[1.83]*3,lc.F_TIME:[0.,.05,.1]}.items():f[k]=np.array(v)
        assert lc.reference_replay(f)['status']=='ok'
        assert np.allclose(lc._graded_path_error(f,3),.03)



def test_camera_tracking_overhead_uses_direct_physics_for_actual_pose_and_planned_path(tmp_path,monkeypatch):
    from tests.test_physics_clock import snapshot
    from tools import pose_clock as pc
    n=80;epochs=10+np.arange(n)*.04;render=epochs+.013
    p=tmp_path/'rates.h5'
    with h5py.File(p,'w') as f:
        arrays={lc.F_TARGET:np.ones(n),lc.F_REF_CT:np.full(n,.02),lc.F_REF_OFF:np.sin(epochs),
            lc.F_RFO:np.sin(epochs)+.2,lc.F_TIME:render,'control/steering':np.zeros(n),
            'vehicle/speed':np.full(n,10.),'vehicle/unity_frame_count':np.arange(n)+300,
            'vehicle/position':np.column_stack([np.sin(epochs)+.2,np.zeros(n),epochs*10]),
            lc.F_DUR:np.full(n,5.),lc.F_LEN:np.full(n,50.)}
        for k,v in arrays.items():f[k]=v
        f.create_dataset(lc.F_STATE,data=['changing']*n,dtype=h5py.string_dtype())
        f.create_dataset(lc.F_REF_SRC,data=['camera_lane_map_context_change_path']*n,dtype=h5py.string_dtype())
        f.create_dataset('vehicle/physics_clock_json',data=[snapshot('vehicle',-1,300+i,float(t),simulation_time_s=float(t+.013)) for i,t in enumerate(epochs)],dtype=h5py.string_dtype())
        f.create_dataset(lc.SNAPSHOT,data=[json.dumps({'trajectory':{'lane_reference_source':'camera_lane_map_context'},'behavior':{'lane_change':{'tracking_overhead_ratio':.5}}})],dtype=h5py.string_dtype())
        # Reject reliance on the inferred legacy grid: direct metadata is the only new-source rate clock.
        monkeypatch.setattr(pc,'pose_clock',lambda *args:dict(clock='render_stamp',t=None))
        seen=[]
        from tools import lane_compliance
        real=lane_compliance.lateral_rates
        def capture(t,x):
            seen.append(np.asarray(t));return real(t,x)
        monkeypatch.setattr(lane_compliance,'lateral_rates',capture)
        report=lc.tracking_overhead(f)
        assert report['status']=='ok'
        assert report['path_rate_clock']=='direct_native_physics'
        assert report['car_rate_clock_label']=='direct native physics metadata'
        assert len(seen)==2
        assert all(np.allclose(t,epochs,rtol=0,atol=1e-9) for t in seen)
