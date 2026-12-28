from pathlib import Path
from types import SimpleNamespace
import sys,types
import numpy as np,pytest,h5py
C=(Path(__file__).resolve().parent/'repo').resolve();sys.path.insert(0,str(C))
pkg=types.ModuleType('av_stack');pkg.__path__=[str(C/'av_stack')];sys.modules.setdefault('av_stack',pkg)
import tools.exit_execution as execution
import body_lead_coverage_measured_v3 as corrected

@pytest.mark.parametrize('center',[0.,-2.220446049250313e-16,2.220446049250313e-16])
def test_native_reader_uses_computed_lane_center_without_demanding_exact_zero(monkeypatch,center):
    f={
        'vehicle/position':np.array([[2.+center,0.,10.],[2.+center,0.,20.]]),
        'vehicle/rotation':np.array([[0.,0.,0.,1.]]*2),
        'control/lane_change_state':np.array([b'changing']*2),
        'control/target_lane_index':np.array([2,2]),
        'vehicle/radar_fwd_target_lane_index':np.array([-1,-1]),
        'vehicle/radar_fwd_target_lane_offset_m':np.array([center,center]),
        'vehicle/radar_fwd_detected':np.array([1.,1.]),
        'vehicle/radar_fwd_track_age_ms':np.array([0.,0.])}
    class File:
        def __enter__(self):return f
        def __exit__(self,*a):pass
    monkeypatch.setattr(h5py,'File',lambda *a:File())
    root=SimpleNamespace(segments=[SimpleNamespace(curvature_right_per_m=0,end_m=100.)],
        frame=lambda s:SimpleNamespace(point=np.zeros(3),right=[1,0,0],tangent=[0,0,1]),
        road=SimpleNamespace(section=lambda s:SimpleNamespace(layout=lambda s:{0:(-3.6,3.6),1:(center,3.6),2:(3.6,3.6)})))
    monkeypatch.setattr(execution,'recorded_network',lambda f:SimpleNamespace(
        topology=SimpleNamespace(root_road_id='main'),curves={'main':root}))
    report={'forecasts':[dict(frame=i,source_time_s=t,role='executed_continuation',scored_points=5)
        for i,t in enumerate([1.,1.5])]}
    assert corrected.from_recording('mock',report,{0,1})['pass_coverage']
