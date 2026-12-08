"""Connected targets are graded from world pose, not a global lane count or label."""
import json
import numpy as np
import h5py,pytest
from tests.test_exit_runtime import assets,runtime
from tests.test_lane_compliance import _write
from tests.test_physics_clock import snapshot
from tools.lane_compliance import compute_lane_compliance,score_lane_compliance


@pytest.mark.parametrize('offset,passes',[(.07,True),(1.2,False)])
def test_single_lane_exit_uses_its_geometry_and_still_penalizes_real_departure(assets,tmp_path,offset,passes):
    r=runtime(assets);n=700;path=_write(tmp_path/'branch.h5',n=n,target=np.zeros(n),sel_lane=0,speed=6.)
    with h5py.File(path,'r+') as f:
        t=f['vehicle/unity_time'][:];station=50.+6.*t
        cfg=assets[0].copy();cfg['track']=dict(route_topology=r.snapshot(),connected_source_yaml=r.track_yaml_source)
        f.create_dataset('meta/runtime_config_json',data=[json.dumps(cfg)])
        f.create_dataset('ground_truth/lane_count',data=np.r_[np.full(5,3),np.ones(n-5)])
        f.create_dataset('ground_truth/lane_width_m',data=np.full(n,3.6))
        f['ground_truth/selected_lane_center_offset_road_frame'][:]=0.
        f.create_dataset('vehicle/position',data=[r.network.curves['exit'].world_point(s,offset) for s in station])
        f.create_dataset('vehicle/unity_frame_count',data=np.arange(n)+300)
        f.create_dataset('vehicle/physics_clock_json',data=[snapshot('vehicle',-1,300+i,float(v)) for i,v in enumerate(t)])
        # A perfect controller label/estimate cannot erase the actual error.
        f.create_dataset('control/lane_feedback_json',data=[json.dumps(dict(road_id='exit',mean=[float(s),0.,0.,0.],state=dict(time_s=float(v)))) for s,v in zip(station,t)])
    result=compute_lane_compliance(path);score=score_lane_compliance(result)
    assert result['n_changes']==0
    assert (score['score']>=95)==passes
    assert result['ct_target_abs_p95_m']==pytest.approx(offset,abs=1e-7)


@pytest.mark.parametrize('defect',[None,'capture','track','covariance','old_image'])
def test_interframe_handoff_receipt_precedes_first_recorded_branch_image(assets,tmp_path,defect):
    from copy import deepcopy
    from tests.test_exit_writers import fixture
    from perception.junction_feedback import json_value
    from tools.exit_execution import verified_coordinate_changes
    owner,raw,meta=fixture(assets,'lmpc',branch=True);r=owner._exit_route_runtime
    source=json_value(r.estimator.snapshot(10.));route=deepcopy(r.command_context())
    later=deepcopy(source);later['state'].update(observation_frame_id=22,observation_time_s=10.02,time_s=10.04)
    event=dict(source=dict(camera=dict(selected_frame_id=21),feedback=dict(source,route=route)))
    if defect=='capture':event['source']['camera']['selected_frame_id']=20
    if defect=='track':route['track_sha256']='0'*64
    if defect=='covariance':route['handoff']['after_coordinate_transform']['covariance'][0][0]+=1.
    if defect=='old_image':route['handoff']['after_coordinate_transform']['observation_frame_id']+=1
    cfg=deepcopy(assets[0]);cfg['track']=dict(route_topology=r.snapshot(),connected_source_yaml=r.track_yaml_source)
    with h5py.File(tmp_path/'receipt.h5','w') as f:
        f.create_dataset('meta/runtime_config_json',data=[json.dumps(cfg)])
        f.create_dataset('control/lane_feedback_json',data=[json.dumps(dict(road_id='main')),json.dumps(later)])
        f.create_dataset('control/target_lane_index',data=[2,0])
        f.create_dataset('vehicle/control_client_events_json',data=[json.dumps(dict(events=[event]))])
        assert verified_coordinate_changes(f)==({1} if defect is None else set())
