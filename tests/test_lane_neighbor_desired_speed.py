"""Current-gap IDM must use the same declared driver speed as the future model."""
from copy import deepcopy
import numpy as np
import pytest
from av_stack.config import load_config
from behavior.lane_change import LaneChangeConfig,LaneTraffic,mobil_terms
from control.acc_controller import idm_acceleration


def source(*,speed=14.882885932922363,desired=15.,gap=46.5698779296875):
    return dict(gtLaneDesiredSpeedSchema=1,
        gtLaneLeaderGapM=[-1.,-1.,-1.],gtLaneLeaderSpeedMps=[-1.,-1.,-1.],
        gtLaneLeaderDesiredSpeedMps=[-1.,-1.,-1.],
        gtLaneFollowerGapM=[-1.,-1.,gap+4.43],
        gtLaneFollowerSpeedMps=[-1.,-1.,speed],
        gtLaneFollowerDesiredSpeedMps=[-1.,-1.,desired])


def evaluate(raw,ego=8.104823112487793):
    cfg=LaneChangeConfig.from_config(load_config())
    traffic=LaneTraffic.from_gt_lane_table(raw,range_offset_m=4.43)
    return mobil_terms(cfg,ego,12.,1,2,traffic)


def test_recorded_fast_rear_uses_its_declared_speed_not_egos_cruising_speed():
    raw=source();r=evaluate(raw)
    assert r.safe
    assert r.a_new_follower_after==pytest.approx(-1.7987161864418613)
    assert r.a_new_follower_after > -3.
    cfg=LaneChangeConfig.from_config(load_config())
    assert r.a_new_follower_after==idm_acceleration(cfg.idm,
        raw['gtLaneFollowerSpeedMps'][2],15.,46.5698779296875,
        raw['gtLaneFollowerSpeedMps'][2]-8.104823112487793)


def test_lower_desired_speed_can_make_the_same_measured_gap_unsafe():
    raw=source(speed=9.,desired=9.,gap=14.)
    assert not evaluate(raw,ego=7.).safe
    raw['gtLaneDesiredSpeedSchema']=0
    assert evaluate(raw,ego=7.).safe  # Exact legacy interpretation is retained.


def test_legacy_player_remains_explicitly_unchanged():
    raw=source()
    for key in ['gtLaneDesiredSpeedSchema','gtLaneLeaderDesiredSpeedMps','gtLaneFollowerDesiredSpeedMps']:raw.pop(key)
    r=evaluate(raw)
    assert not r.safe
    assert r.a_new_follower_after==pytest.approx(-4.592546164689369)


@pytest.mark.parametrize('fault',['missing','length','nan','unknown_selected','empty_mismatch','schema'])
def test_claimed_new_source_cannot_silently_fall_back_on_bad_metadata(fault):
    raw=source()
    if fault=='missing':raw.pop('gtLaneFollowerDesiredSpeedMps')
    elif fault=='length':raw['gtLaneFollowerDesiredSpeedMps']=[15.]
    elif fault=='nan':raw['gtLaneFollowerDesiredSpeedMps'][2]=float('nan')
    elif fault=='unknown_selected':raw['gtLaneFollowerDesiredSpeedMps'][2]=-1.
    elif fault=='empty_mismatch':raw['gtLaneLeaderDesiredSpeedMps'][0]=12.
    else:raw['gtLaneDesiredSpeedSchema']=2
    with pytest.raises(ValueError):evaluate(raw)


def test_observed_zero_desired_speed_is_not_missing():
    raw=source(speed=0.,desired=0.,gap=20.)
    tr=LaneTraffic.from_gt_lane_table(raw,range_offset_m=4.43)
    assert tr.follower(2).desired_speed_mps==0.


def test_bridge_keeps_version_and_same_actor_desired_fields():
    from bridge.server import VehicleState
    from tests.test_bridge_vehicle_state_sanitization import _base_state
    raw={**_base_state(),**source()}
    result=VehicleState(**raw).model_dump()
    for key in ['gtLaneDesiredSpeedSchema','gtLaneLeaderDesiredSpeedMps','gtLaneFollowerDesiredSpeedMps']:
        assert result[key]==raw[key]


def test_recorder_preserves_new_metadata_and_distinguishes_legacy(tmp_path):
    import h5py
    from data.recorder import DataRecorder
    from data.formats.data_format import RecordingFrame
    from tests.test_recorder_lane_change_fields import _vs
    rec=DataRecorder(str(tmp_path),recording_name='neighbor_desired')
    try:
        for i in range(3):
            kwargs={} if i==0 else dict(gt_lane_desired_speed_schema=1,
                gt_lane_leader_gap_m=np.array([-1.,25.,-1.,-1.]),
                gt_lane_leader_speed_mps=np.array([-1.,7.5,-1.,-1.]),
                gt_lane_follower_gap_m=np.array([-1.,-1.,50.,-1.]),
                gt_lane_follower_speed_mps=np.array([-1.,-1.,14.8,-1.]),
                gt_lane_leader_desired_speed_mps=np.array([-1.,7.5,-1.,-1.]),
                gt_lane_follower_desired_speed_mps=np.array([-1.,-1.,15.,-1.]))
            rec.record_frame(RecordingFrame(timestamp=float(i),frame_id=i,vehicle_state=_vs(i,**kwargs)))
    finally:
        rec.close()
    with h5py.File(rec.output_file,'r') as f:
        assert f['vehicle/lane_traffic_desired_speed_schema'][:].tolist()==[0,1,1]
        assert np.array_equal(f['vehicle/lane_traffic_follower_desired_speed_mps'][:],
            [[-1.,-1.,-1.,-1.],[-1.,-1.,15.,-1.],[-1.,-1.,15.,-1.]])

        from tools.lane_traffic_source import native_lane_traffic
        legacy=native_lane_traffic(f,0,3)
        assert legacy.get('gtLaneDesiredSpeedSchema',0)==0
        current=native_lane_traffic(f,1,3)
        assert current['gtLaneDesiredSpeedSchema']==1
        assert LaneTraffic.from_gt_lane_table(current,range_offset_m=4.43).follower(2).desired_speed_mps==15.


@pytest.mark.parametrize('fault',['missing_desired','unsupported_schema'])
def test_recorded_new_source_cannot_hide_missing_or_unsupported_metadata(tmp_path,fault):
    import h5py
    from tools.lane_traffic_source import native_lane_traffic
    raw=source()
    with h5py.File(tmp_path/'bad_source.h5','w') as f:
        fields={'gtLaneLeaderGapM':'leader_gap_m','gtLaneLeaderSpeedMps':'leader_speed_mps',
                'gtLaneFollowerGapM':'follower_gap_m','gtLaneFollowerSpeedMps':'follower_speed_mps'}
        for key,name in fields.items():f.create_dataset('vehicle/lane_traffic_'+name,data=[raw[key]])
        f.create_dataset('vehicle/lane_traffic_desired_speed_schema',data=[2 if fault=='unsupported_schema' else 1])
        with pytest.raises(ValueError):native_lane_traffic(f,0,3)
