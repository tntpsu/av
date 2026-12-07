"""Duplicate sensor delivery must not turn a braking-lead refusal into permission."""
import math
from dataclasses import replace
import pytest
from behavior.lane_change import LaneChangeConfig,LaneChangeObservation,LaneChangePlanner,LaneTraffic,LeadAccelerationEstimator
from av_stack.config import load_config


def traffic(speed=8.,gap=25.):
    value=LaneTraffic();value.add(1,gap,speed,ahead=True);return value


def test_repeated_packets_leave_filtered_braking_and_next_real_update_identical():
    unique=LeadAccelerationEstimator(.5);repeated=LeadAccelerationEstimator(.5)
    for t in [0.,.034,.104,.138,.208,.242,.312,.346,.416,1.]:
        tr=traffic(8.-.5*t)
        unique.update(t,tr);repeated.update(t,tr)
        before=dict(repeated._state)
        for _ in range(4):repeated.update(t,tr)
        assert repeated._state==before==unique._state
    assert unique.accel(1)<0.


def test_same_epoch_cannot_replace_the_derivative_anchor_with_an_untimed_speed():
    est=LeadAccelerationEstimator(.5);est.update(0.,traffic(8.));est.update(.1,traffic(7.9))
    before=dict(est._state);est.update(.1,traffic(7.8));assert est._state==before
    expected=LeadAccelerationEstimator(.5);expected.update(0.,traffic(8.));expected.update(.1,traffic(7.9))
    est.update(.2,traffic(7.7));expected.update(.2,traffic(7.7));assert est._state==expected._state


@pytest.mark.parametrize('time,gap',[(0.,25.),(.1,60.)])
def test_new_run_or_changed_leader_still_resets_the_estimate(time,gap):
    est=LeadAccelerationEstimator(.5);est.update(0.,traffic(8.));est.update(.1,traffic(7.9));assert est.accel(1)<0.
    est.update(time,traffic(7.8,gap));assert est.accel(1)==0.


def test_absent_leader_still_clears_history():
    est=LeadAccelerationEstimator(.5);est.update(0.,traffic(8.));est.update(.1,traffic(7.9));est.update(.1,LaneTraffic())
    assert est.accel(1)==0. and est._state=={}


def test_duplicate_braking_packet_cannot_open_the_unchanged_lane_entry_guard():
    cfg=LaneChangeConfig.from_config(load_config('config/acc_corridor.yaml'))
    planner=LaneChangePlanner(cfg)
    def obs(t,permitted):
        return LaneChangeObservation(t=t,station_m=6.632*t,speed_mps=6.632,free_flow_speed_mps=12.,lane_count=2,lane_width_m=3.6,
            physical_lane=1,current_target=1,traffic=traffic(9.8634-.5*t,25.56),permitted=permitted,regime_is_lmpc=True,kappa_horizon=[(0.,0.)])
    for i in range(100):planner.step(obs(i*.05,False))
    first=planner.step(obs(5.,True));assert first.reason=='infeasible_budget' and first.in_lane_predicted_s>5.5
    repeated=planner.step(obs(5.,True))
    assert repeated.reason=='infeasible_budget' and repeated.in_lane_predicted_s==first.in_lane_predicted_s
    assert cfg.max_duration_s-cfg.in_time_margin_s==5.5 and cfg.confirm_s==1.


def test_runtime_snapshot_versions_duplicate_handling_without_an_operator_knob(tmp_path):
    import json,h5py
    from data.recorder import DataRecorder
    cfg=load_config(None)
    assert 'runtime_contracts' not in cfg
    recorder=DataRecorder(str(tmp_path),recording_name='lead_epoch')
    recorder.write_runtime_config_snapshot(cfg)
    recorder.close()
    with h5py.File(recorder.output_file) as f:
        assert json.loads(f['meta/runtime_config_json'][0])['runtime_contracts']['lead_acceleration_samples']==LeadAccelerationEstimator.SAMPLE_CONTRACT
    assert 'runtime_contracts' not in cfg


def test_replay_preserves_missing_marker_legacy_and_rejects_unknown_contract(tmp_path):
    import json,h5py,numpy as np
    from tools.lane_change_analysis import replay_in_lane_prediction
    cfg=load_config('config/acc_corridor.yaml')
    cfg['trajectory']['lane_reference_source']='lane_model'
    times=np.repeat(np.arange(0.,5.001,.05),2)
    lead=9.8634-.5*times;gap=np.column_stack([np.full(len(times),-1.),np.full(len(times),30.)])
    speed=np.column_stack([np.full(len(times),-1.),lead]);values={}
    for contract in [None,LeadAccelerationEstimator.LEGACY_SAMPLE_CONTRACT,LeadAccelerationEstimator.SAMPLE_CONTRACT,'unknown']:
        snap=dict(cfg)
        if contract is not None:snap['runtime_contracts']={'lead_acceleration_samples':contract}
        with h5py.File(tmp_path/(str(contract)+'.h5'),'w') as f:
            f.create_dataset('meta/runtime_config_json',data=[json.dumps(snap)],dtype=h5py.string_dtype())
            f.create_dataset('vehicle/unity_time',data=times)
            f.create_dataset('vehicle/lane_traffic_leader_gap_m',data=gap)
            f.create_dataset('vehicle/lane_traffic_leader_speed_mps',data=speed)
            values[contract]=replay_in_lane_prediction(f,len(times)-1,1,61.77,6.632,12.)
    assert values[None]==values[LeadAccelerationEstimator.LEGACY_SAMPLE_CONTRACT]
    assert values[LeadAccelerationEstimator.SAMPLE_CONTRACT]>5.5>=values[None]
    assert math.isnan(values['unknown'])
