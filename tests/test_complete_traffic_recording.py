"""Recording cannot silently lose cars beyond the fourth slot."""
import h5py
import numpy as np
import pytest

from data.formats.data_format import RecordingFrame, VehicleState
from data.recorder import DataRecorder
from data.traffic_actors import ACTOR_FIELDS, actor_array


def values(count):
    return {
        "traffic_actor_reaction": np.ones(count),
        "traffic_actor_speed_mps": 7 + np.arange(count) / 10,
        "traffic_actor_desired_speed_mps": np.full(count, 12.0),
        "traffic_actor_idm_accel_mps2": np.full(count, -0.5),
        "traffic_actor_leader_gap_m": 10 + np.arange(count),
        "traffic_actor_leader_kind": np.ones(count),
        "traffic_actor_station_m": 100 + 30 * np.arange(count),
    }


def record(rec, i, fields):
    state = VehicleState(
        timestamp=float(i),
        position=np.zeros(3),
        rotation=np.array([0, 0, 0, 1]),
        velocity=np.zeros(3),
        angular_velocity=np.zeros(3),
        speed=9.0,
        steering_angle=0,
        motor_torque=0,
        brake_torque=0,
        gt_lane_leader_gap_m=np.array([1, 2, 3, 4], dtype=np.float32),
        **{name: actor_array(value) for name, value in fields.items()},
    )
    rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, vehicle_state=state))


def test_every_actor_survives_batch_growth_and_later_empty_or_missing_rows(tmp_path):
    rec = DataRecorder(str(tmp_path), recording_name="complete_traffic")
    rows = [values(3), values(12), values(24), values(0), {}]
    for i, row in enumerate(rows):
        record(rec, i, row)
        rec.flush()
    rec.close()
    with h5py.File(rec.output_file) as f:
        assert f["vehicle/traffic_actor_count"][:].tolist() == [3, 12, 24, 0, -1]
        for name in ACTOR_FIELDS:
            saved = f["vehicle/" + name][:]
            assert saved.shape == (5, 24)
            for i, count in enumerate([3, 12, 24]):
                np.testing.assert_array_equal(saved[i, :count], rows[i][name].astype("float32"))
                assert np.all(saved[i, count:] == -1)
            assert np.all(saved[3:] == -1)
        assert f["vehicle/lane_traffic_leader_gap_m"].shape == (5, 4)
        np.testing.assert_array_equal(f["vehicle/lane_traffic_leader_gap_m"][2], [1, 2, 3, 4])


def test_an_incomplete_payload_preserves_values_but_cannot_claim_complete_count(tmp_path):
    rec = DataRecorder(str(tmp_path), recording_name="incomplete_traffic")
    row = values(24)
    row["traffic_actor_station_m"] = row["traffic_actor_station_m"][:12]
    record(rec, 0, row)
    rec.close()
    with h5py.File(rec.output_file) as f:
        assert f["vehicle/traffic_actor_count"][0] == -1
        assert f["vehicle/traffic_actor_speed_mps"].shape == (1, 24)
        assert f["vehicle/traffic_actor_speed_mps"][0, 23] > 9
        assert np.all(f["vehicle/traffic_actor_station_m"][0, 12:] == -1)


@pytest.mark.parametrize("bad", [None, True, [[1, 2]], ["bad"], [float("nan")]])
def test_missing_or_malformed_actor_arrays_stay_unknown(bad):
    assert actor_array(bad) is None


def test_an_explicit_empty_array_is_not_an_unknown_payload():
    assert actor_array([]).shape == (0,)


def test_legacy_all_field_padding_keeps_values_and_reports_actual_car_count(tmp_path):
    row = {name: np.r_[a, [-1, -1]] for name, a in values(2).items()}
    rec = DataRecorder(str(tmp_path), recording_name="legacy_padding")
    record(rec, 0, row)
    rec.close()
    with h5py.File(rec.output_file) as f:
        assert f["vehicle/traffic_actor_count"][0] == 2
        assert f["vehicle/traffic_actor_speed_mps"].shape == (1, 4)
