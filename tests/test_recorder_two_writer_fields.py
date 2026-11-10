"""Recorder: the two LMPC-writer fields land in the HDF5 file (T-LMPC-LOOP-DESIGN-CORRECT-MODEL item 3, 2026-11-10).

`control/mpc_preview_ld_m` (the ONE lookahead-cost Ld both writers used) and `control/interframe_steering_sent` (the inter-frame
writer's last command this cycle, NaN when it did not fire) follow the six-location pattern; a dropped resize-list entry would
zero-fill the siblings (feedback_recorder_six_location_resize_list), so both are round-tripped here."""
from __future__ import annotations

import math
from pathlib import Path

import h5py

from data.formats.data_format import ControlCommand, RecordingFrame
from data.recorder import DataRecorder


def test_two_writer_fields_round_trip(tmp_path: Path) -> None:
    rec = DataRecorder(str(tmp_path), recording_name="two_writer_fields")
    for i, (ld, sent) in enumerate(((6.0, -0.133), (6.0, float("nan")), (0.0, -0.10))):
        cc = ControlCommand(timestamp=float(i), steering=-0.1, throttle=0.0, brake=0.0,
                            mpc_preview_ld_m=ld, interframe_steering_sent=sent, mpc_q_lat_effective=1.9)
        rec.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, control_command=cc))
    rec.close()
    with h5py.File(rec.output_file, "r") as f:
        ld = f["control/mpc_preview_ld_m"][:]
        sent = f["control/interframe_steering_sent"][:]
        q = f["control/mpc_q_lat_effective"][:]
    assert ld.tolist() == [6.0, 6.0, 0.0]
    assert abs(sent[0] + 0.133) < 1e-6 and math.isnan(float(sent[1])) and abs(sent[2] + 0.10) < 1e-6
    assert all(abs(x - 1.9) < 1e-6 for x in q.tolist())   # the sibling written in the same resize block is intact (float32)


def test_defaults_mean_no_inter_frame_send_and_cost_off() -> None:
    cc = ControlCommand(timestamp=0.0, steering=0.0, throttle=0.0, brake=0.0)
    assert cc.mpc_preview_ld_m == 0.0 and math.isnan(cc.interframe_steering_sent)
