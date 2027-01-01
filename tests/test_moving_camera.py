from dataclasses import asdict
import numpy as np
import pytest

from perception.image_tracks import MAX_AGE_NS
from perception.vehicle_mask import Box
from tools.benchmarks.camera_readiness import AGE_NS
from tools.benchmarks.moving_camera import (ARMS, REVIEW, TRAIN, Exposure, counts,
                                            deliveries, exposures, inventory)
from tools.benchmarks.moving_lanes import residuals
from tools.benchmarks.review_moving_vehicles import assignment, instances, track


def test_rig_cadence_and_clock():
    assert not set(TRAIN).intersection(REVIEW)
    assert MAX_AGE_NS == AGE_NS
    assert counts(4, "clean") == {"front/received":288, "left/received":120,
                                   "right/received":120, "rear/received":120}
    assert Exposure(4, 60, "front").capture_ns == 10**9
    for arm in ARMS:
        events = list(deliveries(4, arm))
        assert len(events) == len({f.key for _, f, _ in events}) == 648
        assert [e[0] for e in events] == sorted(e[0] for e in events)
        for now, f, state in events:
            assert (now - f.capture_ns < AGE_NS) == (state == "received")
    with pytest.raises(ValueError):
        list(deliveries(4, "invalid"))


def test_unknown_and_missing_frames_are_not_silently_removed(tmp_path):
    (tmp_path/"finished.txt").write_text("edit-mode-only")
    (tmp_path/"rgb").mkdir()
    (tmp_path/"labels").mkdir()
    with pytest.raises(ValueError):
        inventory(tmp_path, REVIEW)


def test_late_arrivals_do_not_roll_back_newer_frames():
    events = [(f.tick, state) for _, f, state in deliveries(4, "compound") if f.view=="front"]
    assert events.index((492, "received")) < events.index((490, "expired"))
    assert counts(4, "compound")["front/expired"] == 5
    assert counts(4, "compound")["front/missing"] == 37
    assert counts(4, "auxiliary")["front/received"] == 288


def test_fault_replay_needs_no_labels_and_never_reads_missing_images():
    box = asdict(Box(100, 100, 120, 120, .98))
    rows = {f.key: {"boxes":[box]} for f in exposures(4)}
    clean = track(4, rows, "clean")
    aux = track(4, rows, "auxiliary")
    assert all(clean[k] == aux[k] for k in clean if k.endswith("front"))
    surviving = {f.key:rows[f.key] for _, f, s in deliveries(4, "compound") if s=="received"}
    degraded = track(4, surviving, "compound")
    for k, snap in degraded.items():
        assert snap.available == (k in surviving)
        assert not snap.command_authority and snap.free_space == "unknown"
        if k not in surviving:
            assert all(t.status != "observed" for t in snap.tracks)
    assert degraded["4-0180-front"].tracks[0].status == "coasting"
    assert not degraded["4-0207-front"].tracks
    assert degraded["4-0210-front"].tracks[0].status == "tentative"
    assert degraded["4-0212-front"].tracks[0].status == "observed"
    assert degraded["4-0212-front"].tracks[0].local_id != clean["4-0212-front"].tracks[0].local_id
    assert not any(snap.available for key, snap in degraded.items() if 540 <= int(key[2:6]) < 600)


def test_visible_paint_is_independent_and_shared_only():
    label = np.zeros((15, 40), np.uint8)
    label[1:11, 5:8] = 1
    label[5:8, 5:8] = 3  # car, not usable paint
    label[4:11, 30] = 2
    old = [([0., 5.], 2, 10), None]
    new = [([0., 6.], 3, 8), ([0., 30.], 4, 10)]
    rows = residuals(label, [old, new], 0)
    assert set(rows) == {3, 4, 8}
    assert np.allclose(list(rows.values()), [[-1., 0.]]*3)
    assert not residuals(label, [old, new], 1)


def test_visible_boxes_ignore_paint_but_keep_tiny_and_truncated_targets():
    label = np.zeros((20, 30), np.uint8)
    label[4:10, 5:9] = 1
    label[0, 0] = 3
    label[10:, 20:] = 7
    labels = instances(label)
    assert labels == {3:Box(0, 0, 1, 1, 1.), 7:Box(20, 10, 30, 20, 1.)}
    detections = [Box(20, 10, 25, 20, .75), Box(20, 10, 30, 20, .8)]
    assert assignment(labels, detections) == {7:1}
    assert assignment(labels, detections[:1]) == {7:0}
    assert not assignment(labels, [])
    assert not assignment({}, detections)


def test_reject_stray_mesh_pixels_in_empty_road_labels(tmp_path):
    import cv2
    from tools.benchmarks.moving_camera import truth
    frame = Exposure(7, 4, "rear")
    (tmp_path/"labels").mkdir()
    path = tmp_path/"labels"/(frame.key+".png")
    image = np.zeros((*frame.shape, 3), np.uint8)
    image[50, 50] = [0, 0, 255]
    assert cv2.imwrite(str(path), image)
    assert truth(tmp_path, frame)[50, 50] == 1
    image[50, 51] = [255, 255, 255]
    assert cv2.imwrite(str(path), image)
    with pytest.raises(ValueError, match="empty scene"):
        truth(tmp_path, frame)
