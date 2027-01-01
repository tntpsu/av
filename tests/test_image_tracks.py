"""Offline visual track contract. Measurements use only timestamps, view and image boxes."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from perception.image_tracks import HOLD_NS, MAX_AGE_NS, ImageTracker, Observation
from perception.vehicle_mask import Box, VehicleDetector, components, vehicle_net

MS = 10**6


def box(x):
    return Box(x, 90, x+20, 105, .9)


def packet(t, *xs):
    return Observation("left", t*MS, (t+10)*MS, (t+20)*MS, tuple(map(box, xs)))


def test_mask_extraction_excludes_noise_and_counts_half_open_pixels():
    mask = np.zeros((12, 20))
    mask[1:5, 1:7] = .75
    mask[8:10, 10:13] = 1.
    mask[11, 19] = .99
    assert components(mask) == (Box(1, 1, 7, 5, .75), Box(10, 8, 13, 10, 1.))
    for invalid in (np.nan, np.inf, -.01, 1.01):
        mask[0, 0] = invalid
        with pytest.raises(ValueError):
            components(mask)


def test_network_accepts_only_rgb_with_calibrated_shapes(tmp_path):
    path = tmp_path/"net.pt"
    net = vehicle_net()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net[-1].bias.fill_(-5.)
    torch.save(net.state_dict(), path)
    detector = VehicleDetector(path)
    for shape in ((240, 320, 3), (480, 640, 3)):
        assert detector.detect(np.zeros(shape, np.uint8)) == ()
    for bad in (np.zeros((320, 240, 3), np.uint8), np.zeros((240, 320, 3)),
                np.zeros((240, 320, 4), np.uint8), {"actor": 1}):
        with pytest.raises(ValueError):
            detector.detect(bad)


@pytest.mark.parametrize("x", [float("inf"), float("nan"), -1., 1.5, True])
def test_reject_bad_score(x):
    with pytest.raises(ValueError):
        replace(box(10), score=x)


@pytest.mark.parametrize("fields", [
    {"capture_ns":-1}, {"publish_ns":True}, {"receipt_ns":1},
    {"view":"world"}, {"boxes":[box(1)]}, {"boxes":(box(311),)},
    {"boxes":(box(4), box(4))}, {"boxes":({"actor":1},)}, {"calibration":"changed"}
])
def test_reject_bad_measurement(fields):
    with pytest.raises(ValueError):
        replace(packet(0, 20), **fields)


def test_no_hidden_identity():
    with pytest.raises(TypeError):
        Observation("left", 1, 2, 3, (), actor_id=100)
    with pytest.raises(ValueError):
        ImageTracker("road")


def test_timing_and_sensor_errors_do_not_consume_valid_slot():
    tracker = ImageTracker("left")
    tracker.step(20*MS, packet(0, 20))
    for now, obs in ((21*MS, packet(0)), (20*MS, None), (119*MS, packet(100)),
                     (100*MS+MAX_AGE_NS, packet(100)), (120*MS, replace(packet(100), view="rear"))):
        with pytest.raises(ValueError):
            tracker.step(now, obs)
    snapshot = tracker.step(120*MS, packet(100, 22))
    assert snapshot.tracks[0].status == "observed"
    assert snapshot.tracks[0].center_px[0] == pytest.approx(32.4)


def test_coast_does_not_refresh_last_evidence_or_certify_free_space():
    tracker = ImageTracker("left")
    first = tracker.step(20*MS, packet(0, 60))
    assert first.tracks[0].status == "tentative"
    tracker.step(120*MS, packet(100, 66))
    empty = tracker.step(220*MS, packet(200))
    lost = tracker.step(320*MS)
    assert empty.available and not lost.available
    assert lost.tracks[0].age_ns == 220*MS
    assert lost.tracks[0].last_box == box(66)
    assert lost.tracks[0].status == "coasting"
    assert lost.tracks[0].center_px[0] > empty.tracks[0].center_px[0]
    expired = tracker.step(100*MS+HOLD_NS+1)
    assert not expired.tracks
    again = tracker.step(520*MS, packet(500, 80))
    assert again.tracks[0].local_id != first.tracks[0].local_id
    assert again.tracks[0].status == "tentative"
    for snap in (first, empty, lost, expired, again):
        assert snap.free_space == "unknown" and snap.command_authority is False


def test_replay_is_permutation_invariant_and_ambiguous_merge_abstains():
    pair = [ImageTracker("left") for _ in range(2)]
    for i in (0, 100):
        a, b = [t.step((i+20)*MS, packet(i, *xs)) for t, xs in zip(pair, [(20, 40), (40, 20)])]
        assert a == b
    snap = pair[0].step(220*MS, packet(200, 30))
    assert snap.ambiguous_boxes == 1
    assert all(t.status == "coasting" and t.age_ns == 120*MS for t in snap.tracks)


def test_split_does_not_create_two_copies_of_one_track():
    tracker = ImageTracker("left")
    tracker.step(20*MS, packet(0, 30))
    a = tracker.step(120*MS, packet(100, 27, 33))
    assert len(a.tracks) == 1 and a.ambiguous_boxes == 2
    assert a.tracks[0].status == "unconfirmed_miss"
