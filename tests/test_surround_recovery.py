"""Calibrated flank optics and independent reacquisition after synchronized loss."""
from dataclasses import replace
from math import degrees

import numpy as np
import pytest

from perception import image_tracks as camera
from perception import surround_fusion as fusion
from perception.reacquisition import History
from perception.surround_radar import Packet
from perception.vehicle_mask import Box, VehicleDetector
from perception.visual_continuity import Continuity
from tools.benchmarks.recovery_study import BalancedSide, MS, blackout, disjoint
from tools.benchmarks.moving_camera import deliveries
from training.surround_sensor import Body, Effects, capture

TARGET = Body(30., 0., 0.)
BOX = Box(312, 244, 328, 258, .96)


def observe(tracker, t, *, boxes=(BOX,), bodies=(TARGET,), view="front"):
    frames = [] if boxes is None else [camera.Observation(
        view, t*MS, (t+10)*MS, (t+20)*MS, boxes, camera.BALANCED_RIG)]
    packet = Packet(t, t+90, (), ()) if bodies is None else capture(
        bodies, t, 7, Effects(False, 0., 0., 90))
    return tracker.step(t+90, packet, frames)


def loss(length=1000, *, restart=True):
    tracker = fusion.Fusion(calibration=camera.BALANCED_RIG, restart=restart)
    review, history = Continuity(), History()
    for t in range(0, 300, 100):
        snap = observe(tracker, t)
        before, _ = history.step(snap, review.step(snap))
    old, = before
    for t in range(300, 300+length, 100):
        snap = observe(tracker, t, boxes=None, bodies=None)
        assert history.step(snap, review.step(snap)) == ((), ())
        assert not snap.fused and not snap.images and not snap.command_authority
        assert snap.free_space == "unknown"
        if t >= 800:
            assert not snap.radar.tracks
    return tracker, review, history, old


@pytest.mark.parametrize("length", [1000, 1500, 2000, 3000])
def test_only_new_independently_confirmed_tracks_return(length):
    tracker, review, history, old = loss(length)
    normal = loss(length, restart=False)[0]
    for i in range(5):
        t = 300+length+i*100
        first = observe(normal, t)
        now = observe(tracker, t)
        current, joins = history.step(now, review.step(now))
        assert now.radar == first.radar and now.images == first.images
        assert not joins and now.free_space == "unknown" and not now.command_authority
        if i == 0:
            assert not now.fused and not current
            assert now.radar.tracks[0].status == now.images[0].tracks[0].status == "tentative"
        elif i == 1:
            assert not first.fused
            assert now.radar.tracks[0].status == now.images[0].tracks[0].status == "observed"
            item, = current
            assert item.radar_id == now.fused[0].track_id != old.radar_id
            assert item.label != old.label and item.image.local_id != old.image.local_id
        else:
            assert first.fused and first == now


@pytest.mark.parametrize("absent", [dict(boxes=None), dict(bodies=None), dict(boxes=()), dict(bodies=())])
def test_staggered_return_still_needs_two_paired_measurements(absent):
    tracker = loss()[0]
    assert not observe(tracker, 1300, **absent).fused
    assert not observe(tracker, 1400).fused
    assert observe(tracker, 1500).fused


@pytest.mark.parametrize("absent", [dict(boxes=None), dict(bodies=None), dict(boxes=()), dict(bodies=())])
def test_prediction_or_one_sided_return_cannot_confirm(absent):
    tracker = loss()[0]
    assert not observe(tracker, 1300).fused
    assert not observe(tracker, 1400, **absent).fused
    assert not observe(tracker, 1500).fused


def test_window_and_short_outages_do_not_accelerate_unrelated_births():
    tracker = loss(900)[0]
    assert not observe(tracker, 1200).fused
    assert not observe(tracker, 1300).fused
    assert observe(tracker, 1400).fused
    tracker = loss()[0]
    for t in range(1300, 1800, 100):
        assert not observe(tracker, t, bodies=(), boxes=()).fused
    assert not observe(tracker, 1800).fused
    assert not observe(tracker, 1900).fused
    assert observe(tracker, 2000).fused


def test_competitor_clipping_changed_view_and_clock_gap_cancel_fast_confirmation():
    for kwargs in (dict(boxes=(BOX, replace(BOX, x0=316, x1=329))),
                   dict(boxes=(replace(BOX, x0=0),)), dict(view="rear")):
        tracker = loss()[0]
        assert not observe(tracker, 1300, **kwargs).fused
        assert not observe(tracker, 1400).fused
    tracker = loss()[0]
    assert not observe(tracker, 1300).fused
    assert not observe(tracker, 1500).fused


def test_competing_or_ambiguous_measurements_veto_seed_even_if_one_track_is_confirmed():
    tracker = loss()[0]
    snap = observe(tracker, 1300)
    p, = snap.radar.tracks
    image, = snap.images
    assert fusion._unique_restart_pairs(snap.radar, (image,))
    assert not fusion._unique_restart_pairs(replace(snap.radar, tracks=(p, replace(
        p, track_id=100, status="observed"))), (image,))
    assert not fusion._unique_restart_pairs(replace(snap.radar, ambiguous_returns=1), (image,))
    assert not fusion._unique_restart_pairs(replace(snap.radar, healthy=("front",)), (image,))
    assert not fusion._unique_restart_pairs(snap.radar, (replace(image, ambiguous_boxes=1),))
    assert not fusion._unique_restart_pairs(snap.radar, (replace(image, now_ns=image.now_ns-100*MS),))


@pytest.mark.parametrize("view,yaw", [("left", -86), ("right", 86), ("front", 0), ("rear", 180)])
def test_balanced_camera_calibration_is_opt_in(view, yaw):
    flank = view in ("left", "right")
    box = Box(411, 143, 442, 165, .96)
    obs = camera.Observation(view, 0, 10*MS, 20*MS, (box,), camera.BALANCED_RIG)
    if flank:
        with pytest.raises(ValueError):
            replace(obs, calibration=camera.WIDE_RIG)
        assert BalancedSide(4, 0, view).shape == (240, 480)
    with pytest.raises(ValueError):
        fusion.Fusion(calibration=camera.WIDE_RIG).step(90, observations=[obs])
    image, = fusion.Fusion(calibration=camera.BALANCED_RIG).step(90, observations=[obs]).images
    assert degrees(fusion.optics(image)[2]) == pytest.approx(yaw)
    assert camera.dimensions(image) == ((480, 240) if flank else (640, 480))
    assert fusion.optics(image)[3] == fusion.optics(replace(image, calibration=camera.WIDE_RIG))[3]


def test_detector_keeps_existing_resolution_contract():
    for shape, balanced in [((240, 480, 3), False), ((240, 320, 3), True), ((480, 240, 3), True)]:
        with pytest.raises(ValueError, match="calibrated"):
            VehicleDetector.detect(None, np.zeros(shape, np.uint8), balanced_side=balanced)


def test_synchronized_loss_blocks_late_frames_and_preserves_raw_scans():
    packets = [Packet(t, t+90, ("front",), ()).wire() for t in range(0, 12000, 100)]
    altered, lost = blackout(5, packets, 3500, 6500)
    assert all(p["healthy"] for p in packets)
    assert [i for i, p in enumerate(altered) if not p["healthy"]] == list(range(35, 65))
    for ns, f, _ in deliveries(5, "clean"):
        if 3490*MS < ns <= 6490*MS or 3500*MS <= f.capture_ns < 6500*MS:
            assert f.key in lost
        if f.capture_ns >= 6500*MS:
            assert f.key not in lost


def test_oriented_vehicles_can_pass_in_adjacent_lanes_but_never_intersect():
    ego = Body(0., 0., 0.), 0.
    assert disjoint(ego, (Body(0., 3.6, 0.), 0.))
    assert not disjoint(ego, (Body(0., 2.8, 0.), 90.))
    assert not disjoint(ego, (Body(4.4, 0., 0.), 0.))
    assert disjoint(ego, (Body(-4.6, 0., 0.), 0.))


def test_cold_start_empty_period_is_not_a_restart():
    with pytest.raises(ValueError, match="restart flag"):
        fusion.Fusion(restart="false")
    tracker = fusion.Fusion(calibration=camera.BALANCED_RIG, restart=True)
    for t in range(0, 2000, 100):
        assert not observe(tracker, t, bodies=None, boxes=None).fused
    assert not observe(tracker, 2000).fused
    assert not observe(tracker, 2100).fused
    assert observe(tracker, 2200).fused


def test_a_new_interruption_discards_the_first_return_and_previous_window():
    tracker = loss()[0]
    assert not observe(tracker, 1300).fused
    assert not observe(tracker, 1400, bodies=None, boxes=None).fused
    assert not observe(tracker, 1500).fused
    assert observe(tracker, 1600).fused
    for t in range(1700, 3700, 100):
        assert not observe(tracker, t, bodies=None, boxes=None).fused
    assert not observe(tracker, 3700).fused
    assert observe(tracker, 3800).fused
