"""Cross-camera lab replay, clock, identity and evidence boundaries."""
from dataclasses import replace
from math import atan2, cos, pi, radians, sin, tan

import numpy as np
import pytest

from perception.image_tracks import ImageTracker, Observation, REAR_RIG, RIG, SHAPES
from perception.surround_fusion import Fusion, HEIGHT, POSE, VERTICAL
from perception.surround_radar import Packet
from perception.vehicle_mask import Box
from tools.benchmarks import fusion_study as study
from tools.benchmarks.rear_camera_study import LargeRear, twice
from training.surround_sensor import Body, Effects, capture

MS = 10**6
FRONT = Body(30., 0., 0.)
BOX = Box(318, 248, 326, 258, .94)


def camera(t, *boxes, view="front"):
    return Observation(view, t*MS, (t+10)*MS, (t+20)*MS, boxes, REAR_RIG)


def scan(t, body=FRONT):
    return capture([body], t, 83, Effects(False, 0., 0., 90))


def settled():
    tracker = Fusion()
    for t in range(0, 300, 100):
        result = tracker.step(t+90, scan(t), [camera(t, BOX)])
        if t < 200:
            assert not result.fused
    assert len(result.fused) == 1
    return tracker, result


def test_high_rear_is_explicit_and_other_views_unchanged():
    b = Box(311, 234, 319, 238, .8)
    assert twice(b) == Box(622, 468, 638, 476, .8)
    image = camera(0, twice(b), view="rear")
    assert LargeRear(4, 4, "rear").shape == (480, 640)
    assert SHAPES[RIG]["rear"] == (320, 240)
    with pytest.raises(ValueError):
        replace(image, calibration=RIG)
    with pytest.raises(ValueError):
        ImageTracker("rear").step(image.receipt_ns, image)
    with pytest.raises(ValueError):
        replace(image, view="left")
    with pytest.raises(ValueError):
        replace(image, boxes=(Box(633, 10, 641, 19, .8),))
    assert ImageTracker("rear", calibration=REAR_RIG).step(image.receipt_ns, image).available


def test_fusion_refines_bearing_without_altering_independent_radar():
    tracker, result = settled()
    prior, = result.radar.tracks
    fused, = result.fused
    assert fused.track_id == prior.track_id and fused.support == (fused.bearing,)
    assert fused.bearing.capture_ns == 200*MS and result.radar.capture_ms == 200
    assert prior.state[1] == 0. < fused.state[1] < .25
    assert fused.covariance[1][1] < prior.covariance[1][1]
    assert np.linalg.eigvalsh(fused.covariance).min() > 0
    assert np.allclose(fused.covariance, np.transpose(fused.covariance))
    assert result.free_space == "unknown" and not result.command_authority
    without = tracker.step(390, scan(300))
    assert not without.fused and not without.images and without.radar.tracks[0].state[1] == 0.
    # Reconfirm support after a lost decision.
    assert not tracker.step(490, scan(400), [camera(400, BOX)]).fused
    assert tracker.step(590, scan(500), [camera(500, BOX)]).fused


def test_missing_radar_or_coasting_camera_cannot_reaffirm_or_bridge_expiry():
    tracker, result = settled()
    assert not tracker.step(390, scan(300), [camera(300)]).fused
    for t in range(400, 1000, 100):
        lost = tracker.step(t+90, Packet(t, t+90, (), ()), [camera(t, BOX)])
        assert not lost.fused and lost.free_space == "unknown" and not lost.command_authority
    assert not lost.radar.tracks
    for t in range(1000, 1300, 100):
        new = tracker.step(t+90, scan(t), [camera(t, BOX)])
    assert new.fused[0].track_id != result.fused[0].track_id


def test_ambiguous_boxes_and_bad_projection_do_not_update():
    tracker = Fusion()
    for t in range(0, 400, 100):
        s = tracker.step(t+90, scan(t), [camera(t, BOX, Box(314, 249, 322, 259, .9))])
        assert not s.fused
    assert s.ambiguous == 2
    for b in (Box(310, 40, 330, 50, .9), Box(440, 248, 452, 259, .9)):
        tracker = Fusion()
        for t in range(0, 400, 100):
            assert not tracker.step(t+90, scan(t), [camera(t, b)]).fused


def test_clocks_and_unknown_inputs_fail_before_consuming_measurements():
    tracker, _ = settled()
    for bad in (camera(380, BOX), camera(200, BOX), replace(camera(300, BOX), calibration=RIG),
                replace(camera(300, BOX), receipt_ns=405*MS), {"actor": 6}, camera(170, BOX)):
        with pytest.raises(ValueError):
            tracker.step(390, scan(300), [bad])
    with pytest.raises(ValueError):
        tracker.step(390, scan(300), [camera(300, BOX)]*2)
    with pytest.raises(ValueError):
        tracker.step(390, scan(400), [camera(300, BOX)])
    with pytest.raises(ValueError):
        tracker.step(390, scan(300).wire() | {"id": 0})
    assert tracker.step(390, scan(300), [camera(300, BOX)]).fused
    with pytest.raises(ValueError):
        tracker.step(390)
    # Received in this interval, but it has aged out by decision time.
    assert not tracker.step(490, scan(400), [camera(390, BOX)]).fused


def projection(view, body):
    width, height = SHAPES[REAR_RIG][view]
    f = height/2/tan(radians(VERTICAL)/2)
    x, y, deg = POSE[view]
    dx, dy = body.x-x, body.y-y
    yaw = radians(deg)
    depth = dx*cos(yaw)+dy*sin(yaw)
    angle = (atan2(dy, dx)-yaw+pi) % (2*pi)-pi
    if depth <= 0 or abs(angle) >= pi/2:
        return ()
    u, v = round(width/2+f*tan(angle)), round(height/2+HEIGHT*f/depth)
    a = round(.6*f/depth)
    if u+a <= 0 or u-a >= width or v-2*a >= height:
        return ()
    return (Box(max(0, u-a), v-2*a, min(width, u+a), min(height, v+2*a), .9),)


@pytest.mark.parametrize("side,y", [("left", -3.6), ("right", 3.6)])
def test_pass_changes_camera_but_retains_radar_identity(side, y):
    tracker = Fusion()
    support = {}
    cropped = False
    for t in range(0, 4600, 100):
        body = Body(-12+t*.003, y, 3.)
        obs = [camera(t, *projection(v, body), view=v) for v in ("rear", side)]
        snap = tracker.step(t+90, scan(t, body), obs)
        for f in snap.fused:
            view = f.bearing.view
            b, = projection(view, body)
            assert b.x0 > 0 and b.x1 < SHAPES[REAR_RIG][view][0]
            cropped |= view == side and b.y1 == 240
            support.setdefault(view, set()).add(f.track_id)
    assert cropped and len(support["rear"]) == 1 and support["rear"] == support[side]


def test_rig_wrap_and_geometry_validation(tmp_path):
    path = tmp_path/"rig.csv"
    path.write_text("view,forward_m,right_m,height_m,yaw_deg,vertical_deg,aspect\n"+
                    "".join(f"{v},{x},{y},1.997,{a-360},84.93,1.3333\n"
                            for v, (x, y, a) in POSE.items()))
    study.verify_calibration(path)
    path.write_text(path.read_text().replace("1.997", "1.8"))
    with pytest.raises(ValueError):
        study.verify_calibration(path)
    with pytest.raises(ValueError, match="missing geometry"):
        study.geometry(empty_geometry(tmp_path))


def empty_geometry(root):
    p = root/"bodies.csv"
    p.write_text("episode,tick,instance,forward_m,right_m,length_m,width_m\n")
    return p


def test_anonymous_replay_is_repeatable_and_rejects_actor_fields():
    scene = 7
    empty = {(scene, t): {} for t in study.TICKS_10HZ}
    packets = study.scans(empty, scene, "blackout")
    rows = {f.key: {"boxes": []} for _, f, _ in study.deliveries(scene, "clean")}
    a = study.replay(scene, rows, packets, "compound")
    assert a == study.replay(scene, rows, packets, "compound")
    assert not any(s.fused for s in a)
    assert all(not s.radar.healthy for s in a[46:56])
    assert all(not s.images for s in a[91:100])
    packets[0]["actor"] = 5
    with pytest.raises(ValueError):
        study.replay(scene, rows, packets, "compound")


def test_radar_draws_are_paired_and_exposure_labels_cannot_enter_packets():
    scene = 4
    bodies = {(scene, t): {99: FRONT} for t in study.TICKS_10HZ}
    a = study.scans(bodies, scene, "noise", 1)
    assert a == study.scans(bodies, scene, "loss", 1)
    assert a != study.scans(bodies, scene, "noise", 2)
    assert not a[0]["returns"] and not a[0]["healthy"]
    b = {(scene, t): {37: FRONT} for t in study.TICKS_10HZ}
    assert a == study.scans(b, scene, "loss", 1)
    assert all(Packet.parse(wire).wire() == wire for wire in a)


def test_evaluator_counts_unverified_links_and_missed_transitions(monkeypatch):
    _, result = settled()
    monkeypatch.setattr(study, "TICKS_10HZ", [12])
    bodies = {(4, 12): {3: FRONT}}
    visible = {("front", 200*MS): {4: BOX}, ("rear", 0): {3: BOX}, ("left", 0): {3: BOX}}
    counts, _, details = study.score(4, [result], bodies, visible)
    assert counts["wrong"] == 1 and counts["verified"] == 0
    assert counts["opportunities"] == 1 and not counts["handoffs"]
    assert details[0]["rear_ids"] == [] and details[0]["side_ids"] == []
    visible["front", 200*MS] = {}
    counts, _, _ = study.score(4, [result], bodies, visible)
    assert counts["unverified"] == 1 and not counts["verified"]
    visible["front", 200*MS] = {3: BOX}
    counts, _, _ = study.score(4, [result], bodies, visible)
    assert counts["verified"] == 1 and not counts["unverified"]


def test_rear_scoring_keeps_dropped_frames_and_native_vs_shared_reference(monkeypatch):
    from tools.benchmarks import rear_camera_study as rear
    from tools.benchmarks.moving_camera import Exposure
    small = Box(160, 122, 164, 126, .95)
    frames = [Exposure(4, t, "rear") for t in (4, 10, 16)]
    monkeypatch.setattr(rear, "rear_frames", lambda: iter(frames))
    tracker = ImageTracker("rear")
    snaps, detections, labels, stations = {}, {}, {}, {}
    for f in frames:
        obs = Observation("rear", f.capture_ns, f.capture_ns, f.capture_ns, (small,))
        snaps[f.key] = tracker.step(f.capture_ns, obs if f.tick != 16 else None)
        detections[f.key] = {"boxes": [dict(x0=160, y0=122, x1=164, y1=126, score=.95)]}
        labels[f.key] = {3: twice(small)}
        stations[f.scene, f.tick] = {3: (-40., 3.6)}
    counts = rear.score_rear(detections, snaps, labels, stations, scale=True)
    assert counts["far"] == 3 and counts["far_missing"] == 1
    assert counts["confirmed_far"] == 1 and counts["raw_far"] == 2
    assert not rear.score_rear(detections, snaps, labels, stations)["confirmed_far"]
