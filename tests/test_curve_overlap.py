"""Offline-only coverage extension, paired sensing and conservative evidence gates."""
from dataclasses import asdict, replace
from math import radians

import pytest

from perception import image_tracks as camera
from perception import surround_fusion as fusion
from perception import surround_tracking as radar
from perception.pass_overlap import FlankSupport
from perception.rear_separation import candidate, split
from perception.surround_radar import CALIBRATION, OVERLAP, RIG, Detection, Packet, WideDetection
from perception.vehicle_mask import Box
from perception.visual_continuity import Identity, MS
from tools.benchmarks.recovery_study import blackout
from training.surround_sensor import Body, CLEAN, capture, wide_capture


def test_experimental_packets_require_explicit_matching_calibration():
    expanded = wide_capture((Body(5., 3.6, 2.),), 0, 1, CLEAN)
    assert expanded.calibration == OVERLAP
    wire = expanded.wire()
    assert Packet.parse(wire, calibration=OVERLAP) == expanded
    with pytest.raises(ValueError):
        Packet.parse(wire)
    with pytest.raises(ValueError):
        Packet.parse(dict(wire, calibration=CALIBRATION))
    with pytest.raises(ValueError):
        Packet.parse(dict(wire, actor=2), calibration=OVERLAP)
    with pytest.raises(ValueError):
        radar.Tracker().step(0, expanded)
    with pytest.raises(ValueError):
        radar.Tracker(calibration=OVERLAP).step(0, capture([], 0, 0, CLEAN))
    with pytest.raises(ValueError):
        replace(expanded, returns=(Detection("front", 8., 0., 0.),))
    tracker = radar.Tracker(calibration=OVERLAP)
    assert tracker.step(0, expanded).tracks[0].status == "tentative"
    snap = tracker.step(100, wide_capture((Body(5.2, 3.6, 2.),), 100, 1, CLEAN))
    track, = snap.tracks
    assert track.status == "observed" and track.state[:2] == pytest.approx((5.2, 3.6), abs=.02)
    assert not snap.command_authority and snap.free_space == "unknown"


@pytest.mark.parametrize("name,sign", [("left", -1), ("right", 1)])
def test_two_independent_views_of_an_adjacent_car_and_no_see_through(name, sign):
    car = Body(4., sign*3.6, 1.)
    assert not capture((car,), 0, 1, CLEAN).returns
    extended = wide_capture((car,), 0, 1, CLEAN)
    assert {d.sensor for d in extended.returns} == {"front", name}
    assert not wide_capture((car,), 0, 1, CLEAN, healthy=()).returns
    assert not wide_capture((car,), 0, 1, replace(CLEAN, miss=1.)).returns
    blocked = wide_capture((car, Body(6., sign*7.6, 1.)), 0, 1, CLEAN, healthy=("front",))
    assert len(blocked.returns) == 1 and blocked.returns[0] in extended.returns
    with pytest.raises(ValueError):
        WideDetection(name, 9., sign*radians(84), 0.)
    with pytest.raises(ValueError):
        WideDetection(name, 12.01, -sign*radians(84), 0.)
    with pytest.raises(ValueError):
        WideDetection("front", 41., radians(14.), 0.)
    with pytest.raises(ValueError):
        WideDetection("front", 10., radians(76.), 0.)


def test_standard_returns_and_timing_are_unchanged_even_with_noise_and_clutter():
    scene = [Body(-22., 3.6, 4.), Body(14., 0., 2.), Body(4., -3.6, 6.)]
    for seed in range(30):
        base = capture(scene, 300, seed)
        wide = wide_capture(scene, 300, seed)
        assert wide == wide_capture(reversed(scene), 300, seed)
        assert base.receipt_ms == wide.receipt_ms and base.healthy == wide.healthy
        assert all(d in wide.wire()["returns"] for d in base.wire()["returns"])
    scans = [Packet(t, t+90, tuple(RIG), (), OVERLAP).wire() for t in range(0, 12000, 100)]
    hidden, _ = blackout(6, scans, 3200, 5200)
    assert all(not Packet.parse(row, calibration=OVERLAP).healthy for row in hidden[32:52])
    assert all(row["healthy"] for row in scans)


def test_two_scale_recheck_needs_two_agreeing_regions_with_outer_edges():
    merged = Box(300, 240, 330, 254, .95)
    left, right = Box(300, 240, 314, 253, .92), Box(315, 240, 330, 254, .96)
    pair = [left, right]
    assert candidate(merged) and not candidate(left)
    assert split(merged, pair, [replace(left, x0=301), right]) == pair
    for ambiguous in ([left], [left, left, right], [replace(left, x1=321), right],
                      [replace(left, x0=305), right], [left, replace(right, y0=251)]):
        assert split(merged, pair, ambiguous) == [merged]
        assert split(merged, ambiguous, ambiguous) == [merged]


def lateral(index, *, anchor=False):
    stamp = index*100
    box = Box(304, 152, 480, 221, .95)
    mask = camera.Estimate(71, box, 20*MS, "observed", box.center, (0., 0.))
    image = camera.WideSnapshot("right", (stamp+20)*MS, True, (mask,), 0, calibration=camera.BALANCED_RIG)
    p = radar.Estimate(1, (-4.4, 3.6, 0., 0.), (), 90, "observed", ("right",))
    scan = radar.Snapshot(stamp+90, stamp, tuple(RIG), (p,), 0)
    link = fusion.Link("right", 71, stamp*MS)
    evidence = (fusion.Fused(1, p.state, (), link, (link,)),) if anchor else ()
    items = (Identity(9, link, 1, "fused"),) if anchor else ()
    return fusion.Snapshot(scan, (image,), evidence, 0, 0), items


def test_flank_support_only_corroborates_a_live_history_and_cannot_seed_another():
    observer = FlankSupport()
    for i in range(3):
        assert not observer.step(*lateral(i))
    snap, items = lateral(3, anchor=True)
    assert observer.step(snap, items) == items
    current, _ = lateral(4)
    before = asdict(current)
    q, = observer.step(current, ())
    assert q == Identity(9, fusion.Link("right", 71, 400*MS), 1, "footprint")
    assert asdict(current) == before
    assert not observer.step(*lateral(6))
    assert not observer.step(*lateral(7))
    with pytest.raises(ValueError):
        observer.step(*lateral(7))


@pytest.mark.parametrize("fault", ["camera", "radar", "old", "ambiguous", "rival", "tentative",
                                   "unhealthy", "replacement", "other_silhouette", "changed_box",
                                   "wrong_edge", "future", "unsupported_anchor", "coast"])
def test_flank_support_rejects_incomplete_or_conflicting_observations(fault):
    observer = FlankSupport()
    first, items = lateral(0, anchor=True)
    if fault == "unsupported_anchor":
        first = replace(first, fused=())
    observer.step(first, items)
    snap, _ = lateral(1)
    image, = snap.images
    t, = image.tracks
    scan = snap.radar
    p, = scan.tracks
    if fault == "camera":
        image = replace(image, available=False)
    elif fault == "radar":
        scan = replace(scan, tracks=())
    elif fault == "old":
        image = replace(image, tracks=(replace(t, age_ns=30*MS),))
    elif fault == "future":
        image = replace(image, now_ns=210*MS)
    elif fault == "ambiguous":
        scan = replace(scan, ambiguous_returns=1)
    elif fault == "rival":
        scan = replace(scan, tracks=(p, replace(p, track_id=3, status="tentative")))
    elif fault == "tentative":
        image = replace(image, tracks=(replace(t, status="tentative"),))
    elif fault == "unhealthy":
        scan = replace(scan, healthy=("front",))
    elif fault == "replacement":
        scan = replace(scan, tracks=(replace(p, track_id=9),))
    elif fault == "other_silhouette":
        image = replace(image, tracks=(t, replace(t, local_id=81)))
    elif fault == "changed_box":
        image = replace(image, tracks=(replace(t, local_id=81),))
    elif fault == "wrong_edge":
        image = replace(image, tracks=(replace(t, last_box=Box(100, 152, 480, 221, .95)),))
    elif fault == "coast":
        scan = replace(scan, tracks=(replace(p, status="coasting"),))
    assert not observer.step(replace(snap, images=(image,), radar=scan), ())
