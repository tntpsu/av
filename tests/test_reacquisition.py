"""Paired lab optics, witnessed occlusion and ambiguous lookalike controls."""
from dataclasses import asdict, replace
from math import degrees

import pytest

from perception import image_tracks as camera
from perception import surround_fusion as fusion
from perception import surround_tracking as radar
from perception.reacquisition import History, Reacquisition, separated
from perception.surround_radar import RIG
from perception.vehicle_mask import Box
from perception.visual_continuity import Identity
from tools.benchmarks.reacquisition_study import losses

MS = 10**6
BOX = Box(277, 248, 290, 261, .98)


def target(key, x=-30., speed=4., status="observed"):
    return radar.Estimate(key, (x, 3.6, speed, 0.), (), 90, status, ("right",))


def decision(i, tracks, identity=None):
    stamp = i*100
    scan = radar.Snapshot(stamp+90, stamp, tuple(RIG), tuple(tracks), 0)
    im = camera.Snapshot("rear", (stamp+20)*MS, True, (), 0)
    frames, output = (), ()
    if identity:
        label, rid = identity
        link = fusion.Link("rear", label, stamp*MS)
        item = Identity(label, link, rid, "fused")
        output = (item,)
        estimate = next(t for t in tracks if t.track_id == rid)
        frames = (fusion.Fused(rid, estimate.state, (), link, (link,)),)
        observation = camera.Estimate(label, BOX, 20*MS, "observed", BOX.center, (0., 0.))
        im = replace(im, tracks=(observation,))
    return fusion.Snapshot(scan, (im,), frames, 0, 0), output


def disappear(observer, *, witnessed=True):
    for i in range(8):
        tracks = [target(2, -23+.4*i)] if witnessed else []
        if i < 3:
            tracks += [target(1, -30+.4*i)]
        elif i < 7:
            tracks += [replace(target(1, -30+.4*i, status="coasting"), age_ms=90+(i-2)*100)]
        observer.step(*decision(i, tracks, (11, 1) if i < 3 else None))


def returning(i, *, report=True, rival=False, speed=4.):
    tracks = [target(2, -23+.4*i), target(3, -30+.4*i, speed)]
    if rival:
        tracks.append(target(4, -29+.4*i, status="tentative"))
    return decision(i, tracks, (33, 3) if report else None)


def test_visual_reacquisition_changes_only_history_label():
    h = History()
    disappear(h)
    assert h.step(*returning(8, report=False)) == ((), ())
    snap, items = returning(9)
    before = asdict(snap)
    revised, links = h.step(snap, items)
    assert revised == (replace(items[0], label=11),)
    link, = links
    assert (link.old_radar, link.new_radar, link.blocker) == (1, 3, 2)
    assert (link.lost_ms, link.linked_ms) == (290, 990)
    assert asdict(snap) == before and snap.fused[0].track_id == 3
    assert not snap.command_authority and snap.free_space == "unknown"
    assert h.step(*returning(10))[0][0].label == 11


@pytest.mark.parametrize("fault", ["rival", "no_blocker", "velocity", "lost_radar",
                                    "lost_camera", "one_scan", "ambiguous", "skip", "blind"])
def test_no_history_link_when_independent_evidence_breaks(fault):
    h = History()
    disappear(h, witnessed=fault != "no_blocker")
    if fault != "skip":
        snap, items = returning(8, report=False, rival=fault == "rival",
                                speed=-4. if fault == "velocity" else 4.)
        if fault == "lost_radar":
            snap = replace(snap, radar=replace(snap.radar, healthy=()))
        if fault == "lost_camera":
            snap = replace(snap, images=())
        if fault == "one_scan":
            snap, items = decision(8, [target(2, -20)])
        if fault == "ambiguous":
            snap = replace(snap, radar=replace(snap.radar, ambiguous_returns=1))
        assert not h.step(snap, items)[1]
    snap, items = returning(9)
    if fault == "blind":
        snap = replace(snap, fused=())
    revised, links = h.step(snap, items)
    assert not links and revised[0].label == 33
    assert not h.step(*returning(10))[1]


def test_history_search_and_visual_wait_are_bounded():
    h = Reacquisition()
    disappear(h)
    for i in range(8, 26):
        assert not h.step(*decision(i, [target(2, -23+.4*i)]))
    assert not h.step(*returning(26, report=False))
    assert not h.step(*returning(27))
    with pytest.raises(ValueError):
        h.step(*returning(27))
    h = Reacquisition()
    disappear(h)
    for i in range(8, 26):
        assert not h.step(*returning(i, report=False))
    assert not h.step(*returning(26))


def test_coasting_center_inside_merged_box_is_not_a_reacquisition():
    snap, items = returning(9)
    im, = snap.images
    other = replace(im.tracks[0], local_id=51, status="coasting", age_ns=120*MS)
    merged = replace(im, tracks=im.tracks+(other,))
    assert not separated(replace(snap, images=(merged,)), items)
    outside = replace(other, center_px=(300, 250))
    assert separated(replace(snap, images=(replace(im, tracks=im.tracks+(outside,)),)), items) == items


@pytest.mark.parametrize("view,angle", [("right", 92), ("left", -92), ("rear", 180), ("front", 0)])
def test_wide_calibration_is_explicit_and_applies_only_to_side_images(view, angle):
    obs = camera.Observation(view, 0, 10*MS, 20*MS, (), camera.WIDE_RIG)
    with pytest.raises(ValueError):
        fusion.Fusion().step(90, observations=[obs])
    wide = fusion.Fusion(calibration=camera.WIDE_RIG)
    with pytest.raises(ValueError):
        wide.step(90, observations=[replace(obs, calibration=camera.REAR_RIG)])
    image, = wide.step(90, observations=[obs]).images
    normal = camera.Snapshot(view, 20*MS, True, (), 0)
    assert degrees(fusion.optics(image)[2]) == pytest.approx(angle)
    if view in ("front", "rear"):
        assert fusion.optics(image) == fusion.optics(normal)
    else:
        assert fusion.optics(image)[3] < fusion.optics(normal)[3]


def test_shifted_loss_is_four_exposures_per_flank():
    for i in range(10):
        keys = losses(5, i)
        assert len(keys) == 8
        assert all(sum(k.endswith(view) for k in keys) == 4 for view in ("left", "right"))


def test_waiting_for_visual_confirmation_must_cancel_on_another_lookalike():
    h = History()
    disappear(h)
    for i in (8, 9):
        assert h.step(*returning(i, report=False)) == ((), ())
    revised, links = h.step(*returning(10, rival=True))
    assert revised[0].label == 33 and not links


def test_a_second_projected_radar_center_withholds_a_merged_box():
    snap, items = returning(9)
    image, = snap.images
    # Include two distinct rear returns in a single observed region.
    t = replace(image.tracks[0], last_box=Box(250, 248, 300, 280, .98))
    image = replace(image, tracks=(t,))
    a, b = snap.radar.tracks
    assert not separated(replace(snap, images=(image,)), items)
    coast = replace(a, status="coasting", age_ms=190)
    assert not separated(replace(snap, images=(image,), radar=replace(
        snap.radar, tracks=(coast, b))), items)
    assert separated(replace(snap, images=(image,), radar=replace(
        snap.radar, tracks=(b,))), items) == items


def test_already_visible_lookalike_cannot_inherit_the_lost_history():
    h = History()
    for i in range(10):
        # Two rear cars have independent radar lifetimes. Only the first
        # was camera-confirmed. The other draws closer to its path.
        other = replace(target(3), state=(-31.5+.4*i, 2.4+.06*i, 4., .6))
        tracks = [target(2, -23+.4*i), other]
        if i < 3:
            tracks.append(target(1, -30+.4*i))
        elif i < 7:
            tracks.append(replace(target(1, -30+.4*i, status="coasting"), age_ms=90+(i-2)*100))
        evidence = (11, 1) if i < 3 else (33, 3) if i == 9 else None
        revised, links = h.step(*decision(i, tracks, evidence))
    assert not links and revised[0].label == 33
