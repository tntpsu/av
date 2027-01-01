"""Reject unsupported blocker evidence and grade physical order independently."""
from dataclasses import replace

import pytest

from perception import image_tracks as camera
from perception.blocker_evidence import corner_witnesses, intersects, witnessed_gap
from perception.pass_history import _Frame
from perception.reacquisition import occludes
from perception.surround_radar import RIG
from perception.vehicle_mask import Box
from perception.visual_continuity import MS
from tests.test_pass_history import echo
from tools.benchmarks.vehicle_order import assess
from training.surround_sensor import Body, blocks


def frame(i, *, merged=False, age=90, local=22):
    tick = 100*i
    box = Box(275, 245, 310, 270, .95)
    mask = camera.Estimate(local, box, 20*MS, "observed", box.center, (0., 0.))
    image = camera.WideSnapshot("rear", (tick+20)*MS, True, (mask,), 0, calibration=camera.BALANCED_RIG)
    lead = echo(2, -24, 2., "observed" if age == 90 else "coasting", age)
    tracks = {2: lead}
    if merged:
        tracks[1] = echo(1, -30, 3.6, "coasting", 190+tick)
    return _Frame(tick+90, tracks, {2: 7} if age == 90 else {}, {"rear": image}, set())


@pytest.mark.parametrize("sign", [-1, 1])
def test_corner_clip_matches_full_size_sensor_geometry(sign):
    target = echo(1, -30, sign*3.6)
    mount = RIG[target.last_sensors[0]]
    assert not occludes(target, echo(2, -24, sign*2.))
    assert intersects(target, echo(2, -24, sign*2.))
    for y in (-3.6, 1.7, 2., 2.5, 3.6, 4.2):
        lead = echo(2, -24, sign*y)
        assert intersects(target, lead) == blocks(mount, Body(*target.state), Body(*lead.state))
    assert not intersects(target, echo(2, -31, sign*3.6))
    assert not intersects(replace(target, last_sensors=("front",)), echo(2, -24, sign*2.))


def test_corner_needs_repeated_unique_support():
    a, b = (frame(i, merged=True) for i in range(2))
    assert corner_witnesses([a, b], 1) == {2}
    assert not corner_witnesses([a, a], 1)
    assert not corner_witnesses([a, frame(1, merged=True, local=33)], 1)
    assert not corner_witnesses([a, frame(1, merged=True, age=190)], 1)
    competitor = frame(2, merged=True)
    competitor.tracks[9] = echo(9, -17, 2.4)
    assert len(corner_witnesses([a, b, competitor], 1)) > 1


@pytest.mark.parametrize("fault", ["camera", "new_box", "stale", "label", "radar", "expired", "interrupted",
                                   "ambiguous", "rival_box", "third_projection", "unconfirmed", "open_gap"])
def test_blocker_gap_must_already_have_ended_with_continuous_image_support(fault):
    frames = [frame(i, age=age) for i, age in enumerate((90, 190, 290, 390, 90, 90))]
    frames[4].rear.clear()
    assert witnessed_gap(frames, 3, 2)
    f = frames[2]
    im = f.images["rear"]
    box, = im.tracks
    if fault == "camera":
        f.images.clear()
    elif fault == "new_box":
        frames[2] = frame(2, age=290, local=18)
    elif fault == "stale":
        f.images["rear"] = replace(im, now_ns=im.now_ns-10*MS)
    elif fault == "label":
        frames[5].rear[2] = 8
    elif fault == "radar":
        f.tracks.clear()
    elif fault == "expired":
        frames[3] = frame(3, age=590)
    elif fault == "interrupted":
        f.now_ms += 100
    elif fault == "ambiguous":
        f.images["rear"] = replace(im, ambiguous_boxes=1)
    elif fault == "rival_box":
        f.images["rear"] = replace(im, tracks=(box, replace(box, local_id=44, status="tentative")))
    elif fault == "third_projection":
        f.tracks[3] = echo(3, -30, 3.6)
    elif fault == "unconfirmed":
        frames[5].rear.clear()
    elif fault == "open_gap":
        frames = frames[:4]
    assert not witnessed_gap(frames, 3, 2)


def test_three_similar_cars_must_retain_distinct_histories_across_each_swap():
    a, tie, b = {3: -10, 4: -5, 5: 0}, {3: -5, 4: -5, 5: -5}, {3: 0, 4: -5, 5: -10}
    truth = [a, a, tie, b, b, b]
    keys = {3: {1}, 4: {2}, 5: {3}}
    scores, _ = assess(truth, truth, keys)
    assert scores["reversals"] == scores["retained_order"] == 3
    assert scores["ordered_decisions"] == 15
    wrong, _ = assess(truth, [a, a, tie, a, b, b], keys)
    assert wrong["both_sides"] == wrong["wrong_order"] == 3 and not wrong["retained_order"]
    missing, _ = assess(truth, [a, {}, tie, b, {}, b], keys)
    assert missing["reversals"] == 3 and not missing["both_sides"]
    changed, _ = assess(truth, truth, {**keys, 4: {2, 8}})
    assert changed["retained_order"] == 1
    shared, _ = assess(truth, truth, {**keys, 4: {1}})
    assert shared["retained_order"] == 2


@pytest.mark.parametrize("source", ["radar", "camera"])
def test_contested_match_cannot_seed_identity_or_visual_history(source):
    from perception.reacquisition import contested_boxes
    from perception.visual_continuity import Continuity
    from tests.test_visual_continuity import frame as front_frame
    from tests.test_visual_continuity import start

    tracker, _, _ = start()
    snap = front_frame(tracker, 300)
    original, = snap.radar.tracks
    blocker = replace(original, track_id=99, age_ms=190, status="coasting")
    if source == "radar":
        merged = replace(snap, radar=replace(snap.radar, tracks=(original, blocker)))
    else:
        im, = snap.images
        mask, = im.tracks
        rival = replace(mask, local_id=99, status="coasting", age_ns=120*MS)
        merged = replace(snap, images=(replace(im, tracks=(mask, rival)),))
    ungated = Continuity()
    gated = Continuity()
    assert ungated.step(merged)
    assert not gated.step(merged, exclude=contested_boxes(merged))
    following = front_frame(tracker, 400, radar=False)
    if source == "camera":
        assert ungated.step(following)[0].source == "visual"
    assert not gated._anchors and not gated._prior
    assert not gated.step(following, exclude=contested_boxes(following))


def test_corner_evidence_only_changes_history_after_the_pair_separates():
    from tests.test_pass_history import replay, stream

    rows = list(stream())
    mount = RIG["right"]
    for i in range(10, 14):
        snap, items = rows[i]
        lead, follower = snap.radar.tracks
        x, y = follower.state[:2]
        a = lead.state[0]
        center = mount.y_m+(a-mount.x_m)*(y-mount.y_m)/(x-mount.x_m)
        lead = echo(2, a, center-.97)
        assert not occludes(follower, lead) and intersects(follower, lead)
        mask, = frame(i).images["rear"].tracks
        rear, = snap.images
        scan = replace(snap.radar, tracks=(lead, follower))
        rows[i] = replace(snap, radar=scan, images=(replace(rear, tracks=(mask,)),)), items
    before, original = replay(rows)
    after, revised = replay(rows, track_blocker=True)
    assert before.label == 33 and not original
    assert after == replace(before, label=11)
    link, = revised
    assert link.blocker == 2 and link.linked_ms == rows[-1][0].radar.now_ms
