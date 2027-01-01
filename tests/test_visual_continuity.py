"""The optional observer must never restore range or bridge missing visual evidence."""
from dataclasses import asdict, replace

import pytest

from perception.image_tracks import Observation, REAR_RIG
from perception.surround_fusion import Fusion
from perception.surround_radar import Packet
from perception.vehicle_mask import Box
from perception.visual_continuity import Continuity, MS
from training.surround_sensor import Body, Effects, capture


def frame(tracker, t, *, radar=True, camera=True, boxes=None):
    if boxes is None:
        boxes = (Box(315, 247, 325, 258, .96),)
    observations = [Observation("front", t*MS, (t+10)*MS, (t+20)*MS, boxes, REAR_RIG)] if camera else []
    scan = (capture([Body(30., 0., 0.)], t, 72, Effects(False, 0., 0., 90))
            if radar else Packet(t, t+90, (), ()))
    return tracker.step(t+90, scan, observations)


def start():
    tracker, review = Fusion(), Continuity()
    assert review.step(frame(tracker, 0)) == ()
    assert review.step(frame(tracker, 100)) == ()
    original, = review.step(frame(tracker, 200))
    assert original.radar_id is not None
    return tracker, review, original


def test_continuous_images_survive_a_radar_restart_without_refreshing_range():
    tracker, review, first = start()
    for t in range(300, 1300, 100):
        snap = frame(tracker, t, radar=False)
        assert not snap.fused
        before = asdict(snap)
        item, = review.step(snap)
        assert asdict(snap) == before
        assert item.source == "visual" and item.radar_id is None
        assert item.label == first.label and item.image.capture_ns == t*MS
        assert set(asdict(item)) == {"label", "image", "radar_id", "source"}
    assert not snap.radar.tracks
    for t in (1300, 1400):
        pending, = review.step(frame(tracker, t))
        assert pending.label == first.label and pending.radar_id is None
    restored, = review.step(frame(tracker, 1500))
    assert restored.label == first.label
    assert restored.radar_id is not None and restored.radar_id != first.radar_id


@pytest.mark.parametrize("fault", ["missing", "coast", "ambiguous", "gap", "overlap"])
def test_interrupted_images_break_the_visual_chain_even_if_local_id_returns(fault):
    tracker, review, first = start()
    for t in range(300, 1300, 100):
        if t == 900 and fault == "gap":
            continue
        snap = frame(tracker, t, radar=False, camera=t != 900 or fault != "missing",
                     boxes=() if t == 900 and fault == "coast" else None)
        if t == 900 and fault in ("ambiguous", "overlap"):
            im, = snap.images
            if fault == "ambiguous":
                im = replace(im, ambiguous_boxes=1)
            else:
                im = replace(im, tracks=im.tracks+(replace(im.tracks[0], local_id=55),))
            snap = replace(snap, images=(im,))
        decisions = review.step(snap)
        if t >= 900:
            assert not decisions
    for t in (1300, 1400, 1500):
        decision = review.step(frame(tracker, t))
    assert decision[0].label != first.label
    assert decision[0].radar_id != first.radar_id


def test_missing_view_cannot_coast_or_replay_identity():
    tracker, review, _ = start()
    snap = frame(tracker, 300, camera=False)
    assert not review.step(snap)
    with pytest.raises(ValueError):
        review.step(snap)
    with pytest.raises(ValueError):
        review.step({"actor": 6})
    assert not review.step(frame(tracker, 400, radar=False))


def test_unbound_camera_cannot_invent_history():
    tracker, review = Fusion(), Continuity()
    for t in range(0, 1200, 100):
        assert not review.step(frame(tracker, t, radar=False))


def test_camera_exposure_phase_can_change_but_every_decision_needs_a_fresh_frame():
    tracker, review, first = start()
    # The front runs at 24 Hz. At 10 Hz, successive selected images may
    # be separated by more than 100 ms despite both arriving on time.
    for now, stamp in ((390, 333), (490, 450), (590, 533)):
        image = Observation("front", stamp*MS, (stamp+10)*MS, (stamp+20)*MS,
                            (Box(315, 247, 325, 258, .96),), REAR_RIG)
        snap = tracker.step(now, Packet(now-90, now, (), ()), [image])
        item, = review.step(snap)
        assert item.label == first.label and item.radar_id is None
    # Repeated support is stale even with another polling timestamp.
    assert not review.step(replace(snap, radar=replace(snap.radar, now_ms=690)))


@pytest.mark.parametrize("misses", [1, 2, 3])
def test_pending_match_can_pause_once_but_never_confirm_on_a_prediction(misses):
    tracker, review, first = start()
    assert not review.step(frame(tracker, 300, camera=False))
    assert not review.step(frame(tracker, 400))
    for i in range(misses):
        assert not review.step(frame(tracker, 500+100*i, radar=False))
    snap = frame(tracker, 500+100*misses)
    result = review.step(snap)
    assert not snap.fused
    if misses == 1:
        item, = result
        assert item.radar_id == first.radar_id and item.label == first.label
        assert item.source == "full"
    else:
        assert not result


def test_edge_hint_needs_an_independent_full_view_and_live_measurement():
    tracker, review = Fusion(), Continuity()
    for t in (0, 100, 200, 300):
        box = Box(164, 163, 320, 240, .95) if t < 300 else Box(207, 162, 309, 240, .95)
        image = Observation("right", t*MS, (t+10)*MS, (t+20)*MS, (box,), REAR_RIG)
        radar = capture([Body(-1.1, 3.6, 0.)], t, 0, Effects(False, 0., 0., 90))
        snap = tracker.step(t+90, radar, [image])
        assert not snap.fused
        result = review.step(snap)
        if t < 300:
            assert not result
    item, = result
    assert item.source == "full" and item.radar_id is not None
    assert item.image.capture_ns == 300*MS


def test_competing_radar_targets_cannot_bootstrap_identity_or_reuse_a_hint():
    tracker, review = Fusion(), Continuity()
    for t in range(0, 500, 100):
        snap = frame(tracker, t)
        p, = snap.radar.tracks
        ambiguous = replace(snap, fused=(), radar=replace(
            snap.radar, tracks=(p, replace(p, track_id=p.track_id+1))))
        assert not review.step(ambiguous)
    assert not review.step(replace(frame(tracker, 500), fused=()))


def test_a_complete_outage_restarts_both_identities():
    tracker, review, old = start()
    for t in range(300, 1300, 100):
        assert not review.step(frame(tracker, t, radar=False, camera=False))
    assert not review.step(frame(tracker, 1300))
    assert not review.step(frame(tracker, 1400))
    current, = review.step(frame(tracker, 1500))
    assert current.label != old.label and current.radar_id != old.radar_id


def test_grader_separates_verified_visual_identity_from_a_shared_radar_track(monkeypatch):
    from tools.benchmarks import continuity_study as trial
    from perception.surround_fusion import Link
    from perception.visual_continuity import Identity

    tracker, _, _ = start()
    snaps = [frame(tracker, t, radar=t != 400) for t in (300, 400, 500)]
    monkeypatch.setattr(trial.study, "TICKS_10HZ", [18, 24, 30])
    snaps[2] = replace(snaps[2], radar=replace(snaps[2].radar, tracks=(
        replace(snaps[2].radar.tracks[0], track_id=9),)))
    labels = {}
    decisions = []
    for i, (view, rid) in enumerate([("rear", 1), ("rear", None), ("left", 9)]):
        image, = snaps[i].images
        snaps[i] = replace(snaps[i], images=(replace(image, view=view),))
        stamp = (300+i*100)*MS
        labels[view, stamp] = {3: image.tracks[0].last_box}
        decisions.append((Identity(7, Link(view, 1, stamp), rid, "full" if rid else "visual"),))
    bodies = {(4, t): {3: Body(30., 0., 0.)} for t in (18, 24, 30)}
    score = trial.identity_score(4, snaps, decisions, bodies, labels)
    assert score["verified"] == 3 and score["reacquired"] == 1
    assert score["handoffs"] == 1 and not score["same_radar"]
    decisions[2] = (replace(decisions[2][0], radar_id=None, source="visual"),)
    score = trial.identity_score(4, snaps, decisions, bodies, labels)
    assert not score["handoffs"]
    labels["left", 500*MS] = {4: snaps[2].images[0].tracks[0].last_box}
    assert trial.identity_score(4, snaps, decisions, bodies, labels)["reassigned"] == 1
    decisions[2] = (replace(decisions[2][0], radar_id=9, source="full"),)
    assert trial.identity_score(4, snaps, decisions, bodies, labels)["wrong"] == 1
