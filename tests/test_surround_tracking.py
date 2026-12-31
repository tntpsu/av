"""Sensor boundary, time alignment, association, uncertainty and development replay."""
from dataclasses import asdict, replace
import gzip
import json
from math import pi

import numpy as np
import pytest

from perception.surround_radar import Detection, Packet
from perception.surround_replay import encode, replay, run
from perception.surround_tracking import Tracker, advance, innovation
from training.surround_metrics import inspect_episode, match
from training.surround_sensor import Body, CLEAN, DEGRADED, capture, ray
from training.surround_study import fixture


def front(t, distance=25., rate=0., delay=0):
    return Packet(t, t+delay, ("front",), (Detection("front", distance, 0., rate),))


@pytest.mark.parametrize("side,name", [(-1, "left"), (1, "right")])
def test_blind_zone_reveal_and_visible_control(side, name):
    s = fixture("occlusion", side, 0)
    assert ray(name, s[1], s)[0] == "blocked"
    assert len(capture(s, 0, 3, CLEAN).returns) == 1
    assert ray(name, s[1], (s[1],))[0] == "visible"
    assert capture(fixture("blind", side, 0), 0, 3, CLEAN).returns == ()
    tracker = Tracker()
    for tick in range(31):
        actors = fixture("occlusion", side, tick/10)
        snap = tracker.step(tick*100, capture(actors, tick*100, 0, CLEAN))
        if tick < 10:
            assert len(snap.tracks) == 1
        assert snap.free_space == "unknown" and not snap.command_authority
    assert len(snap.tracks) == 2
    assert snap.tracks[0].track_id == 1
    for estimate, body in zip(snap.tracks, actors, strict=True):
        assert estimate.status == "observed"
        assert np.allclose(estimate.state, (body.x, body.y, body.vx, body.vy), atol=.03)


def test_front_offsets_range_rate_and_geometric_limits():
    a = Body(12.2, 0., -3.)
    hit, = capture((a,), 0, 7, CLEAN).returns
    assert hit.range_m == pytest.approx(10.)
    assert hit.bearing_rad == 0 and hit.rate_mps == -3.
    assert not capture((Body(63., 0., 0.),), 0, 7, CLEAN).returns
    assert not capture((Body(-100., 0., 0.),), 0, 7, CLEAN).returns
    assert not capture((a,), 0, 7, replace(CLEAN, miss=1.)).returns
    rear = Body(-22., 3.6, 4.)
    r = ray("right", rear, (rear,))[1]
    assert -4 < r.rate_mps < -3.9
    assert not capture((rear,), 0, 7, CLEAN, healthy=()).returns


@pytest.mark.parametrize("field", ["actor_id", "lane", "speed", "trajectory", "truth", "visibility", "group"])
def test_truth_keys_rejected_at_both_levels(field):
    packet = front(0).wire()
    with pytest.raises(ValueError):
        Packet.parse(dict(packet, **{field: 1}))
    packet["returns"][0][field] = 0
    with pytest.raises(ValueError):
        Packet.parse(packet)


@pytest.mark.parametrize("bad", [
    {"range_m": np.nan}, {"range_m": True}, {"range_m": -1}, {"range_m": 70},
    {"rate_mps": np.inf}, {"bearing_rad": pi}, {"sensor": "oracle"},
])
def test_invalid_measurement(bad):
    row = front(0).wire()
    row["returns"][0].update(bad)
    with pytest.raises(ValueError):
        Packet.parse(row)


@pytest.mark.parametrize("bad", [
    {"capture_ms": -1}, {"capture_ms": True}, {"capture_ms": 10},
    {"receipt_ms": 251}, {"healthy": []}, {"healthy": ["front", "front"]},
    {"calibration": "other"}, {"healthy": ["right"]},
])
def test_invalid_scan(bad):
    with pytest.raises(ValueError):
        Packet.parse(dict(front(0).wire(), **bad))


def test_same_capture_two_sensors_only_counts_once():
    scene = (Body(-32., 0., 3.),)
    p = capture(scene, 0, 1, CLEAN)
    assert len(p.returns) == 2
    tracker = Tracker()
    t, = tracker.step(0, p).tracks
    assert t.status == "tentative" and t.last_sensors == ("left", "right")
    t, = tracker.step(100, capture((Body(-31.7, 0., 3.),), 100, 1, CLEAN)).tracks
    assert t.status == "observed" and t.track_id == 1
    assert np.allclose(t.state, (-31.7, 0., 3., 0.), atol=.01)


def test_duplicate_cannot_create_second_track_or_refresh():
    tracker = Tracker()
    p = front(0)
    t, = tracker.step(0, replace(p, returns=p.returns*2)).tracks
    assert t.status == "tentative"
    with pytest.raises(ValueError):
        tracker.step(50, p)
    assert tracker.step(251).tracks == ()


def test_outage_expiry_new_identity_and_no_clear():
    tr = Tracker()
    tr.step(0, front(0))
    a, = tr.step(100, front(100)).tracks
    b, = tr.step(400, Packet(400, 400, (), ())).tracks
    assert b.status == "coasting" and b.age_ms == 300
    assert b.covariance[0][0] > a.covariance[0][0]
    empty = tr.step(601)
    assert empty.tracks == () and empty.free_space == "unknown" and not empty.healthy
    new, = tr.step(700, front(700)).tracks
    assert new.track_id != a.track_id and new.status == "tentative"


def test_capture_time_projection_and_rejected_packets_do_not_advance_clock():
    a, b = Tracker(), Tracker()
    for tracker in (a, b):
        tracker.step(100, front(0, 30., -5., 100))
    for now, p in [(100, None), (120, front(100, delay=100)), (351, front(100)), (120, front(0))]:
        with pytest.raises(ValueError):
            a.step(now, p)
    a.step(150)  # reading now cannot change the capture-time posterior
    p = front(100, 29.5, -5., 100)
    snap = a.step(200, p)
    assert snap == b.step(200, p)
    assert snap.tracks[0].state[0] == pytest.approx(31.2, abs=.01)
    assert snap.tracks[0].age_ms == 100


def test_ambiguous_competitors_do_not_renew_a_track():
    tr = Tracker()
    tr.step(0, front(0))
    tr.step(100, front(100))
    packet = Packet(200, 200, ("front",), (front(200, 24.9).returns[0], front(200, 25.1).returns[0]))
    snap = tr.step(200, packet)
    assert snap.ambiguous_returns == 2
    t, = snap.tracks
    assert t.age_ms == 100 and t.status == "coasting"


def test_seeded_measurements_and_order_invariance():
    s = (Body(30., 0., 2.), Body(-25., 3.6, 4.), Body(-22., -3.6, 1.))
    a, b = Tracker(), Tracker()
    for stamp in range(0, 1200, 100):
        p = capture(s, stamp, 91)
        assert p == capture(s[::-1], stamp, 91)
        q = replace(p, returns=p.returns[::-1], healthy=p.healthy[::-1])
        assert a.step(p.receipt_ms, p) == b.step(q.receipt_ms, q)
    assert capture(s, 0, 7) != capture(s, 0, 8)
    ghost = capture((), 0, 4, replace(DEGRADED, clutter=1.))
    assert len(ghost.returns) == 3
    assert all(t.status == "tentative" for t in Tracker().step(100, ghost).tracks)


def test_jacobian_and_uncertainty_composition():
    x = np.array([-20., 3.6, 2., .6])
    p = np.eye(4)
    hit = Detection("right", 19., .97, -2.)
    h = innovation(x, p, hit)[2]
    eps = 1e-6
    finite = np.column_stack([(innovation(x-e, p, hit)[1]-innovation(x+e, p, hit)[1])/(2*eps)
                              for e in eps*np.eye(4)])
    assert np.allclose(h, finite, atol=1e-7)
    left = advance(*advance(x, p, .2), .3)
    right = advance(x, p, .5)
    assert all(np.allclose(a, b) for a, b in zip(left, right, strict=True))


def test_isolated_replay_deterministic_and_causal(tmp_path):
    frames = [fixture("reaccelerate", -1, i/10) for i in range(81)]
    packets = [capture(s, i*100, 5).wire() for i, s in enumerate(frames[:-1])]
    assert list(replay(packets[:30])) == list(replay(packets))[:30]
    source = tmp_path/"only-packets.gz"
    with gzip.open(source, "wb") as f:
        f.write(encode(packets))
    first, second = tmp_path/"first.gz", tmp_path/"second.gz"
    run(source, first)
    run(source, second)
    assert first.read_bytes() == second.read_bytes()
    with pytest.raises(FileExistsError):
        run(source, first)
    truth = dict(group="fixture", frames=[[asdict(b) for b in row] for row in frames])
    with gzip.open(first) as f:
        snaps = json.loads(f.readline())
    result = inspect_episode(truth, snaps)
    assert result.counts["visible"] == 80
    assert result.counts["matched"] > 65
    assert result.result()["matched_p95"][2] < 1.2
    with pytest.raises(ValueError):
        inspect_episode(truth, snaps[:-1])


def test_evaluator_does_not_reuse_estimate():
    one = dict(state=(1., 0., 0., 0.))
    assert match([Body(1., 0., 0.), Body(2., 0., 0.)], [one]) == {0: one}
    assert not match([Body(5., 0., 0.)], [one])


def test_outlier_cannot_take_over_existing_identity():
    tracker = Tracker()
    for i, d in enumerate([25., 25., 25., 26.6, 25.8]):
        frame = tracker.step(i*100, front(i*100, d))
    assert [(t.track_id, t.status) for t in frame.tracks] == [(1, "observed"), (2, "tentative")]


def test_opposite_flanks_same_range_remain_distinct():
    tracker = Tracker()
    for i in range(10):
        scene = [Body(-37.+i*.1, y, 1.) for y in (-3.6, 3.6)]
        frame = tracker.step(i*100, capture(scene, i*100, 6, CLEAN))
        assert len(frame.tracks) == 2
        assert [t.track_id for t in frame.tracks] == [1, 2]
        assert frame.tracks[0].state[1] < 0 < frame.tracks[1].state[1]
    assert all(t.status == "observed" for t in frame.tracks)


def test_bounded_experiment_and_reporting(tmp_path):
    from training.surround_review import render
    from training.surround_study import study

    folder = tmp_path/"run"
    study(folder, 1024, 1)
    result = json.loads((folder/"metrics.json").read_text())
    for arm in ("clean", "degraded"):
        group = result[arm]["dynamic"]
        c = group["counts"]
        assert group["worlds"] == 5 and c["episodes"] == 20
        assert c["anchors"] == 80 and c["startup_anchors"] == 20
        assert c["visible"]+c["outside"]+c["occluded"] == c["bodies"]
        assert c["beyond_front_range"]+c["outside_rear"]+c["front_blind_sector"] == c["outside"]
        assert c["visible_observed"] <= c["visible_matched"] <= c["visible"]
        assert c["triple_history"] <= c["triple_history_including_coast"] <= 60
        assert result[arm]["families"]["blind"]["counts"]["visible"] == 0
        assert result[arm]["command_authority"] is False
    assert result["clean"]["dynamic"]["counts"]["visible"] == result["degraded"]["dynamic"]["counts"]["visible"]
    html = tmp_path/"replay.html"
    render(folder, html)
    assert "Hidden follower" in html.read_text() and "__CASES__" not in html.read_text()
    with pytest.raises(FileExistsError):
        study(folder, 1024, 1)
    with (folder/"degraded-tracks.jsonl.gz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="Unverified"):
        render(folder, tmp_path/"changed.html")
