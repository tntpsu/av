"""Distant RGB training, exposure-time motion and independent review contracts."""
from dataclasses import asdict

import numpy as np
import pytest
import torch

from perception.image_tracks import ImageTracker, Observation
from perception.vehicle_mask import Box, VehicleDetector, components, vehicle_net
from tools.benchmarks import distant_vehicle_study as study
from tools.benchmarks.moving_camera import Exposure
from tools.benchmarks.review_moving_vehicles import track
from tools.benchmarks.train_distant_vehicles import training_maps

MS = 10**6


def test_learning_targets_use_visible_extent_and_ignore_paint_and_instance_order():
    label = np.zeros((40, 60), np.uint8)
    label[10:20, 4:7] = 1
    label[10:16, 20:26] = 5
    label[10:16, 26:33] = 7
    label[25:35, 40:51] = 3
    maps, boxes = training_maps(label)
    assert len(boxes) == 3
    assert not maps[:, :10, :2].any()
    assert maps[12, 25:27, 1].all() and not maps[12, 27, 1]
    assert maps[12, 18, 2] == maps[12, 21, 2] > maps[30, 44, 2]
    permuted = label.copy()
    permuted[label == 5] = 7
    permuted[label == 7] = 5
    assert np.array_equal(training_maps(permuted)[0], maps)


def test_contact_separates_two_boxes_and_restores_only_unique_rims():
    fg = np.zeros((20, 30))
    fg[4:11, 3:15] = .8
    contact = np.zeros_like(fg)
    contact[4:11, 8:10] = .9
    assert [b.size for b in components(fg)] == [(12, 7)]
    left, right = components(fg, contact)
    assert left.x0 == 3 and left.x1 == right.x0 == 9 and right.x1 == 15
    assert left.y0 == 4 and left.y1 == 11
    contact[:, 9] = 0.
    left, right = components(fg, contact)
    assert left.x1 == 8 and right.x0 == 9


@pytest.mark.parametrize("core_width", [0, 1, 2])
def test_no_split_on_unsupported_interior(core_width):
    fg = np.ones((2, 16))
    contact = np.zeros_like(fg)
    contact[:, core_width:core_width+1] = 1
    assert components(fg, contact) == components(fg)


@pytest.mark.parametrize("edge", [np.ones((4, 1)), np.full((4, 6), np.nan), np.ones((4, 6))*2])
def test_reject_malformed_contact_outputs(edge):
    with pytest.raises(ValueError):
        components(np.ones((4, 6)), edge)


def test_architecture_is_explicit_and_legacy_default_remains_compatible(tmp_path):
    path = tmp_path/"tiny.pt"
    model = vehicle_net(separate=True)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model[-1].bias.fill_(-3.)
    torch.save(model.state_dict(), path)
    with pytest.raises(RuntimeError):
        VehicleDetector(path)
    detector = VehicleDetector(path, separate=True)
    assert detector.detect(np.zeros((240, 320, 3), np.uint8)) == ()


def send(tracker, ms, x, width=5):
    stamp = ms*MS
    box = Box(x, 100, x+width, 105, .9)
    return tracker.step(stamp+20*MS, Observation("rear", stamp, stamp+10*MS, stamp+20*MS, (box,)))


def test_jitter_in_small_centers_does_not_turn_into_large_velocity():
    a = ImageTracker("rear")
    b = ImageTracker("rear", stable_motion=True)
    for i, x in enumerate((80, 81, 80, 81, 80)):
        before, after = [send(t, i*40, x).tracks[0] for t in (a, b)]
    assert abs(before.velocity_px_s[0]) > 5
    assert after.velocity_px_s[0] == pytest.approx(0)
    assert before.last_box == after.last_box
    assert before.status == after.status == "observed"


def test_motion_fits_real_intervals_and_never_reuses_expired_evidence():
    tracker = ImageTracker("rear", stable_motion=True)
    for t, x in ((0, 20), (50, 21), (100, 22)):
        send(tracker, t, x)
    coasting = tracker.step(175*MS)
    assert coasting.tracks[0].age_ns == 75*MS and not coasting.available
    t = send(tracker, 250, 25).tracks[0]
    assert t.velocity_px_s == pytest.approx((20., 0.))
    assert t.age_ns == 20*MS and t.local_id == 1
    assert tracker.step(551*MS).tracks == ()
    new = send(tracker, 600, 32).tracks[0]
    assert new.local_id == 2 and new.status == "tentative" and new.velocity_px_s == (0., 0.)


def test_near_motion_stays_on_previous_estimator():
    a = ImageTracker("rear")
    b = ImageTracker("rear", stable_motion=True)
    for i, x in enumerate((20, 23, 27, 34, 43)):
        assert send(a, i*100, x, 20) == send(b, i*100, x, 20)


def test_dropped_frames_absent_from_input_are_never_claimed_as_observed():
    from tools.benchmarks.moving_camera import deliveries
    rows = {f.key: {"boxes": [asdict(Box(15, 17, 20, 22, .95))]}
            for _, f, state in deliveries(4, "compound") if state == "received"}
    snapshots = track(4, rows, "compound", stable_motion=True)
    for key, snapshot in snapshots.items():
        assert snapshot.available == (key in rows)
        assert not snapshot.command_authority and snapshot.free_space == "unknown"
        if key not in rows:
            assert not any(t.status == "observed" for t in snapshot.tracks)
    assert snapshots["4-0180-front"].tracks[0].status == "coasting"
    assert snapshots["4-0207-front"].tracks == ()
    assert snapshots["4-0210-front"].tracks[0].status == "tentative"


def test_distance_counts_include_hidden_input_but_not_invisible_actor(monkeypatch):
    monkeypatch.setattr(study, "REVIEW", (4,))
    frames = [Exposure(4, t, "rear") for t in (4, 10, 16, 22)]
    monkeypatch.setattr(study, "exposures", lambda s: frames)
    tracker = ImageTracker("rear", stable_motion=True)
    snaps = {f.key: (send(tracker, i*100, 30) if i != 2 else tracker.step(220*MS))
             for i, f in enumerate(frames)}
    labels = {f.key: {3: Box(30, 100, 35, 105, 1.)} for f in frames}
    stations = {(4, f.tick): {3: (ds, 0.), 4: (100., 0.)}
                for f, ds in zip(frames, (39., 40., -40., 57.), strict=True)}
    totals, _ = study.diagnostics(labels, snaps, stations)
    assert totals == {"matched": 2, "visible": 3, "unavailable": 1}


def test_paired_motion_preserves_unmatched_denominators():
    result = study.paired_errors({"a": 7., "b": 1.}, {"b": .2, "c": .3})
    assert result["samples"] == result["before_only"] == result["after_only"] == 1
    assert result["before"]["mean_px"] == 1. and result["after"]["mean_px"] == .2


@pytest.mark.parametrize("corruption", ["none", "duplicate", "missing", "overlap", "nonfinite"])
def test_station_join_requires_the_exact_scene(monkeypatch, tmp_path, corruption):
    monkeypatch.setattr(study, "REVIEW", (4,))
    monkeypatch.setattr(study, "exposures", lambda s: [Exposure(s, 0, "front")])
    lines = [f"4,0,{actor},{10*actor},0" for actor in range(3, 8)]
    if corruption == "duplicate":
        lines.append(lines[-1])
    if corruption == "missing":
        lines.pop()
    if corruption == "overlap":
        lines[0] = "4,0,3,2,0"
    if corruption == "nonfinite":
        lines[0] = "4,0,3,nan,0"
    path = tmp_path/"stations.csv"
    path.write_text("episode,tick,instance,delta_s_m,lateral_m\n"+"\n".join(lines))
    if corruption == "none":
        assert study.station_labels(path)[4, 0][3] == (30., 0.)
    else:
        with pytest.raises(ValueError):
            study.station_labels(path)


def test_signed_review_counts_only_visible_distant_vehicles_and_preserves_loss():
    from collections import Counter
    from tools.benchmarks.review_distant_tracks import accumulate
    labels = {i: Box(i*10, 20, i*10+5, 26, 1.) for i in (3, 4, 5)}
    positions = {3: (40., 0), 4: (-40., 0), 5: (39., 0), 6: (70., 0)}
    counts = Counter()
    raw = [asdict(b) for b in labels.values()]
    snap = {"available": True, "tracks": [{"status": "observed", "last_box": raw[1]}]}
    accumulate(counts, labels, positions, snap, raw)
    assert counts["total_raw"] == counts["total_visible"] == 2
    assert counts["total_confirmed"] == counts["behind_confirmed"] == 1
    assert counts["ahead_confirmed"] == 0
    snap["available"] = False
    with pytest.raises(ValueError):
        accumulate(counts, labels, positions, snap, raw)
    snap["tracks"][0]["status"] = "coasting"
    accumulate(counts, labels, positions, snap, raw)
    assert counts["total_visible"] == 4 and counts["total_unavailable"] == 2
    assert counts["total_confirmed"] == 1 and counts["total_raw"] == 2
