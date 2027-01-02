"""Paired motion can reconnect a label only after independent, fresh evidence."""
from dataclasses import asdict, replace
from math import cos, sin

import pytest

from perception import image_tracks as camera
from perception import surround_fusion as fusion
from perception import surround_tracking as radar
from perception.pass_history import PassReacquisition
from perception.reacquisition import History, separated
from perception.surround_radar import RIG
from perception.vehicle_mask import Box
from perception.visual_continuity import Identity, MS


def echo(key, x, y, status="observed", age=90):
    return radar.Estimate(key, (x, y, 6., 0.), (), age, status, ("right" if y > 0 else "left",))


def detection(image, track, local_id):
    ox, oy, yaw, f = fusion.optics(image)
    x, y, vx, vy = track.state
    x, y = x-ox-.09*vx, y-oy-.09*vy
    z = cos(yaw)*x+sin(yaw)*y
    width, height = camera.dimensions(image)
    u = round(width/2+f*(cos(yaw)*y-sin(yaw)*x)/z)
    v = min(height, round(height/2+fusion.HEIGHT*f/z))
    box = Box(u-5, v-10, u+5, v, .99)
    return camera.Estimate(local_id, box, 20*MS, "observed", box.center, (0., 0.))


def stream(view="rear", *, birth=None, stop=None):
    flank = view != "rear"
    birth = birth if birth is not None else (54 if flank else 32)
    stop = stop if stop is not None else (68 if flank else birth+5)
    lost = 9
    for i in range(stop+1):
        stamp = 100*i
        x = (-60. if birth > 59 else -43.)+.6*i
        y = -3.6 if view == "left" else 3.6
        lead = echo(2, x+6, y*min(1., i/(lost+1)))
        follower = echo(1, x, y)
        new = echo(3, x, y)
        tracks = [lead]
        if i <= lost:
            tracks.append(follower)
        elif i <= lost+4:
            tracks.append(replace(follower, status="coasting", age_ms=90+(i-lost)*100))
        elif i >= birth:
            tracks.append(new)
        if flank and i > 63:
            tracks = [t for t in tracks if t.track_id != 2]
            if i <= 67:
                tracks.append(replace(lead, status="coasting", age_ms=90+(i-63)*100))
        scan = radar.Snapshot(stamp+90, stamp, tuple(RIG), tuple(tracks), 0)
        rear = camera.WideSnapshot("rear", (stamp+20)*MS, True, (), 0, calibration=camera.BALANCED_RIG)
        images = [rear]
        if flank and i >= 65:
            side = replace(rear, view=view)
            images.append(replace(side, tracks=(detection(side, new, 33), detection(side, lead, 22))))
        item = follower if i <= lost else lead if lost+4 < i < birth else new if i == stop else None
        if item:
            label = item.track_id*11
            if not flank or i != stop:
                images[0] = replace(rear, tracks=(detection(rear, item, label),))
            link = fusion.Link(view if i == stop else "rear", label, stamp*MS)
            fused = (fusion.Fused(item.track_id, item.state, (), link, (link,)),)
            identities = (Identity(label, link, item.track_id, "fused"),)
        else:
            fused = identities = ()
        yield fusion.Snapshot(scan, tuple(images), fused, 0, 0), identities


def replay(rows, *, enabled=True, track_blocker=False, continuity=False, slowing=False):
    linker = PassReacquisition(track_blocker=track_blocker, continuity=continuity, slowing=slowing) if enabled else None
    history = History(linker=linker)
    events = []
    for snap, items in rows:
        updated, links = history.step(snap, items)
        expected = separated(snap, items)
        assert tuple(replace(q, label=i.label) for q, i in zip(updated, expected, strict=True)) == expected
        events.extend(links)
    return updated[0], events


@pytest.mark.parametrize("view", ["rear", "left", "right"])
@pytest.mark.parametrize("track_blocker,continuity,slowing", [
    (False, False, False), (True, False, False), (True, True, False), (True, True, True)])
def test_rejoin_only_after_an_independently_confirmed_split(view, track_blocker, continuity, slowing):
    rows = list(stream(view))
    before = [asdict(snap) for snap, _ in rows]
    original, old_links = replay(rows, enabled=False)
    result, links = replay(rows, track_blocker=track_blocker, continuity=continuity, slowing=slowing)
    assert original.label == 33 and not old_links
    assert result.label == 11 and result.radar_id == 3
    link, = links
    assert (link.old_radar, link.new_radar, link.blocker) == (1, 3, 2)
    assert link.lost_ms == 990 and link.linked_ms == rows[-1][0].radar.now_ms
    assert before == [asdict(snap) for snap, _ in rows]


@pytest.mark.parametrize("fault", [
    "no_blocker", "wrong_order", "other_blocker", "changed_speed", "replacement", "rival", "blind",
    "no_rear", "missing_radar", "ambiguous", "skipped", "no_fusion", "stale", "early_report",
    "tentative", "no_witness", "prior_neighbor", "crossing", "late_return", "late_image",
])
@pytest.mark.parametrize("track_blocker,continuity,slowing", [
    (False, False, False), (True, False, False), (True, True, False), (True, True, True)])
def test_motion_history_rejects_uncertain_predecessors(fault, track_blocker, continuity, slowing):
    rows = list(stream(birth=61 if fault == "late_return" else 32,
                       stop=51 if fault == "late_image" else None))
    if fault == "skipped":
        rows.pop(20)
    for i, (snap, items) in enumerate(rows):
        scan = snap.radar
        images, fused = snap.images, snap.fused
        tracks = list(scan.tracks)
        if i == 22:
            if fault == "no_blocker":
                tracks.clear()
                fused = items = ()
            elif fault == "other_blocker":
                tracks[0] = replace(tracks[0], track_id=99)
                fused = items = ()
            elif fault == "changed_speed":
                tracks[0] = replace(tracks[0], state=(-23.8, 3.6, 2., 0.))
            elif fault == "blind":
                tracks.clear()
                images = fused = items = ()
                scan = replace(scan, healthy=())
            elif fault == "no_rear":
                images = fused = items = ()
            elif fault == "missing_radar":
                scan = replace(scan, healthy=("right",))
            elif fault == "ambiguous":
                scan = replace(scan, ambiguous_returns=1)
            elif fault == "crossing":
                tracks.append(echo(7, -29.8, 3.6, "tentative"))
        if fault == "no_witness" and 9 < i < 14:
            tracks.pop()
        if fault == "prior_neighbor" and i < 32:
            tracks.append(echo(3, -60, -3.6))
        if i == 34:
            if fault == "wrong_order":
                tracks[0], tracks[1] = replace(tracks[1], track_id=2), replace(tracks[0], track_id=3)
            elif fault == "replacement":
                tracks[1] = echo(3, -22.6, -3.6)
            elif fault == "rival":
                tracks.append(echo(9, -22.8, 3.6, "tentative"))
            elif fault == "early_report":
                items = (Identity(42, fusion.Link("rear", 42, i*100*MS), 3, "full"),)
        if i == len(rows)-1:
            if fault == "no_fusion":
                fused = ()
            elif fault == "stale":
                images = (replace(images[0], now_ns=images[0].now_ns-100*MS),)
            elif fault == "tentative":
                tracks.append(echo(77, -20.8, 3.6, "tentative"))
        rows[i] = replace(snap, radar=replace(scan, tracks=tuple(tracks)), images=images, fused=fused), items
    item, links = replay(rows, track_blocker=track_blocker, continuity=continuity, slowing=slowing)
    assert not links and item.label == 33


@pytest.mark.parametrize("fault", ["merged", "order", "lost", "unrelated", "changed_id", "rival_box"])
@pytest.mark.parametrize("track_blocker,continuity,slowing", [
    (False, False, False), (True, False, False), (True, True, False), (True, True, True)])
def test_flank_confirmation_needs_a_separate_consistent_leader(fault, track_blocker, continuity, slowing):
    rows = list(stream("right"))
    i = -2 if fault in ("changed_id", "unrelated") else -1
    snap, items = rows[i]
    rear, flank = snap.images
    target, lead = flank.tracks
    tracks = (target, lead)
    if fault == "merged":
        tracks = (target, replace(lead, last_box=target.last_box))
    elif fault == "order":
        tracks = (target, replace(lead, last_box=Box(450, 151, 460, 163, .99)))
    elif fault == "lost":
        tracks = (target,)
    elif fault == "unrelated":
        tracks = (target, replace(lead, last_box=Box(5, 123, 15, 135, .9)))
    elif fault == "changed_id":
        tracks = (target, replace(lead, local_id=78))
    elif fault == "rival_box":
        tracks += (replace(target, local_id=81, status="tentative"),)
    rows[i] = replace(snap, images=(rear, replace(flank, tracks=tracks))), items
    item, links = replay(rows, track_blocker=track_blocker, continuity=continuity, slowing=slowing)
    assert not links and item.label == 33


@pytest.mark.parametrize("view", ["left", "right"])
@pytest.mark.parametrize("fault", [None, "absent", "stale", "id", "coast", "ambiguous", "rival"])
def test_fusion_can_lag_only_an_uninterrupted_flank_return(view, fault):
    rows = list(stream(view, birth=51))
    snap, items = rows[67]
    rear, side = snap.images
    target, leader = side.tracks
    scan = snap.radar
    if fault == "absent":
        side = replace(side, available=False)
    elif fault == "stale":
        target = replace(target, age_ns=120*MS)
    elif fault == "id":
        target = replace(target, local_id=45)
    elif fault == "ambiguous":
        side = replace(side, ambiguous_boxes=1)
    elif fault == "coast":
        scan = replace(scan, tracks=tuple(replace(t, status="coasting") if t.track_id == 3 else t
                                          for t in scan.tracks))
    elif fault == "rival":
        rival = next(t for t in scan.tracks if t.track_id == 3)
        scan = replace(scan, tracks=scan.tracks+(replace(rival, track_id=99),))
    rows[67] = replace(snap, radar=scan, images=(rear, replace(side, tracks=(target, leader)))), items
    before, old_links = replay(rows, track_blocker=True)
    assert before.label == 33 and not old_links
    after, links = replay(rows, track_blocker=True, continuity=True)
    assert after.label == (33 if fault else 11)
    assert len(links) == (0 if fault else 1)


@pytest.mark.parametrize("fault", [None, "outlier", "coast", "replaced"])
def test_speed_trend_requires_five_consistent_observations(fault):
    rows = list(stream())
    for i in (6, 9):
        snap, items = rows[i]
        lead, old = snap.radar.tracks
        if i == 9:
            old = replace(old, state=(*old.state[:2], 6.9, 0.))
        elif fault == "coast":
            old = replace(old, status="coasting")
        elif fault == "outlier":
            old = replace(old, state=(*old.state[:2], 4.9, 0.))
        elif fault == "replaced":
            old = replace(old, track_id=88)
        rows[i] = replace(snap, radar=replace(snap.radar, tracks=(lead, old))), items
    assert not replay(rows, track_blocker=True)[1]
    item, links = replay(rows, track_blocker=True, continuity=True)
    assert item.label == (33 if fault else 11)
    assert len(links) == (0 if fault else 1)


@pytest.mark.parametrize("options", [dict(continuity=True), dict(track_blocker=True, continuity=1)])
def test_continuity_needs_explicit_blocker_observer(options):
    with pytest.raises(ValueError, match="Continuity"):
        PassReacquisition(**options)


@pytest.mark.parametrize("dv", [-1.5, 1.5])
@pytest.mark.parametrize("fault", [None, "constant_leader", "inconsistent_motion", "other_direction", "gap"])
def test_speed_change_needs_independent_measured_leader_motion(dv, fault):
    rows = list(stream())
    for i, (snap, items) in enumerate(rows):
        # Speed ramp from 1.6 to 3.2 seconds. At the return the original
        # constant-speed reverse projection misses by over two metres.
        t = max(0., (i-16)/10)
        dx = dv*(t*t/3.2 if t < 1.6 else t-.8)
        change = dv*min(t/1.6, 1.)
        tracks = []
        for track in snap.radar.tracks:
            x, y, vx, vy = track.state
            offset, speed = dx, change
            if track.track_id == 2:
                if fault == "constant_leader":
                    speed = offset = 0.
                elif fault == "inconsistent_motion" and 16 < i < 32:
                    speed = 0.
                elif fault == "other_direction":
                    speed = -change
                elif fault == "gap" and 23 <= i <= 25:
                    track = replace(track, status="coasting", age_ms=100*(i-22))
            tracks.append(replace(track, state=(x+offset, y, vx+speed, vy)))
        if items:
            owner = next(t for t in tracks if t.track_id == items[0].radar_id)
            rear = snap.images[0]
            box = detection(rear, owner, items[0].image.local_id)
            snap = replace(snap, images=(replace(rear, tracks=(box,)),),
                           fused=(replace(snap.fused[0], state=owner.state),))
        rows[i] = replace(snap, radar=replace(snap.radar, tracks=tuple(tracks))), items
    assert not replay(rows, track_blocker=True)[1]
    item, links = replay(rows, track_blocker=True, continuity=True)
    assert item.label == (33 if fault else 11)
    assert len(links) == (0 if fault else 1)


def independently_slowing(fault=None):
    # The follower decelerates at 0.75 m/s² for 2 s, starting at loss.
    # Recorded speeds and gaps, without the trajectory parameters, reach the observer.
    rows = list(stream())
    for i, (snap, items) in enumerate(rows):
        tracks = []
        dt = max(0., (i-9)/10)
        elapsed = min(2., dt)
        travel = -.75*elapsed*(dt-elapsed/2)
        for track in snap.radar.tracks:
            x, y, vx, vy = track.state
            if track.track_id == 3:
                x += travel
                vx -= .75*elapsed
                if fault == "other_lane":
                    y = -y
                elif fault == "too_far":
                    x -= 1.8
                elif fault == "wrong_speed":
                    vx = 6.
                elif fault == "excessive_braking":
                    vx = 3.5
                elif fault == "sideways":
                    vy = 2.
                elif fault == "coast" and i == 35:
                    track = replace(track, status="coasting")
            if fault == "lost_prior" and i == 6 and track.track_id == 1:
                track = replace(track, status="coasting")
            if fault == "leader_miss" and i == 34 and track.track_id == 2:
                track = replace(track, status="coasting")
            tracks.append(replace(track, state=(x, y, vx, vy)))
        if i == 29 and fault in ("replacement", "tentative"):
            # This competing radar ID is already gone when the rear camera
            # separates the clone. It is outside the fixed-spacing corridor.
            tracks.append(echo(8, -29.1, 3.6, "tentative" if fault == "tentative" else "observed"))
        if i == 34 and fault == "neighbor":
            tracks.append(echo(7, -24.8, 3.6))
        if i == 25 and fault == "blind":
            snap = replace(snap, radar=replace(snap.radar, healthy=()), images=(), fused=())
            tracks, items = [], ()
        if i == len(rows)-1:
            new = next(p for p in tracks if p.track_id == 3)
            rear = snap.images[0]
            box = detection(rear, new, 33)
            snap = replace(snap, images=(replace(rear, tracks=(box,)),),
                           fused=(replace(snap.fused[0], state=new.state),))
        rows[i] = replace(snap, radar=replace(snap.radar, tracks=tuple(tracks))), items
    return rows


@pytest.mark.parametrize("fault", [
    None, "replacement", "tentative", "neighbor", "lost_prior", "other_lane", "too_far",
    "wrong_speed", "excessive_braking", "sideways", "coast", "leader_miss", "blind",
])
def test_independent_slowing_reconnects_only_a_distinct_supported_follower(fault):
    rows = independently_slowing(fault)
    assert not replay(rows, track_blocker=True, continuity=True)[1]
    item, links = replay(rows, track_blocker=True, continuity=True, slowing=True)
    assert item.label == (11 if fault is None else 33)
    assert len(links) == int(fault is None)
    if links:
        assert (links[0].old_radar, links[0].new_radar, links[0].blocker) == (1, 3, 2)
        assert links[0].linked_ms == rows[-1][0].radar.now_ms


@pytest.mark.parametrize("options", [dict(slowing=True), dict(track_blocker=True, continuity=True, slowing=1)])
def test_independent_slowing_is_opt_in(options):
    with pytest.raises(ValueError, match="slowing"):
        PassReacquisition(**options)
