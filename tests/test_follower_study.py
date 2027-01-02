"""Evidence controls for independent slowing and same-mesh substitutions."""
from types import SimpleNamespace

import pytest

from perception.surround_fusion import Link
from perception.visual_continuity import Identity
from tools.benchmarks import identity_review
from tools.benchmarks.follower_study import verify_motion
from training.pass_variants import displacement, replacement_path
from training.surround_sensor import Body


@pytest.mark.parametrize("fault", [None, "same_label", "unmeasured", "one_hit", "unseen_prior"])
def test_replacement_requires_two_observed_owners(monkeypatch, fault):
    snaps = [SimpleNamespace(radar=SimpleNamespace(now_ms=t)) for t in (100, 200, 6400, 6500)]
    owners = {("rear", 1, 0): 3, ("rear", 2, 0): 5}
    monkeypatch.setattr(identity_review, "image_actors", lambda snap, refs: owners)
    old = Identity(1, Link("rear", 1, 0), 7, "fused")
    new = Identity(1 if fault == "same_label" else 2, Link("rear", 2, 0),
                   None if fault == "unmeasured" else 9, "visual" if fault == "unmeasured" else "fused")
    reports = [(old,), (old,), (new,), (new,)]
    if fault == "one_hit":
        reports[-1] = ()
    if fault == "unseen_prior":
        reports[0] = reports[1] = ()
    assert identity_review.replacement_score(snaps, reports, {}) == int(fault is None)


@pytest.mark.parametrize("sign", [-1, 1])
def test_clone_path_keeps_both_actors_in_view_of_the_grader(sign):
    original, headings = {}, {}
    for tick in range(0, 720, 6):
        x = -57+6.8*tick/60
        original[5, tick] = {3: Body(x, sign*3.6, 6.8), 4: Body(x+6, sign*3.6, 6.8)}
        headings[5, tick, 3] = 0.
    path, angles = replacement_path(original, headings, 5)
    for tick in range(0, 720, 6):
        assert set(path[5, tick]) == {3, 4, 5}
        assert path[5, tick][5].y == pytest.approx(sign*3.6)
        assert path[5, tick][3].length == path[5, tick][5].length
        assert angles[5, tick, 5] == 0
    assert path[5, 180][3].x > path[5, 180][5].x
    assert path[5, 660][3].x < path[5, 660][5].x
    assert path[5, 714][3].x < -5 and path[5, 714][3].y == 0
    assert path[5, 714][5].vx == pytest.approx(6.8-1.65)


@pytest.mark.parametrize("fault", [None, "no_slowing", "missing_actor", "teleport", "wrong_case"])
def test_measured_station_evidence_cannot_be_replaced_by_mode_name(tmp_path, fault):
    with (tmp_path/"stations.csv").open("w") as stream:
        stream.write("episode,tick,instance,delta_s_m,lateral_m\n")
        for scene in (5, 6):
            for tick in range(0, 720, 6):
                t = tick/60
                dx = displacement(t, 0 if fault == "no_slowing" else -1.65)
                if tick == 510 and fault == "teleport":
                    dx += 3
                stream.write(f"{scene},{tick},3,{-57+6.8*t+dx},3.6\n")
                stream.write(f"{scene},{tick},4,{-51+6.8*t},3.6\n")
                if tick != 204 or fault != "missing_actor":
                    stream.write(f"{scene},{tick},5,{-38+3.6*t},-3.6\n")
    if not fault:
        verify_motion(tmp_path, False)
    else:
        with pytest.raises(ValueError):
            verify_motion(tmp_path, fault == "wrong_case")
