"""Check synthetic traffic physics and guard the boundary between truth and observation."""
from collections import Counter

import numpy as np
import pytest

from tools.benchmarks.identity_review import ERRORS, summarize
from tools.benchmarks.varied_passes import fixture
from training.pass_variants import (CHANGES, COMPACT, LARGE, ONSET, RAMP, SEDAN, SIZES,
                                    displacement, foreground_boxes, pose_at, synthetic_image, trajectory)
from training.surround_sensor import Body


def paths():
    original, headings = {}, {}
    for t in range(0, 720, 6):
        original[5, t] = {k: Body(x+t/10, y, 6. if t else 0.)
                          for k, x, y in ((3, -40, -3.6), (4, -33, -3.6), (5, -31, 3.6))}
        for k in original[5, t]:
            headings[5, t, k] = 0.
    return original, headings


@pytest.mark.parametrize("delta", [-1.65, -1.2, 0., 1.2])
def test_speed_ramp_has_no_position_or_velocity_jump(delta):
    assert displacement(0., delta) == displacement(ONSET, delta) == 0.
    assert displacement(ONSET+RAMP, delta) == pytest.approx(delta*RAMP/2)
    for t, speed in ((ONSET, 0.), (ONSET+RAMP/2, delta/2), (ONSET+RAMP, delta)):
        for step in (-1e-5, 1e-5):
            assert (displacement(t+step, delta)-displacement(t, delta))/step == pytest.approx(speed, abs=1e-5)


@pytest.mark.parametrize("sizes", SIZES)
@pytest.mark.parametrize("profile", CHANGES)
def test_only_specified_actors_change_speed_and_size(sizes, profile):
    original, headings = paths()
    result = trajectory(original, headings, 5, sizes, profile)
    for k, dv, spec in zip((3, 4, 5), (*CHANGES[profile], 0.), SIZES[sizes], strict=True):
        p = result[5, 300][k]
        assert (p.length, p.width) == (spec.length, spec.width)
        assert result[5, 198][k].x == original[5, 198][k].x
        assert p.vx == pytest.approx(6+dv)
        assert p.vy == 0.
        assert original[5, 300][k].length == SEDAN.length
    assert result[5, 300][5].x == original[5, 300][5].x
    assert SIZES["small_behind"] == (COMPACT, LARGE, SEDAN)
    assert SIZES["large_behind"] == (LARGE, COMPACT, SEDAN)


def test_interpolation_uses_shorter_arc_and_continues_the_last_interval():
    path, headings = paths()
    headings[5, 0, 3], headings[5, 6, 3] = 179., -179.
    p, angle = pose_at(path, headings, 5, 3)[3]
    assert p.x == pytest.approx(-39.7)
    assert angle == 180.
    assert pose_at(path, headings, 5, 719)[3][0].x == pytest.approx(31.9)


def place(x, y, size):
    return Body(x, y, 0., 0., size.length, size.width), 0.


def test_occluded_car_has_no_individual_detection_or_truth_metadata():
    poses = {3: place(-30, 0, COMPACT), 4: place(-17, 0, LARGE)}
    hidden, mask, fraction = synthetic_image("rear", poses, "small_behind")
    solo = synthetic_image("rear", {4: poses[4]}, "small_behind")[0]
    assert fraction == 0 and not np.any(mask == 3)
    assert hidden == solo and len(hidden["boxes"]) == 1
    poses[4] = place(-17, 8, LARGE)
    separate, _, fraction = synthetic_image("rear", poses, "small_behind")
    assert fraction == 1 and len(separate["boxes"]) == 2
    assert all(set(q) == {"x0", "x1", "y0", "y1", "score"} for q in separate["boxes"])


@pytest.mark.parametrize("sign", [1, -1])
def test_front_stepped_roofs_rejected_using_foreground_only(sign):
    pair = {3: place(30., sign*4.4, COMPACT), 4: place(36.4, sign*4.7, LARGE)}
    raw, raster, _ = synthetic_image("front", pair, "small_behind", raw_front=True)
    assert len(raw["boxes"]) == 1 and raw["rejected"] == 0
    mask = (raster != 0).astype(np.uint8)
    assert foreground_boxes(mask, view="front") == ([], 1)
    assert synthetic_image("front", pair, "small_behind")[0] == {"boxes": [], "rejected": 1}
    for k in pair:
        alone = synthetic_image("front", {k: pair[k]}, "small_behind")[0]
        assert len(alone["boxes"]) == 1 and alone["rejected"] == 0


@pytest.mark.parametrize("fault", ["ego", "actor", "no_occlusion"])
def test_invalid_encounters_cannot_enter_the_denominator(fault):
    original, headings = paths()
    if fault == "ego":
        original[5, 0][4] = Body(0., 0., 0.)
    elif fault == "actor":
        original[5, 0][4] = Body(-35.5, -3.6, 0.)
    else:
        for t in range(0, 720, 6):
            original[5, t][4] = Body(-33+t/10, 12., 6.)
    with pytest.raises(ValueError, match="no measured occlusion" if fault == "no_occlusion" else "intersecting"):
        fixture(original, headings, 5, "small_behind", "steady")


@pytest.mark.parametrize("error", ERRORS)
def test_identity_errors_fail_after_writing_diagnostics(tmp_path, error):
    with pytest.raises(ValueError, match="identity error"):
        summarize(tmp_path, {"trial": Counter({error: 1})})
    assert (tmp_path/"hashes.json").is_file()


def test_interruption_grade_requires_a_return_and_excludes_both_endpoints(monkeypatch):
    from types import SimpleNamespace

    from perception.surround_fusion import Link
    from perception.visual_continuity import Identity
    from tools.benchmarks import identity_review

    snaps = [SimpleNamespace(radar=SimpleNamespace(now_ms=t)) for t in range(90, 890, 100)]
    monkeypatch.setattr(identity_review, "image_actors",
                        lambda snap, refs: {("rear", 1, 0): 3, ("left", 2, 0): 3, ("rear", 8, 0): 4})
    a = Identity(1, Link("rear", 1, 0), 10, "fused")
    b = Identity(1, Link("left", 2, 0), 11, "fused")
    c = Identity(2, Link("left", 2, 0), 18, "fused")
    other = Identity(5, Link("rear", 8, 0), 7, "fused")
    reports = [(), (a, other), (), (b,), (b,), (), (), (c,)]
    assert identity_review.interruptions(snaps, reports, {}) == [
        dict(actor=3, return_ms=390, missing_ms=100, retained=True),
        dict(actor=3, return_ms=790, missing_ms=200, retained=False),
    ]
