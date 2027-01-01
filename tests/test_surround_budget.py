"""Offline integrity checks for the disposable editor probe."""
import csv
import shutil

import pytest

from tools.benchmarks import surround_budget as budget


def rows(seconds=1, jpeg=False):
    for trial, mode in enumerate(budget.SEQUENCE):
        for second in range(seconds):
            for tick in range(60):
                mask = 1 + 2 * (tick % 5 in (0, 2))
                for view in range(min(mode, 3)):
                    phase = 0 if mode == 4 else view * 6 // min(mode, 3)
                    if tick % 6 == phase:
                        mask |= 4 << view
                encode = jpeg and mask > 1
                yield dict(trial=trial, mode=mode, second=second, tick=tick, mask=mask,
                           utc_ms=1000 * (1 + trial*(1+seconds) + second),
                           start_late_ms=0, submit_ms=2, wait_ms=1, work_ms=3,
                           encode_ms=int(encode), jpeg_bytes=100*int(encode))


def write_csv(file, samples):
    with file.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)


@pytest.fixture
def run(tmp_path):
    for name in budget.SOURCES:
        shutil.copyfile(budget.HERE / name, tmp_path / name)
    (tmp_path / "exit.json").write_text('{"editor":0,"monitor":0}')
    (tmp_path / "invocation.json").write_text(
        '["-batchmode","-executeMethod","SurroundBudgetCLI.Measure","-budgetSeconds","1"]')
    (tmp_path / "timebase.json").write_text('{"numer":125,"denom":3}')
    render = tmp_path / "render"
    render.mkdir()
    (render / "rig.txt").write_text("test\nGPU\nMetal\n0\n" + budget.sha(budget.TRACK) + "\n84.93")
    (render / "finished.txt").write_text("render-only")
    for i, name in enumerate(("front", "left", "rear", "right")):
        for w in ([640] if not i else [320, 640]):
            frame = bytes([0, 0, 0, 255, i+1, 0, 0, 255]) * (w * (w*3//4) // 2)
            (render / f"{name}-{w}.rgba").write_bytes(frame)
    write_csv(render / "ticks.csv", list(rows()))
    write_csv(tmp_path / "host.csv", [
        dict(utc_ms=250*i, user=i, system=i, nice=0, idle=8*i, gpu_pct=0, pressure=1,
             swapout_pages=12, editor_bytes=4096, editor_cpu_ticks=i*3_000_000) for i in range(100)])
    return tmp_path


def test_repetitions_and_counts(run):
    result = budget.audit(run, 1)
    assert result["static_candidates"] == ["staggered", "together", "large"]
    for key, arm in result["arms"].items():
        assert arm["pooled"]["host"]["host_busy_pct"] == 20
        for trial in arm["repeats"]:
            n = min(budget.NAMES.index(key), 3)
            assert trial["views"] == [60, 24] + [10]*n + [0]*(3-n)
            assert trial["host"]["samples"] == 4
            assert trial["host"]["editor_core_equivalents"] == pytest.approx(.5)


@pytest.mark.parametrize("change", ["lost", "duplicate", "phase", "clock", "nan", "sum", "jpeg"])
def test_reject_corruption(change):
    samples = list(rows(2))
    if change == "lost":
        samples.pop()
    elif change == "duplicate":
        samples[1] = samples[0]
    elif change == "phase":
        i = 3*120
        samples[i]["mask"], samples[i+2]["mask"] = samples[i+2]["mask"], samples[i]["mask"]
    elif change == "clock":
        samples[1]["utc_ms"] += 1
    elif change == "nan":
        samples[1]["start_late_ms"] = "nan"
    elif change == "sum":
        samples[1]["submit_ms"] = 1
    else:
        samples[0]["jpeg_bytes"] = 1024
    with pytest.raises(ValueError):
        budget.check_ticks(samples, 2, False)


def test_one_bad_reverse_repeat_cannot_hide_in_pool(run):
    samples = list(rows())
    samples[8*60].update(submit_ms=8, work_ms=9)
    write_csv(run / "render/ticks.csv", samples)
    result = budget.audit(run, 1)
    arm = result["arms"]["staggered"]
    assert arm["pooled"]["total"]["p99"] == 3
    assert arm["worst_p99"] == 9
    assert "staggered" not in result["static_candidates"]


def test_baseline_failure_blocks_entire_screen(run):
    samples = list(rows())
    samples[0].update(submit_ms=19, work_ms=20)
    write_csv(run / "render/ticks.csv", samples)
    assert budget.audit(run, 1)["static_candidates"] == []


def test_codec_and_scheduler_tails_are_separate(run):
    samples = list(rows(jpeg=True))
    samples[0].update(start_late_ms=20)
    samples[4*60].update(encode_ms=15)
    write_csv(run / "render/ticks.csv", samples)
    (run / "render/finished.txt").write_text("jpeg-85")
    with pytest.raises(ValueError, match="inconsistent capture settings"):
        budget.audit(run, 1)
    (run / "invocation.json").write_text(
        '["-batchmode","-executeMethod","SurroundBudgetCLI.Measure","-budgetSeconds","1","-budgetEncode"]')
    arms = budget.audit(run, 1)["arms"]
    assert arms["baseline"]["both_pass"]
    assert arms["baseline"]["pooled"]["due"]["over_frame"] == 1
    assert not arms["together"]["both_pass"]
    assert arms["together"]["pooled"]["total"]["over_frame"] == 1
    assert arms["together"]["pooled"]["work"]["over_frame"] == 0
    samples[0]["jpeg_bytes"] = 0
    with pytest.raises(ValueError, match="missing JPEG"):
        budget.check_ticks(samples, 1, True)


@pytest.mark.parametrize("file", ["exit.json", "render/rig.txt", "render/right-320.rgba",
                                  "surround_host.c", "render/finished.txt", "host.csv"])
def test_missing_evidence(run, file):
    (run / file).write_text("{}")
    with pytest.raises((ValueError, KeyError)):
        budget.audit(run, 1)


def test_full_frame_spike_overrides_acceptable_p99():
    group = budget.check_ticks(list(rows(2)), 2, False)[3]
    group[0].update(total=17)
    host = [dict(utc_ms=group[0]["utc"]+250*i, user=i, system=i, nice=0, idle=i,
                 gpu_pct=1, pressure=1, editor_bytes=1, editor_cpu_ticks=i) for i in range(8)]
    result = budget.summarize(group, host, 1)
    assert result["total"]["p99"] == 3
    assert not result["within_screen"]


def test_private_project_excludes_autoplay_and_cannot_overwrite(tmp_path, monkeypatch):
    from tools.benchmarks import run_surround_budget as runner
    src = tmp_path / "input"
    editor = src / "Assets/Scripts/Editor"
    editor.mkdir(parents=True)
    for folder in ("Packages", "ProjectSettings"):
        (src / folder).mkdir()
    for name in ("AutoPlayScene.cs", "AutoPlayScene.cs.meta", "JunctionPreviewCLI.cs"):
        (editor / name).write_text("test")
    monkeypatch.setattr(runner, "PROJECT", src)
    target = tmp_path / "private"
    runner.prepare(target, tmp_path)
    scripts = target / "Assets/Scripts/Editor"
    assert sorted(p.name for p in scripts.iterdir()) == [
        "CameraWorker.cs", "JunctionPreviewCLI.cs", "SurroundBudgetCLI.cs"]
    assert (editor / "AutoPlayScene.cs").read_text() == "test"
    assert not (editor / "SurroundBudgetCLI.cs").exists()
    with pytest.raises(FileExistsError):
        runner.prepare(target, tmp_path)


def test_closed_window_never_launches(tmp_path):
    from tools.benchmarks import run_surround_budget as runner
    with pytest.raises(TimeoutError):
        runner.measure(["must-not-launch"], tmp_path, 0)
