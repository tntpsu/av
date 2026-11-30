"""A scenario YAML names its config overlay; the launcher applies it; the lint FAILs a recording run without it.

T-ACC-SCENARIO-OVERLAY-DROP (2026-11-15): the 11-14 nightly launched G1 / G2 / H6 with no --config, G2 read TTC 1.84 s on
the base ACC block (headway 1.5 s, IDM max accel 2.0, max speed 12) and the sweep reported it as a G2 regression for two
nights. The overlay mapping lived only in the gitignored `.claude/docs/scenario_registry.md`, read by an agent.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import h5py
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools" / "debug_visualizer"))

from backend import invariant_lint as il  # noqa: E402

SCENARIOS = sorted((REPO / "tracks" / "scenarios").glob("*.yml"))


@pytest.mark.parametrize("yml", SCENARIOS, ids=lambda p: p.stem)
def test_every_scenario_names_an_existing_overlay(yml):
    cfg = il.scenario_config_header(yml.stem)
    assert cfg, f"{yml.name} has no '# config:' header"
    assert (REPO / cfg).is_file(), f"{yml.name} names {cfg}, which does not exist"


def test_the_corridor_overlay_is_the_highway_acc_block_and_nothing_else():
    """2026-11-27 (O2): corridor scenarios run the production stack at the base 12 m/s target, so their overlay has no speed key to carry
    (CLAUDE.md Key Constraint 8) — and its ACC block is the highway scenarios', so a corridor result differs from H2–H11 by the ROAD only."""
    import yaml
    corridor = yaml.safe_load((REPO / "config" / "acc_corridor.yaml").read_text())
    highway = yaml.safe_load((REPO / "config" / "acc_highway.yaml").read_text())
    assert set(corridor) == {"acc"}
    assert corridor["acc"] == highway["acc"]


def test_every_corridor_scenario_runs_on_the_corridor_overlay():
    """A scenario whose road is a corridor (`# base: tracks/corridors/…`) names the corridor overlay: acc_highway.yaml would raise its target to 15 m/s."""
    corridor_scenarios = [y for y in SCENARIOS if any(ln.startswith("# base: tracks/corridors/") for ln in y.read_text().splitlines()[:40])]
    assert len(corridor_scenarios) >= 6
    for y in corridor_scenarios:
        assert il.scenario_config_header(y.stem) == "config/acc_corridor.yaml", y.name


def _launcher_block() -> str:
    lines = (REPO / "start_av_stack.sh").read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if "T-ACC-SCENARIO-OVERLAY-DROP" in l) - 1
    end = next(i for i in range(start + 1, len(lines)) if lines[i] == "fi")
    return "\n".join(lines[start:end + 1])


def _run_block(track: str, passthrough: str = "", env_extra: str = "") -> str:
    script = f"""
RED=''; BLUE=''; NC=''
SCRIPT_DIR={REPO}
has_passthrough_arg() {{ local n="$1"; shift || true; for a in "$@"; do [ "$a" = "$n" ] && return 0; done; return 1; }}
TRACK_YAML_PATH={track}
PASSTHROUGH_ARGS=({passthrough})
{env_extra}
{_launcher_block()}
printf '%s\\n' "${{PASSTHROUGH_ARGS[@]}}"
"""
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout


class TestLauncher:
    def test_scenario_without_config_gets_its_overlay(self):
        out = _run_block("tracks/scenarios/hill_g2_stop_on_grade.yml", "--duration 90")
        assert f"--config\n{REPO}/config/acc_hill_highway.yaml" in out and out.startswith("Scenario config:")

    def test_explicit_config_wins(self):
        out = _run_block("tracks/scenarios/hill_g2_stop_on_grade.yml", "--config config/exp_x.yaml")
        assert out.splitlines() == ["--config", "config/exp_x.yaml"]

    def test_base_track_untouched(self):
        assert _run_block("tracks/hill_highway.yml", "--duration 60").splitlines() == ["--duration", "60"]

    def test_kill_switch(self):
        out = _run_block("tracks/scenarios/hill_g2_stop_on_grade.yml", "", "AV_SCENARIO_CONFIG_AUTO=0")
        assert "--config" not in out


def _rec(path: Path, track_id: str, overlay):
    """A snapshot that carries the named overlay's keys (merged over an empty base); no overlay = the base ACC block."""
    import yaml
    cfg = {}
    name = (overlay or "").rsplit("/", 1)[-1]
    if name and (REPO / "config" / name).is_file():
        cfg = yaml.safe_load((REPO / "config" / name).read_text())
    elif name.startswith("exp_"):
        cfg = yaml.safe_load((REPO / "config" / "acc_hill_highway.yaml").read_text())
        cfg["acc"]["target_gap_time_headway_s"] = 1.0
    cfg["config_overlay_path"] = overlay
    with h5py.File(path, "w") as f:
        f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": track_id}})
        f.create_dataset("meta/runtime_config_json", data=[json.dumps(cfg)])


class TestLint:
    @pytest.mark.parametrize("overlay,sev", [
        ("/x/config/acc_hill_highway.yaml", "PASS"),
        (None, "FAIL"),
        ("/x/config/acc_highway.yaml", "FAIL"),
        ("/x/config/exp_ab_something.yaml", "WARN"),
    ])
    def test_g2_overlay_verdicts(self, tmp_path, overlay, sev):
        _rec(tmp_path / "r.h5", "hill_g2_stop_on_grade", overlay)
        with h5py.File(tmp_path / "r.h5", "r") as f:
            assert il.check_scenario_config_overlay(f)["severity"] == sev

    def test_renamed_overlay_with_the_same_block_is_a_sample(self, tmp_path):
        """H9 on 11-11 ran on lane_model_acc_highway.yaml — another name, the same ACC block."""
        import yaml
        cfg = yaml.safe_load((REPO / "config" / "acc_highway.yaml").read_text())
        cfg["config_overlay_path"] = "/x/config/lane_model_acc_highway.yaml"
        with h5py.File(tmp_path / "r.h5", "w") as f:
            f.attrs["metadata"] = json.dumps({"recording_provenance": {"track_id": "highway_h9_adjacent_lane_parallel_reject"}})
            f.create_dataset("meta/runtime_config_json", data=[json.dumps(cfg)])
        with h5py.File(tmp_path / "r.h5", "r") as f:
            assert il.check_scenario_config_overlay(f)["severity"] == "PASS"

    def test_base_track_is_not_a_scenario(self, tmp_path):
        _rec(tmp_path / "r.h5", "hill_highway", None)
        with h5py.File(tmp_path / "r.h5", "r") as f:
            assert il.check_scenario_config_overlay(f)["severity"] == "PASS"

    def test_registered_in_checks(self):
        assert il.check_scenario_config_overlay in il.CHECKS
