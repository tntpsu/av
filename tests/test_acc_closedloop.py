"""Closed-loop tests for the ACC longitudinal stack — no Unity required.

Longitudinal counterpart of ``test_closedloop_stability.py``.  Every controller
is the production object built from the real merged YAML; only the plant and the
radar are modelled.  See ``acc_closedloop_harness.py`` for the calibration.

Four groups:

  1. Calibration — the harness agrees with the sweep on a known-GOOD scenario
     (H5 stop-and-go: PASS 100.0 on 2026-09-08) and a known-BAD one (G2
     stop-on-grade: TTC 1.54–1.67 s on 7 consecutive nights).
  2. G2 with production config — passes since the 2026-09-22 fix
     (``acc.cutout_requires_no_lead`` + ``control.longitudinal.
     acc_jerk_cooldown_bypass_states``).  Parametrised over the plant calibration
     so a fix that only works for one plant gain is visible immediately.  These
     were strict-xfail reproducers before the fix.
  3. Mechanism — run with BOTH flags in their legacy (off) position and pin the
     diagnosis, so the record of *why* survives the fix.  Two stacked causes,
     neither of which is the grade:
       (a) CUTOUT hand-off: below ``acc.cutout_speed_mps`` the ACC state machine
           ramps its target UP toward free-flow and the owner-resolver gives the
           governor's 12 m/s target to the longitudinal controller — with a
           stopped lead 7 m ahead.  Dominant on grade (G2).
       (b) Jerk-cooldown pin: ``LongitudinalController`` multiplies accel_cmd by
           ``jerk_cooldown_scale`` (0.4) every frame the cooldown is armed, which
           pins IDM's −4…−10 m/s² demand at ≈ −0.43 m/s² (brake 0.18).  The
           bypass at pid_controller.py:5114 only fires when |gravity| ≥ 0.1 or in
           an emergency state, so this is MASKED on grades and dominant on flat.
     The counterfactuals refute the standing explanations (grade feed-forward,
     actuator latency, ``idm_comfortable_decel``) — see
     ``project_acc_brake_authority_findings`` for the history they correct.
  4. Latent — EMERGENCY_BRAKE persists at standstill because the state machine
     tests ``range_rate_mps > 0.0`` on an EMA that asymptotes but never reaches
     zero.
  5. Radar frame (found by the 2026-09-22 Unity A/B) — AVBridge.cs reports the
     centre-to-centre range; physical contact occurs at a reported ~4.43 m, so
     before ``acc.radar_range_offset_m`` every gap threshold in the stack sat
     inside the lead vehicle's body. The harness always models the real sensor;
     the production config compensates it, ``_legacy_cfg`` does not.
  6. Brake actuator map (T-ACC-BRAKE-ACTUATOR-SATURATION, 2026-11-04) — Unity's WheelCollider
     brake WAS bang-bang below ~9 m/s (brake 0.03 → −3 m/s², the proportional plant says −0.14).
     ``LegacyBrakeMapPlant`` carries that table; on it the h6 close-gap shape limit-cycles like
     the 11-03 recording (period ≈ 2.5 s vs 3 s, brake p95 0.05, ~0.4 dips/s) while the
     proportional plant follows at jerk 0.2 — the harness was a false negative. The same day
     the brake became a deceleration request (CarController.brakeAsDecelRequest); the
     re-identified ``MeasuredBrakeMapPlant`` is linear and the smooth-following test — a
     strict xfail for the hours in between — now passes, as do three Unity runs (0 dips).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acc_closedloop_harness import (
    FRAME_DT_REAL_S,  # noqa: E402
    ACC_DT_PRODUCTION_S,
    run_closedloop,
    FRAME_DT_MEASURED_S,
    FRAME_DT_LEGACY_SYNTHETIC_S,
    FRAME_DT_PATTERN_ASLEEP,
    FRAME_DT_AWAKE_S,
    RADAR_RANGE_OFFSET_MEASURED_M,
    UNITY_NOISE,
    LeadProfile,
    LegacyBrakeMapPlant,
    MeasuredBrakeMapPlant,
    PointMassPlant,
    following_metrics,
    build_acc_controller,
    build_longitudinal_controller,
    load_scenario_config,
    run_g2_from_brake_onset,
    run_g2_from_rest,
    run_h5_stop_go,
    run_h6_close_gap, run_profile_hold, measured_map_plant_2026_11_04, UNITY_BRAKE_MAP_2026_11_04_DECEL,
    run_corridor_brake_to_stop,
    run_corridor_stop_then_go,
    run_corridor_steady_follow_rolling, track_grade_profile, CORRIDOR_STEADY_FOLLOW_YAML, CORRIDOR_STEADY_FOLLOW_LEAD_MPS,
    UNITY_BRAKE_MAP_2026_11_08_DECEL,
)
from control.acc_controller import ACCController, ACCParams  # noqa: E402
from control.radar_sensor import RadarReading  # noqa: E402

pytestmark = pytest.mark.control

TTC_GATE_S = 2.0          # scoring_registry.ACC_TTC_MIN_GATE_S — the G2/H5 Expected: line
ESTOP_STATES = ("TTC_ESTOP", "COLLAPSED_GAP_STOP")

# Plant calibration grid: ±20 % around the values identified on the 2026-11-08 sub-stepped player (10.1 / 5.0).
PLANT_GRID = [
    pytest.param(PointMassPlant(k_throttle=kt, k_brake=kb), id=f"kt{kt:g}-kb{kb:g}")
    for kt in (8.0, 10.1, 12.0)
    for kb in (4.0, 5.0, 6.0)
]

LEGACY_ACC = dict(cutout_requires_no_lead=False, standstill_launch_mode="legacy")   # the launch admission is 2026-11-29's: a reproducer runs on the controller it was measured against
LEGACY_LON = dict(acc_jerk_cooldown_bypass_states=(), measured_jerk_cap_enabled=True)   # the cooldown pin needs the measured-jerk cap that arms it (retired 2026-11-04)
# The grade handling every reproducer here was measured with (T-LONG-GRADE-HUNT promoted gain 1.0 + the standstill hold on 2026-11-20): a reproducer
# runs on the configuration it was anchored on, never today's.
LEGACY_GRADE = dict(grade_ff_gain=1.8, standstill_hold_enabled=False)
LEGACY_LON = {**LEGACY_LON, **LEGACY_GRADE}


@pytest.fixture(scope="module")
def hill_cfg() -> dict:
    """Production hill ACC overlay (8-key minimal since 2026-10-09)."""
    return load_scenario_config("config/acc_hill_highway.yaml")


@pytest.fixture(scope="module")
def legacy_hill_cfg() -> dict:
    """The March-2026 hill stack (`_inherits: mpc_hill_highway.yaml`, lateral retune,
    `accel_tracking_enabled: false`) that every G2 recording this harness was calibrated
    against was driven by. The point-mass plant was fitted to THAT longitudinal law; under
    the production law it brakes ~0.6 s of TTC late (harness 1.6 s vs Unity 2.2 s x3 on
    2026-10-09), so the dynamics tests pin this config until the plant is re-fitted
    (T-ACC-HARNESS-ACCEL-TRACKING-PLANT). Config-pin tests use `hill_cfg`."""
    return load_scenario_config("config/legacy/acc_hill_highway_full_2026-03.yaml")


@pytest.fixture(scope="module")
def highway_cfg() -> dict:
    return load_scenario_config("config/acc_highway.yaml")


@pytest.fixture(scope="module")
def legacy_highway_cfg() -> dict:
    """The 149-key March-2026 highway stack every pre-2026-10-09 H-scenario ran on
    (`accel_tracking_enabled: false`, strong overspeed brake, governor caps off).
    The harness's known-good H5 point (night 27) and the EQ-bias mechanism were
    observed under THIS stack, so the calibration/mechanism tests pin it; the
    production tests use `highway_cfg` (now the 8-key minimal overlay)."""
    return load_scenario_config("config/legacy/acc_highway_full_2026-03.yaml")


@pytest.fixture(scope="module")
def corridor_cfg() -> dict:
    """The I-79 corridor ACC overlay (C1–C6)."""
    return load_scenario_config("config/acc_corridor.yaml")


def _legacy_cfg(cfg: dict) -> dict:
    """Config as it stood before 2026-09-22 for the SENSOR: no radar range offset."""
    import copy
    c = copy.deepcopy(cfg)
    c["acc"]["radar_range_offset_m"] = 0.0
    return c


def _legacy_acc(cfg: dict, **kw) -> ACCController:
    """ACCController as it behaved before 2026-09-22 (cutout_requires_no_lead off)."""
    return build_acc_controller(cfg, **{**LEGACY_ACC, **kw})


def _legacy_lon(cfg: dict, **kw):
    """LongitudinalController with the jerk-cooldown bypass in its legacy (off) position."""
    return build_longitudinal_controller(cfg, **{**LEGACY_LON, **kw})


def _acc_no_cutout(cfg: dict) -> ACCController:
    """Legacy controller with CUTOUT disabled by speed threshold — the counterfactual
    that first isolated mechanism (a)."""
    return _legacy_acc(cfg, cutout_speed_mps=0.0)


# ===========================================================================
# 1.  Calibration — harness agrees with the sweep on known-good and known-bad
# ===========================================================================

class TestHarnessCalibration:

    def test_production_config_builds_production_controllers(self, hill_cfg):
        """Guard the config keys the orchestrator glue in the harness depends on."""
        assert hill_cfg["acc"]["enabled"] is True
        lon = hill_cfg["control"]["longitudinal"]
        for key in ("acc_idm_accel_routing_enabled", "acc_idm_accel_routing_shadow_mode",
                    "acc_idm_accel_floor_mode", "jerk_cooldown_frames", "grade_ff_gain"):
            assert key in lon, f"harness assumes control.longitudinal.{key} exists"
        build_acc_controller(hill_cfg)
        build_longitudinal_controller(hill_cfg)

    def test_h5_stop_go_matches_sweep_pass(self, legacy_highway_cfg):
        """Known-GOOD: H5 scored PASS 100.0 on night 27 (legacy overlay stack).  The harness must agree — on the plant of
        that era (September gains, synthetic 1/13 s clock); the 11-08 plant is anchored by the production tests below."""
        r = run_h5_stop_go(_legacy_cfg(legacy_highway_cfg), plant=PointMassPlant.legacy_constants(), dt=FRAME_DT_LEGACY_SYNTHETIC_S)
        assert r.frames_in(*ESTOP_STATES) == 0, r.summary()
        assert not r.collided, r.summary()
        assert r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()

    def test_h5_still_passes_with_production_config(self, highway_cfg):
        """Regression guard for the 2026-09-22 fixes on the known-good scenario."""
        r = run_h5_stop_go(highway_cfg)
        assert r.frames_in(*ESTOP_STATES) == 0, r.summary()
        assert not r.collided, r.summary()
        assert r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()
        assert r.min_true_gap() > 2.0, r.summary()

    def test_g2_ttc_matches_sweep_measurement(self, legacy_hill_cfg):
        """Known-BAD: the sweep measured TTC_min 1.54–1.67 s on 7 nights with the
        legacy flags.  The harness (sweep-style metric: min over acc_active
        frames) lands at ~1.58 in the same configuration."""
        lc = _legacy_cfg(legacy_hill_cfg)
        r = run_g2_from_brake_onset(lc, acc=_legacy_acc(lc), longitudinal=_legacy_lon(lc))
        assert 1.3 <= r.ttc_min_acc_active() <= 1.9, r.summary()
        assert r.frames_in(*ESTOP_STATES) > 0, r.summary()

    def test_from_rest_reaches_recorded_onset_state(self, legacy_hill_cfg):
        """The real run had ego 10.2 m/s at 58.6 m gap when the lead began braking
        (t≈23 s).  A point-mass plant with no curve governor should land within
        ~20 % — this bounds how far the plant can be trusted."""
        r = run_g2_from_rest(legacy_hill_cfg)
        i = min(range(len(r.col("t"))), key=lambda k: abs(r.col("t")[k] - 23.0))
        v, gap = r.col("speed")[i], r.col("radar_fwd_distance_m")[i]
        assert 9.0 <= v <= 13.0, f"ego {v:.2f} m/s at t=23 s (recording 10.2)"
        assert 40.0 <= gap <= 70.0, f"gap {gap:.1f} m at t=23 s (recording 58.6)"


# ===========================================================================
# 2.  G2 reproducer — desired behaviour, expected to FAIL until fixed
# ===========================================================================

class TestG2StopOnGrade:
    """Production config (both fixes on), idealised bumper-gap radar.  Were
    strict-xfail until 2026-09-22.  In the REAL radar frame the same config still
    contacts the lead — see TestRadarFrame."""

    @pytest.mark.parametrize("plant", PLANT_GRID)
    def test_g2_stops_without_estop(self, legacy_hill_cfg, plant):
        """hill_g2 Expected: 'ego stops cleanly on grade; no collision; no e-stop'."""
        r = run_g2_from_brake_onset(legacy_hill_cfg, plant=plant)
        assert not r.collided, r.summary()
        assert r.frames_in(*ESTOP_STATES) == 0, r.summary()
        assert r.min_gap() > 2.0, r.summary()

    def test_g2_ttc_min_meets_gate(self, legacy_hill_cfg):
        r = run_g2_from_brake_onset(legacy_hill_cfg)
        assert r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()

    @pytest.mark.parametrize("plant", PLANT_GRID)
    def test_g2_flat_variant_also_passes(self, legacy_hill_cfg, plant):
        """The flat variant needed BOTH fixes — the cooldown bypass is what makes
        this one pass; on the 5 % grade it was already bypassed by gravity."""
        r = run_g2_from_brake_onset(legacy_hill_cfg, grade_rad=0.0, plant=plant)
        assert not r.collided, r.summary()
        assert r.frames_in(*ESTOP_STATES) == 0, r.summary()
        assert r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()

    @pytest.mark.parametrize("flag", ["cutout_only", "cooldown_only"])
    def test_each_fix_alone_is_insufficient_on_flat(self, legacy_hill_cfg, flag):
        """Pins that both fixes are required: on flat ground, either one alone still
        e-stops (cooldown alone: CUTOUT hand-off; cutout alone: −0.43 pin)."""
        if flag == "cutout_only":
            r = run_g2_from_brake_onset(legacy_hill_cfg, grade_rad=0.0, longitudinal=_legacy_lon(legacy_hill_cfg))
        else:
            r = run_g2_from_brake_onset(legacy_hill_cfg, grade_rad=0.0, acc=_legacy_acc(legacy_hill_cfg))
        assert r.frames_in(*ESTOP_STATES) > 0, r.summary()


class TestProductionHillConfig:
    """Production (minimal) hill overlay through the harness.

    Strict xfail from 2026-09-22 to 2026-11-04 under the reason "plant fitted to the legacy accel_tracking=off law …
    Unity measured 2.2 s". The plant was innocent: Unity's 2.2 s was the WheelCollider lock braking the approach at
    −1.6 m/s² on 0.04 inputs; once the brake became a deceleration request Unity gave 1.94 / 1.56 and the harness 1.57.
    The late braking was the accel-tracking PID reading a cross-filter difference ≈ 4.6× the true acceleration
    (T-ACC-G2-APPROACH-AUTHORITY-UNMASKED); fixed by ``accel_tracking_measured_accel_source: same_filter``."""

    def test_g2_ttc_min_meets_gate_production(self, hill_cfg):
        r = run_g2_from_brake_onset(hill_cfg)
        assert r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()

    def test_g2_no_collision_and_no_estop_production(self, hill_cfg):
        """The production config neither contacts the lead nor e-stops (true before and after the inner-loop fix)."""
        r = run_g2_from_brake_onset(hill_cfg)
        assert not r.collided, r.summary()
        assert r.frames_in(*ESTOP_STATES) == 0, r.summary()


class TestFixFlags:
    """The two config kill-switches — defaults, production values, and effect."""

    def test_code_defaults_are_legacy(self):
        assert ACCParams().cutout_requires_no_lead is False
        assert ACCParams.from_config({}).cutout_requires_no_lead is False
        assert build_longitudinal_controller({"control": {"longitudinal": {}}}).acc_jerk_cooldown_bypass_states == ()

    def test_production_config_turns_both_on(self, hill_cfg, highway_cfg):
        for cfg in (hill_cfg, highway_cfg):
            assert cfg["acc"]["cutout_requires_no_lead"] is True
            states = set(cfg["control"]["longitudinal"]["acc_jerk_cooldown_bypass_states"])
            assert {"ACC_ACTIVE", "CUTOUT"} <= states
            assert cfg["acc"]["emergency_brake_min_closing_mps"] > 0.0
            assert cfg["acc"]["emergency_brake_abs_gap_m"] < cfg["acc"]["min_gap_s0_m"]

    def test_code_defaults_for_eb_are_legacy(self):
        assert ACCParams().emergency_brake_min_closing_mps == 0.0
        assert ACCParams().emergency_brake_abs_gap_m == 3.0

    def test_legacy_flags_reproduce_the_failure(self, legacy_hill_cfg):
        """Rollback path: flipping both switches back restores the original e-stop."""
        r = run_g2_from_brake_onset(legacy_hill_cfg, acc=_legacy_acc(legacy_hill_cfg), longitudinal=_legacy_lon(legacy_hill_cfg))
        assert r.frames_in(*ESTOP_STATES) > 0, r.summary()


# ===========================================================================
# 3a. Mechanism — CUTOUT hand-off (dominant on grade)
# ===========================================================================

class TestG2Mechanism:

    def test_cutout_hands_target_to_governor_with_stopped_lead_ahead(self, legacy_hill_cfg):
        """The signature of the failure: a CUTOUT frame where the final target is
        the governor's free-flow speed, well above ego, while a STOPPED lead sits
        inside 12 m — and the stack is throttling toward it."""
        r = run_g2_from_brake_onset(legacy_hill_cfg, acc=_legacy_acc(legacy_hill_cfg), longitudinal=_legacy_lon(legacy_hill_cfg))
        assert r.cutout_throttle_frames() > 0, r.summary()
        i = r.col("acc_state_code").index("CUTOUT")
        assert r.col("final_longitudinal_owner_code")[i] == "speed_governor"
        assert r.col("target_speed_final")[i] > r.col("speed")[i] + 1.0
        assert r.col("lead_speed")[i] < 0.1
        assert r.col("radar_fwd_distance_m")[i] < 12.0
        assert r.col("speed")[i] < legacy_hill_cfg["acc"]["cutout_speed_mps"]

    @pytest.mark.parametrize("plant", PLANT_GRID)
    def test_disabling_cutout_removes_estop_on_grade(self, legacy_hill_cfg, plant):
        """Counterfactual: with cutout_speed_mps=0 the same run stops ~2.7 m behind
        the lead with TTC ≥ 2 s, on every plant calibration.  This is the one knob
        that moves the outcome — see the negative controls below."""
        r = run_g2_from_brake_onset(legacy_hill_cfg, plant=plant, acc=_acc_no_cutout(legacy_hill_cfg),
                                    longitudinal=_legacy_lon(legacy_hill_cfg))
        assert r.frames_in(*ESTOP_STATES) == 0, r.summary()
        assert not r.collided, r.summary()
        assert r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()
        assert r.min_gap() > 2.0, r.summary()

    @pytest.mark.parametrize("gain", [1.0, 0.0])
    def test_grade_feedforward_is_not_the_cause(self, legacy_hill_cfg, gain):
        """Night-27 sweep blamed 'grade FF propulsive bias' and proposed a
        range-rate guard on it.  Removing grade FF entirely does not remove the
        e-stop."""
        lon = _legacy_lon(legacy_hill_cfg, grade_ff_gain=gain)
        r = run_g2_from_brake_onset(legacy_hill_cfg, acc=_legacy_acc(legacy_hill_cfg), longitudinal=lon)
        assert r.frames_in(*ESTOP_STATES) > 0, r.summary()

    def test_idm_comfortable_decel_is_not_the_cause(self, legacy_hill_cfg):
        """project_acc_brake_authority_findings: do NOT tune idm_comfortable_decel.
        Here is why — 2.5→4.0 changes nothing."""
        acc = _legacy_acc(legacy_hill_cfg, comfortable_decel_mps2=4.0)
        r = run_g2_from_brake_onset(legacy_hill_cfg, acc=acc, longitudinal=_legacy_lon(legacy_hill_cfg))
        assert r.frames_in(*ESTOP_STATES) > 0, r.summary()

    def test_failure_persists_on_flat_ground(self, legacy_hill_cfg):
        """The scenario is named stop-on-GRADE and every write-up has blamed the
        grade.  Set it to zero and the e-stop still fires."""
        r = run_g2_from_brake_onset(legacy_hill_cfg, grade_rad=0.0, acc=_legacy_acc(legacy_hill_cfg), longitudinal=_legacy_lon(legacy_hill_cfg))
        assert r.frames_in(*ESTOP_STATES) > 0, r.summary()

    def test_acc_dt_hardcode_is_not_the_cause(self, legacy_hill_cfg):
        """orchestrator.py:9864 steps ACC with dt=1/30 while frames arrive at 1/13.
        Correcting it does not rescue G2 (the CUTOUT hand-off is unaffected by
        integration rate) — but it IS a real bug, quantified in the next test."""
        r = run_g2_from_brake_onset(legacy_hill_cfg, acc_dt=FRAME_DT_LEGACY_SYNTHETIC_S,
                                    acc=_legacy_acc(legacy_hill_cfg), longitudinal=_legacy_lon(legacy_hill_cfg))
        assert r.frames_in(*ESTOP_STATES) > 0, r.summary()

    def test_use_measured_dt_flag_is_honoured_by_harness(self, legacy_hill_cfg):
        """acc.use_measured_dt (T-ACC-DT-HARDCODE kill-switch) → the harness steps ACC
        at the frame period; default off → the legacy 1/30 s."""
        import copy
        on = copy.deepcopy(legacy_hill_cfg); on["acc"]["use_measured_dt"] = True
        off = copy.deepcopy(legacy_hill_cfg); off["acc"]["use_measured_dt"] = False
        r_on = run_g2_from_brake_onset(on)
        r_off = run_g2_from_brake_onset(off)
        # Both must still stop cleanly; the integration-rate change shows up as a
        # different ACC target trajectory during the approach.
        for r in (r_on, r_off):
            assert not r.collided and r.frames_in(*ESTOP_STATES) == 0, r.summary()
        ts_on, ts_off = r_on.col("acc_target_speed_mps")[:100], r_off.col("acc_target_speed_mps")[:100]
        assert ts_on != ts_off

    def test_acc_dt_hardcode_slows_idm_integration_2p3x(self, legacy_hill_cfg):
        """ACC target speed integrates idm_accel × dt per frame.  With the
        production 1/30 s hardcode and real 76.9 ms frames the target moves at
        43 % of the designed rate.  Isolated: same reading, same ego speed, 10
        frames, two dt values → Δtarget ratio must equal the dt ratio."""
        reading = RadarReading(detected=True, gap_m=40.0, range_rate_mps=0.0, snr=1.0,
                               gap_raw=40.0, range_rate_raw=0.0)

        def delta_target(dt: float) -> float:
            acc = ACCController(ACCParams.from_config(legacy_hill_cfg["acc"]))
            first = last = None
            for _ in range(10):
                out = acc.compute_target_speed(ego_speed=8.0, free_flow_target=12.0,
                                               reading=reading, dt=dt)
                assert out.state.value == "ACC_ACTIVE"
                first = out.target_speed if first is None else first
                last = out.target_speed
            return last - first

        ratio = delta_target(FRAME_DT_LEGACY_SYNTHETIC_S) / delta_target(ACC_DT_PRODUCTION_S)
        expected = FRAME_DT_LEGACY_SYNTHETIC_S / ACC_DT_PRODUCTION_S      # ≈ 2.31 (the synthetic-era finding, kept on its own time base)
        assert math.isclose(ratio, expected, rel_tol=0.05), (ratio, expected)


# ===========================================================================
# 3b. Mechanism — jerk-cooldown pin (dominant on flat, masked on grade)
# ===========================================================================

class TestFlatGroundJerkCooldownPin:

    def test_idm_decel_is_pinned_by_jerk_cooldown_on_flat(self, legacy_hill_cfg):
        """With CUTOUT already disabled, flat ground STILL e-stops: IDM demands
        −4…−10 m/s² and accel_cmd_raw sits at ≈ −0.43 (brake 0.18).  This is the
        same −0.43 the 2026-04-20 H5 probe recorded and attributed to a
        'routing gap'."""
        r = run_g2_from_brake_onset(legacy_hill_cfg, grade_rad=0.0, acc=_acc_no_cutout(legacy_hill_cfg),
                                    longitudinal=_legacy_lon(legacy_hill_cfg))
        assert r.frames_in(*ESTOP_STATES) > 0, r.summary()
        pairs = [(a, idm) for a, idm in zip(r.col("longitudinal_accel_cmd_raw"), r.col("acc_idm_accel_mps2"))
                 if idm < -3.0 and math.isfinite(a)]
        assert len(pairs) >= 5, "expected a sustained window of IDM demanding < -3 m/s²"
        cmds = sorted(a for a, _ in pairs)
        median_cmd = cmds[len(cmds) // 2]
        median_idm = sorted(i for _, i in pairs)[len(pairs) // 2]
        delivered = median_cmd / median_idm            # fraction of IDM demand reaching the actuator
        assert -0.6 < median_cmd < -0.3, f"median accel_cmd_raw {median_cmd:.3f} (expected the -0.43 pin)"
        assert delivered < 0.15, f"controller delivered {delivered:.0%} of IDM demand (median idm {median_idm:.2f})"
        assert sum(1 for a in cmds if a > -0.7) / len(cmds) > 0.7, "pin should hold on most frames"

    @pytest.mark.parametrize("knob", [
        pytest.param({"jerk_cooldown_frames": 0}, id="cooldown_frames=0"),
        pytest.param({"jerk_cooldown_scale": 1.0}, id="cooldown_scale=1"),
        pytest.param({"max_jerk": 0.0}, id="measured_jerk_cap_off"),
    ])
    @pytest.mark.parametrize("plant", PLANT_GRID)
    def test_removing_cooldown_unpins_idm_and_passes_flat(self, legacy_hill_cfg, plant, knob):
        """Any of the three ways to disarm the cooldown lets the IDM demand through
        and the flat-ground stop passes on every plant calibration.  (The cooldown
        is armed by the *measured*-jerk cap at pid_controller.py:5330 — braking
        harder than max_jerk=0.7 m/s³ re-arms it every frame.)"""
        lon = _legacy_lon(legacy_hill_cfg, **knob)
        r = run_g2_from_brake_onset(legacy_hill_cfg, grade_rad=0.0, plant=plant,
                                    acc=_acc_no_cutout(legacy_hill_cfg), longitudinal=lon)
        assert r.frames_in(*ESTOP_STATES) == 0, r.summary()
        assert not r.collided, r.summary()
        assert r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()

    def test_pin_is_bypassed_on_grade(self, legacy_hill_cfg):
        """Same controller, cooldown armed: grade passes, flat fails.  The only
        difference is |gravity_accel| ≥ 0.1 taking the bypass branch at
        pid_controller.py:5114 — which is why G2 never showed this and H5 did."""
        on_grade = run_g2_from_brake_onset(legacy_hill_cfg, grade_rad=0.05, acc=_acc_no_cutout(legacy_hill_cfg),
                                           longitudinal=_legacy_lon(legacy_hill_cfg))
        on_flat = run_g2_from_brake_onset(legacy_hill_cfg, grade_rad=0.0, acc=_acc_no_cutout(legacy_hill_cfg),
                                          longitudinal=_legacy_lon(legacy_hill_cfg))
        assert on_grade.frames_in(*ESTOP_STATES) == 0, on_grade.summary()
        assert on_flat.frames_in(*ESTOP_STATES) > 0, on_flat.summary()


# ===========================================================================
# 4.  Latent — EMERGENCY_BRAKE never releases at standstill
# ===========================================================================

class TestStandstillEmergencyBrakeLatch:
    """T-ACC-EB-STANDSTILL. Legacy: after a clean stop the state machine sat in
    EMERGENCY_BRAKE for the rest of the run (`range_rate > 0.0` on an EMA that
    never reaches zero; EB floor 3.0 m > s0 2.0 m). In Unity the Doppler noise
    toggled it 124 times in one 90 s stop and every entry was scored as an
    e-stop.  Fixed 2026-09-22 by ``acc.emergency_brake_min_closing_mps: 0.1``
    and ``acc.emergency_brake_abs_gap_m: 1.5`` (< s0)."""

    @staticmethod
    def _standstill(r):
        st, v = r.col("acc_state_code"), r.col("speed")
        i0 = next(i for i, x in enumerate(v) if x == 0.0)
        entries = sum(1 for i in range(1, len(st)) if st[i] == "EMERGENCY_BRAKE" and st[i - 1] != "EMERGENCY_BRAKE")
        tail = st[i0:]
        return entries, tail.count("EMERGENCY_BRAKE") / len(tail), st[-1]

    def test_production_releases_emergency_brake_at_standstill(self, legacy_hill_cfg):
        r = run_g2_from_brake_onset(legacy_hill_cfg)
        entries, eb_frac, final = self._standstill(r)
        assert entries <= 1, r.summary()
        assert eb_frac < 0.05, f"EMERGENCY_BRAKE held for {eb_frac:.0%} of standstill"
        assert final == "ACC_ACTIVE"
        assert 1.2 < r.min_true_gap() < 3.0, r.summary()     # parked short of s0, not touching

    def test_legacy_thresholds_latch_emergency_brake(self, legacy_hill_cfg):
        acc = build_acc_controller(legacy_hill_cfg, emergency_brake_min_closing_mps=0.0, emergency_brake_abs_gap_m=3.0)
        r = run_g2_from_brake_onset(legacy_hill_cfg, acc=acc)
        entries, eb_frac, final = self._standstill(r)
        assert eb_frac > 0.95 and final == "EMERGENCY_BRAKE"

    def test_floor_above_s0_causes_creep_brake_cycles(self, legacy_hill_cfg):
        """The second half of the defect: with the floor at 3.0 m but the closing
        threshold fixed, IDM's approach to s0 = 2.0 m keeps re-entering EB."""
        acc = build_acc_controller(legacy_hill_cfg, emergency_brake_abs_gap_m=3.0, standstill_launch_mode="legacy")
        r = run_g2_from_brake_onset(legacy_hill_cfg, acc=acc)
        entries, _, _ = self._standstill(r)
        assert entries >= 5, r.summary()

    def test_the_cycles_were_the_standstill_creep(self, legacy_hill_cfg):
        """What walked the car into the 3.0 m floor again and again was the creep at a stop (T-ACC-STANDSTILL-GAP-CREEP): with the
        launch admission the same legacy floor is entered once."""
        acc = build_acc_controller(legacy_hill_cfg, emergency_brake_abs_gap_m=3.0)
        entries, _, _ = self._standstill(run_g2_from_brake_onset(legacy_hill_cfg, acc=acc))
        assert entries <= 1


# ===========================================================================
# 5.  Radar frame — the sensor reports centre-to-centre, not bumper-to-bumper
# ===========================================================================

class TestRadarFrame:
    """Unity A/B 2026-09-22: with the CUTOUT and cooldown fixes on, 5/5 runs still
    ended in COLLAPSED_GAP_STOP at a reported 0.10 m because
    LeadVehicle.OnTriggerEnter fired while the radar read 4.34–4.64 m.  Fixed the
    same night by ``acc.radar_range_offset_m: 4.43`` in ``ForwardRadarSensor``."""

    def test_production_config_compensates_the_measured_offset(self, legacy_hill_cfg):
        assert legacy_hill_cfg["acc"]["radar_range_offset_m"] == pytest.approx(RADAR_RANGE_OFFSET_MEASURED_M)
        r = run_g2_from_brake_onset(legacy_hill_cfg)
        rep, true = r.col("radar_fwd_distance_m"), r.col("true_bumper_gap_m")
        assert all(abs((a - b) - RADAR_RANGE_OFFSET_MEASURED_M) < 1e-9 for a, b in zip(rep[:50], true[:50]))

    def test_legacy_sensor_reproduces_unity_contact(self, legacy_hill_cfg):
        """Pins the A/B result: fixed controllers + legacy sensor frame → contact
        and a collapsed-gap stop, exactly as all five fix-arm recordings."""
        r = run_g2_from_brake_onset(_legacy_cfg(legacy_hill_cfg))
        assert r.collided, r.summary()
        assert "COLLAPSED_GAP_STOP" in r.states(), r.summary()
        assert r.min_true_gap() <= 0.0

    def test_g2_does_not_contact_lead_with_production_config(self, legacy_hill_cfg):
        """Was strict-xfail (T-ACC-RADAR-FRAME) until the offset landed."""
        r = run_g2_from_brake_onset(legacy_hill_cfg)
        assert not r.collided, r.summary()
        assert r.frames_in(*ESTOP_STATES) == 0, r.summary()
        # Parks ~1.7 m short: IDM's s0 is 2.0 m but the EB floor (1.5 m) + brake
        # dynamics overshoot the equilibrium slightly. Unity A/B: 1.55–1.63 m.
        assert 1.2 < r.min_true_gap() < 3.0, r.summary()
        assert r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()

    @pytest.mark.parametrize("offset_m", [RADAR_RANGE_OFFSET_MEASURED_M, 4.0])
    def test_offset_within_half_metre_still_prevents_contact(self, legacy_hill_cfg, offset_m):
        """The measured value has ±0.15 m spread across recordings; 0.43 m under it
        still leaves > 1 m of true margin (the under-compensation shows up 1:1 in
        the parked distance: 1.7 m → 1.27 m)."""
        import copy
        c = copy.deepcopy(legacy_hill_cfg); c["acc"]["radar_range_offset_m"] = offset_m
        r = run_g2_from_brake_onset(c)
        assert not r.collided, r.summary()
        assert r.frames_in(*ESTOP_STATES) == 0, r.summary()
        assert r.min_true_gap() > 1.0, r.summary()

    def test_raw_gap_thresholds_sit_inside_the_lead_body(self, legacy_hill_cfg):
        """Why the offset is necessary: s0, the EB absolute floor, the collapsed-gap
        stop and the near-miss gate are all smaller than the reported range at
        which the bumpers touch. In the raw frame they were unreachable."""
        from control import acc_controller as ac
        from tools import scoring_registry as reg
        thresholds = {
            "acc.min_gap_s0_m": float(legacy_hill_cfg["acc"]["min_gap_s0_m"]),
            "_EMERGENCY_BRAKE_ABS_GAP_M": ac._EMERGENCY_BRAKE_ABS_GAP_M,
            "_COLLAPSED_GAP_STOP_M": ac._COLLAPSED_GAP_STOP_M,
            "ACC_NEAR_MISS_GAP_M": reg.ACC_NEAR_MISS_GAP_M,
        }
        assert all(v < RADAR_RANGE_OFFSET_MEASURED_M for v in thresholds.values()), thresholds
        assert reg.ACC_RADAR_RANGE_OFFSET_M == pytest.approx(legacy_hill_cfg["acc"]["radar_range_offset_m"])

    def test_h5_legacy_pass_hid_a_half_metre_true_margin(self, legacy_highway_cfg):
        """The sweep scored H5 PASS 100.0 with a reported minimum gap of ~5.8 m.
        In the legacy frame that is ~0.5 m bumper-to-bumper — which is why the
        2026-09-09 H5 run physically contacted the lead (6615 override frames) and
        was still reported as 0 collisions. (September plant and clock — the finding is about the radar FRAME.)"""
        r = run_h5_stop_go(_legacy_cfg(legacy_highway_cfg), plant=PointMassPlant.legacy_constants(), dt=FRAME_DT_LEGACY_SYNTHETIC_S)
        assert not r.collided, r.summary()
        assert r.min_gap() > 4.0, r.summary()          # what the sweep saw
        assert r.min_true_gap() < 1.0, r.summary()     # what was physically there


# ===========================================================================
# 6.  Equilibrium bias — IDM's positive acceleration must reach the controller
# ===========================================================================

class TestEquilibriumBiasRouting:
    """T-ACC-EQ-BIAS. On every real following scenario the ego parked 4–6 m above
    IDM's equilibrium gap with the ACC target +1.0–1.6 m/s above the ego and IDM
    holding +0.7–1.1 m/s² that the controller never delivered: routing forwarded
    IDM to the controller only on deceleration. With a resistive plant the
    harness reproduces it; routing both signs removes it."""

    DRAG = 0.10   # m/s² per m/s — matches Unity (throttle ~0.12 to hold 8 m/s)

    @staticmethod
    def _bias(cfg, route_positive, speed_loop_mode=None, plant=None, dt=FRAME_DT_MEASURED_S):
        lon = build_longitudinal_controller(cfg, speed_loop_mode=speed_loop_mode) if speed_loop_mode else None
        r = run_closedloop(cfg=cfg, lead=LeadProfile(kind="constant", speed=8.0), grade_rad=0.0, ego_speed0=0.0,
                           gap0=30.0, free_flow_target=15.0, n_frames=int(200 / dt), dt=dt,
                           plant=plant or PointMassPlant(drag_per_mps=TestEquilibriumBiasRouting.DRAG),
                           route_positive_idm_accel=route_positive, longitudinal=lon)
        import numpy as np
        tr = r.trace; act = np.array(tr["acc_active"]) > 0.5; t = np.array(tr["t"]); m = act & (t > 100)
        gap = np.array(tr["true_bumper_gap_m"]); v = np.array(tr["speed"]); ts = np.array(tr["acc_target_speed_mps"])
        p = cfg["acc"]; vv = float(v[m].mean()); eq = (p["min_gap_s0_m"] + vv * p["target_gap_time_headway_s"]) / (1 - (vv / 15.0) ** 4) ** 0.5
        return float(np.median(gap[m]) - eq), float(np.median(ts[m] - v[m])), r

    def test_decel_only_routing_parks_above_equilibrium_with_the_legacy_speed_bias(self, legacy_highway_cfg):
        """The mechanism, kept on record: with IDM's positive accel NOT routed the controller receives the ACC target
        SPEED, and the legacy speed-error bias (0.12 × 0.35 = 0.042 m/s² per m/s under the 0.05 deadband) could not
        reach it — the car parked +2–6 m above equilibrium (T-ACC-EQ-BIAS, four A/Bs 'refuted' because none touched
        the outer speed loop). Measured on the September plant (k_throttle 7: the bias is drag ÷ the sub-deadband authority, so
        a stronger throttle gain shrinks it — on the 11-08 plant it reads +0.6 m, which is why the four A/Bs never saw a cliff)."""
        bias, lead, _ = self._bias(legacy_highway_cfg, route_positive=False, speed_loop_mode="legacy_bias",
                                   plant=PointMassPlant.legacy_constants(drag_per_mps=self.DRAG), dt=FRAME_DT_LEGACY_SYNTHETIC_S)
        assert bias > 2.0, f"expected the legacy bias with a resistive plant, got {bias:+.1f} m"
        assert lead > 1.0, f"expected the ACC target to lead the ego, got {lead:+.2f} m/s"

    def test_closed_pi_removes_the_bias_with_decel_only_routing(self, legacy_highway_cfg):
        """T-LONG-ARC-SPEED-SHORTFALL (2026-11-07): the outer speed loop closes the ACC target speed on the frames the
        owner resolver hands to the controller as a speed — the equilibrium bias goes with it, positive routing not needed."""
        bias, lead, r = self._bias(legacy_highway_cfg, route_positive=False, speed_loop_mode="closed_pi")
        assert abs(bias) < 1.0, f"bias {bias:+.1f} m with the outer speed loop"
        assert abs(lead) < 0.5, f"ACC target − ego {lead:+.2f} m/s"
        assert not r.collided and r.frames_in(*ESTOP_STATES) == 0

    def test_both_sign_routing_removes_the_bias(self, legacy_highway_cfg):
        bias, _, r = self._bias(legacy_highway_cfg, route_positive=True)
        assert abs(bias) < 1.0, f"bias {bias:+.1f} m with positive routing"
        assert not r.collided and r.frames_in(*ESTOP_STATES) == 0

    def test_production_law_holds_an_8mps_lead_against_drag(self, highway_cfg):
        """Production stack + resistive plant must still FOLLOW (ACC active in the last 100 s).
        Strict xfail from 2026-10-09 to 2026-11-07 under the name T-ACC-HARNESS-ACCEL-TRACKING-PLANT ("the drag plant was
        fitted to the legacy law; the modelled ego tops out at ~7.9 m/s vs a 15 m/s target"). The plant was innocent a
        second time: the production law had no outer speed loop — a 0.042 m/s² per m/s bias under a 0.05 m/s² deadband
        cannot hold a speed against 0.1 m/s² per m/s of drag. speed_loop_mode closed_pi (T-LONG-ARC-SPEED-SHORTFALL)
        holds it; the marker came off the day the loop landed."""
        import numpy as np
        _, _, r = self._bias(highway_cfg, route_positive=False)
        tr = r.trace; act = np.array(tr["acc_active"]) > 0.5; t = np.array(tr["t"])
        assert act[t > 100].mean() > 0.9, r.summary()

    def test_production_config_carries_the_kill_switch(self, highway_cfg, hill_cfg):
        """Off after the 2026-09-26 Unity A/Bs (H5, G1): the routed command reached
        the controller and was still eaten by the measured-jerk throttle cap."""
        for cfg in (highway_cfg, hill_cfg):
            assert cfg["control"]["longitudinal"]["acc_idm_accel_routing_positive"] is False

    def test_safety_unchanged_with_positive_routing(self, highway_cfg, legacy_hill_cfg):
        import copy
        highway_cfg = copy.deepcopy(highway_cfg); highway_cfg['control']['longitudinal']['acc_idm_accel_routing_positive'] = True
        legacy_hill_cfg = copy.deepcopy(legacy_hill_cfg); legacy_hill_cfg['control']['longitudinal']['acc_idm_accel_routing_positive'] = True
        h5 = run_h5_stop_go(highway_cfg); g2 = run_g2_from_brake_onset(legacy_hill_cfg)
        for r in (h5, g2):
            assert not r.collided and r.frames_in(*ESTOP_STATES) == 0, r.summary()
            assert r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()



class TestRealFramePeriod:
    """T-ACC-HARNESS-REAL-DT (2026-10-07). The harness is calibrated in the synthetic
    1/13 s time base. Stepping the SAME plant at the real frame period (0.036 s) makes the
    production config run H5 into TTC_ESTOP / collision — which Unity does not do (H5 PASS
    99.6 on 2026-10-04 and every night since). So the plant constants, not the controller,
    are what the fake clock calibrated. Strict xfail: when the plant is re-identified on
    post-10-05 recordings and this passes, remove the marker and move FRAME_DT_MEASURED_S."""

    def test_h5_production_at_real_dt_is_clean(self, highway_cfg):
        """CLOSED 2026-11-08 (T-HARNESS-PLANT-REFIT-POST-TYRE): on the re-identified plant the production H5 is clean at the real
        period in both cadence regimes and lands on the fresh Unity anchor (recording_20261108_214351: TTC 3.25, 0 contact).
        (Until today this test compared a bound method with a number inside a strict xfail — it had never run its assertion.)"""
        for dt, pattern in ((FRAME_DT_MEASURED_S, None), (FRAME_DT_MEASURED_S, FRAME_DT_PATTERN_ASLEEP), (FRAME_DT_AWAKE_S, None)):
            r = run_h5_stop_go(highway_cfg, dt=dt, dt_pattern=pattern, n_frames=int(65.0 / dt))
            assert r.frames_in("TTC_ESTOP", "COLLAPSED_GAP_STOP") == 0 and not r.collided, r.summary()
            assert r.min_true_gap() > 0.3, r.summary()
            assert 2.8 <= r.ttc_min_acc_active() <= 3.7, (dt, pattern, r.ttc_min_acc_active())    # Unity 3.25 ± 0.4

    def test_g2_production_lands_on_the_fresh_unity_anchor(self, hill_cfg):
        """recording_20261108_214915 / 193255 (sub-stepped player): TTC 2.28 / 2.30, 0 contact."""
        for dt in (FRAME_DT_MEASURED_S, FRAME_DT_AWAKE_S):
            r = run_g2_from_brake_onset(hill_cfg, dt=dt, **UNITY_NOISE)
            assert not r.collided and r.frames_in(*ESTOP_STATES) == 0, r.summary()
            assert 2.05 <= r.ttc_min_acc_active() <= 2.6, (dt, r.ttc_min_acc_active())            # Unity 2.28–2.30 ± 0.25

    def test_h6_production_follows_smoothly_at_the_real_period(self, highway_cfg):
        """recording_20261108_214632: post-conv RMSE 0.31 m, TTC 22 s, no cycle."""
        m = following_metrics(run_h6_close_gap(highway_cfg, dt=FRAME_DT_MEASURED_S, dt_pattern=FRAME_DT_PATTERN_ASLEEP))
        assert m["dips"] < 3 and m["speed_std"] < 0.2 and m["jerk_p95"] < 1.5, m


class TestBrakeActuatorMap:
    """T-ACC-BRAKE-ACTUATOR-SATURATION (2026-11-04). The h6 close-gap recording cycles
    3.3 ↔ 6.3 m/s around a 5 m/s lead every ~3 s on brake inputs of 0.03–0.05 (jerk P95
    7.2 m/s³). The proportional ``PointMassPlant`` (k_brake 4.5, fitted at brake 1.0) hides
    it; the measured map reproduces it. The anchors (H5 known-good, G2) are re-checked on
    the measured plant so a future fix is proven against both plants."""

    JERK_SMOOTH = 1.0        # the proportional plant's following jerk is 0.2 m/s³
    SPEED_STD_SMOOTH = 0.2   # … and its speed std 0.07 m/s

    def test_legacy_map_pins_the_recorded_step_table(self):
        mp = LegacyBrakeMapPlant()
        assert mp.brake_decel(5.0, 0.0) == 0.0
        assert -4.5 <= mp.brake_decel(5.0, 0.03) <= -2.5          # low-speed row: saturated
        assert -4.5 <= mp.brake_decel(5.0, 0.05) <= -3.5
        assert mp.brake_decel(5.0, 1.0) == pytest.approx(-5.0)    # friction limit, both rows
        assert mp.brake_decel(12.0, 1.0) == pytest.approx(-5.0)
        assert -1.0 <= mp.brake_decel(12.0, 0.03) <= -0.5          # high-speed row: graded
        lo, hi = mp.brake_decel(7.9, 0.05), mp.brake_decel(10.1, 0.05)
        assert hi > lo and lo <= mp.brake_decel(9.0, 0.05) <= hi   # monotone blend across 8–10 m/s

    @pytest.mark.parametrize("brake", [0.03, 0.05])
    def test_small_requests_are_amplified_20x_below_9_mps(self, brake):
        """The controller's smallest brake outputs (overspeed floor 0.03, |a|/max_decel) land
        20–80× harder than the proportional model they were tuned against."""
        ratio = LegacyBrakeMapPlant().brake_decel(5.0, brake) / (-PointMassPlant().k_brake * brake)
        assert ratio >= 15.0, ratio
        # … and the re-identified deceleration-request plant is within 25 % of proportional
        new = MeasuredBrakeMapPlant().brake_decel(5.0, brake) / (-PointMassPlant().k_brake * brake)
        assert 0.75 <= new <= 1.25, new

    def test_h6_follows_smoothly_on_the_proportional_plant(self, highway_cfg):
        """Negative control: the controller itself is stable — the false negative on record."""
        m = following_metrics(run_h6_close_gap(highway_cfg, plant=PointMassPlant()))
        assert m["jerk_p95"] < self.JERK_SMOOTH and m["speed_std"] < self.SPEED_STD_SMOOTH, m
        assert m["dips"] < 5, m

    def test_h6_limit_cycles_on_the_legacy_map(self, highway_cfg):
        """Mechanism pin: the cycle the 11-03 recording shows, driven by tiny brake inputs on the WheelCollider plant —
        under the controller that recording ran (the cross-filter accel measurement, see TestAccelTrackingMeasurement)."""
        lon = build_longitudinal_controller(highway_cfg, accel_tracking_measured_accel_source="cross_filter_legacy",
                                            measured_jerk_cap_enabled=True)
        m = following_metrics(run_h6_close_gap(highway_cfg, plant=LegacyBrakeMapPlant(), longitudinal=lon))
        assert m["dips"] >= 20 and 1.5 <= m["cycle_period_s"] <= 4.0, m
        assert m["speed_p2p"] > 1.0 and m["jerk_p95"] > 2 * self.JERK_SMOOTH, m   # 2.3 vs 0.2 proportional
        assert m["brake_p95"] <= 0.10, m            # the controller never asks for more than 0.1

    def test_h6_still_cycles_on_the_legacy_map_with_the_fixed_inner_loop(self, highway_cfg):
        """The plant defect is the plant's: the corrected inner loop damps the cycle (36 → 25 dips, p2p 1.7 → 0.8 m/s)
        but cannot remove it — any brake input below ~0.1 still delivers the friction limit. (11-04 anchor: that player's gains and
        the synthetic clock the reproducer was calibrated in.)"""
        m = following_metrics(run_h6_close_gap(highway_cfg, plant=LegacyBrakeMapPlant.legacy_constants(), dt=FRAME_DT_LEGACY_SYNTHETIC_S))
        assert m["dips"] >= 15 and 1.5 <= m["cycle_period_s"] <= 5.0, m
        assert m["speed_p2p"] > 0.5 and m["jerk_p95"] > 1.5 * self.JERK_SMOOTH, m
        assert m["brake_p95"] <= 0.10, m

    def test_h6_follows_smoothly_on_the_measured_map(self, highway_cfg):
        """Was strict-xfail for the hours between the diagnosis and the player rebuild (2026-11-04). The re-identified
        deceleration-request map is linear; Unity agrees (h6 ×3: 0 dips, speed std 0.06, ACC jerk 2.1–2.3)."""
        m = following_metrics(run_h6_close_gap(highway_cfg, plant=MeasuredBrakeMapPlant()))
        assert m["jerk_p95"] < self.JERK_SMOOTH and m["speed_std"] < self.SPEED_STD_SMOOTH, m
        assert m["dips"] < 5, m

    @pytest.mark.parametrize("plant_cls", [LegacyBrakeMapPlant, MeasuredBrakeMapPlant], ids=["legacy", "decel_request"])
    def test_h5_anchor_holds_on_both_measured_maps(self, highway_cfg, plant_cls):
        r = run_h5_stop_go(highway_cfg, plant=plant_cls())
        assert r.frames_in(*ESTOP_STATES) == 0 and not r.collided, r.summary()
        assert r.ttc_min() >= TTC_GATE_S, r.summary()

    @pytest.mark.parametrize("plant_cls", [LegacyBrakeMapPlant, MeasuredBrakeMapPlant], ids=["legacy", "decel_request"])
    def test_g2_anchor_holds_on_both_measured_maps(self, hill_cfg, plant_cls):
        """G2 brakes near 1.0, where every map and the proportional plant agree (≈ −5)."""
        r = run_g2_from_brake_onset(hill_cfg, plant=plant_cls())
        assert r.frames_in(*ESTOP_STATES) == 0 and not r.collided, r.summary()


# ===========================================================================
# 7.  Accel-tracking inner loop — one acceleration estimate (T-ACC-G2-APPROACH-AUTHORITY-UNMASKED, 2026-11-04)
# ===========================================================================

class TestAccelTrackingMeasurement:
    """``LongitudinalController``'s accel-tracking PID compared ``reference_accel`` against
    ``(smoothed_speed − last_filtered_speed) / dt`` — this frame's 0.3-EMA speed minus LAST frame's 0.8-EMA
    (jerk-filter) speed: two differently lagged copies of one signal, ≈ a·(4 + 1 − 0.43) = 4.6·a. With kp 0.5 the
    loop pushed back +1.9 m/s² against its own braking on the G2 approach and throttled toward a decelerating lead.
    These runs use ``UNITY_NOISE`` so the measured-jerk brake cap fires the way the recordings show (37–40 %)."""

    PLANTS = [pytest.param(LegacyBrakeMapPlant, id="legacy_map"), pytest.param(PointMassPlant, id="linear"),
              pytest.param(MeasuredBrakeMapPlant, id="decel_request")]

    @staticmethod
    def _lon(cfg, source):
        return build_longitudinal_controller(cfg, accel_tracking_measured_accel_source=source)

    def test_production_yaml_selects_same_filter_and_code_default_is_legacy(self, hill_cfg, highway_cfg):
        from control.pid_controller import LongitudinalController
        for cfg in (hill_cfg, highway_cfg):
            assert cfg["control"]["longitudinal"]["accel_tracking_measured_accel_source"] == "same_filter"
            assert cfg["control"]["longitudinal"]["measured_jerk_cap_enabled"] is False
            lon = build_longitudinal_controller(cfg)
            assert lon.accel_tracking_measured_accel_source == "same_filter" and lon.measured_jerk_cap_enabled is False
        assert LongitudinalController().accel_tracking_measured_accel_source == "cross_filter_legacy"
        assert LongitudinalController().measured_jerk_cap_enabled is True

    def test_legacy_measurement_reproduces_the_unity_ttc_miss(self, hill_cfg):
        """Reproducer / rollback proof: the 2026-02-10 formula on the deceleration-request plant → TTC < 2.0
        (Unity 1.94 / 1.56 on 2026-11-04)."""
        r = run_g2_from_brake_onset(hill_cfg, plant=measured_map_plant_2026_11_04(), dt=FRAME_DT_LEGACY_SYNTHETIC_S,
                                    longitudinal=self._lon(hill_cfg, "cross_filter_legacy"), **UNITY_NOISE)
        assert r.ttc_min_acc_active() < TTC_GATE_S, r.summary()
        assert 1.3 <= r.ttc_min_acc_active() <= 1.9, r.summary()      # Unity 1.56, harness 1.59 (11-04 plant)

    @pytest.mark.parametrize("plant_cls", PLANTS)
    def test_g2_meets_the_ttc_gate_on_every_plant(self, hill_cfg, plant_cls):
        r = run_g2_from_brake_onset(hill_cfg, plant=plant_cls(), **UNITY_NOISE)
        assert r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()
        assert not r.collided and r.frames_in(*ESTOP_STATES) == 0, r.summary()
        assert r.min_true_gap() > 1.5, r.summary()

    def test_g2_brakes_earlier_and_gentler_not_harder(self, hill_cfg):
        """The TTC gain comes from an EARLIER approach (a stop ending at s0 has TTC_min = sqrt(2·s0/a)): peak
        deceleration goes DOWN and the IDM demand is delivered on more of the approach."""
        import numpy as np
        def decel_max(r):
            v = np.array(r.col("speed")); t = np.array(r.col("t"))
            return float(-(np.diff(v) / np.diff(t)).min())
        new = run_g2_from_brake_onset(hill_cfg, plant=measured_map_plant_2026_11_04(), dt=FRAME_DT_LEGACY_SYNTHETIC_S, **UNITY_NOISE)
        old = run_g2_from_brake_onset(hill_cfg, plant=measured_map_plant_2026_11_04(), dt=FRAME_DT_LEGACY_SYNTHETIC_S,
                                      longitudinal=self._lon(hill_cfg, "cross_filter_legacy"), **UNITY_NOISE)
        assert decel_max(new) < decel_max(old), (decel_max(new), decel_max(old))
        assert new.ttc_min_acc_active() - old.ttc_min_acc_active() > 0.4

    def test_h5_gains_margin(self, highway_cfg):
        new = run_h5_stop_go(highway_cfg, plant=MeasuredBrakeMapPlant(), **UNITY_NOISE)
        old = run_h5_stop_go(highway_cfg, plant=MeasuredBrakeMapPlant(),
                             longitudinal=self._lon(highway_cfg, "cross_filter_legacy"), **UNITY_NOISE)
        assert new.ttc_min_acc_active() >= 2.5 and new.ttc_min_acc_active() > old.ttc_min_acc_active(), (new.summary(), old.summary())
        assert not new.collided and new.frames_in(*ESTOP_STATES) == 0

    def test_h6_following_stays_smooth_and_tightens(self, highway_cfg):
        """Smell-7 guard: the corrected loop must not re-open the h6 limit cycle on the deceleration-request plant."""
        m = following_metrics(run_h6_close_gap(highway_cfg, plant=MeasuredBrakeMapPlant(), **UNITY_NOISE))
        assert m["jerk_p95"] < 1.0 and m["speed_std"] < 0.1 and m["dips"] < 5, m

    def test_measured_accel_matches_the_true_acceleration(self, hill_cfg):
        """In the loop: PID-measured / true acceleration ≈ 1 with same_filter, ≈ 3–5 with the legacy formula."""
        import numpy as np
        from control.pid_controller import LongitudinalController
        ratios = {}
        for source in ("same_filter", "cross_filter_legacy"):
            seen = []
            class Probe(LongitudinalController):
                def compute_control(self, *a, **k):
                    out = super().compute_control(*a, **k)
                    seen.append(self.last_accel_tracking_measured_mps2)
                    return out
            import acc_closedloop_harness as H
            keep = H.LongitudinalController
            H.LongitudinalController = Probe
            try:
                lon = build_longitudinal_controller(hill_cfg, accel_tracking_measured_accel_source=source)
            finally:
                H.LongitudinalController = keep
            r = run_g2_from_brake_onset(hill_cfg, plant=MeasuredBrakeMapPlant(), longitudinal=lon)
            t = np.array(r.col("t")); v = np.array(r.col("speed")); a = np.gradient(v, t)
            sel = (t > 6.5) & (t < 9.0) & (a < -0.5)
            ratios[source] = float(np.median(np.array(seen)[sel] / a[sel]))
        assert 0.7 <= ratios["same_filter"] <= 1.3, ratios
        assert ratios["cross_filter_legacy"] >= 3.0, ratios


class TestMeasuredJerkCap:
    """Second limiter (2026-11-04). With the inner loop fixed, Unity G2 still gave TTC 1.57 / 2.03 / 2.29: the measured-jerk
    cap (max_jerk 0.7 against a frame-jittered second difference, |jerk| p50 9 m/s³) fired on 42–45 % of frames and the
    0.05/frame brake rate limit averaged the 0.96 ↔ 0.18 chattering command down to 0.2–0.4. Only visible at Unity's REAL
    frame period (50 ms): at the harness's 77 ms base the jerk noise is 2.4× smaller and the cap looked harmless."""

    DT = 0.05

    @staticmethod
    def _lon(cfg, **kw):
        return build_longitudinal_controller(cfg, **kw)

    def _g2(self, cfg, sigma, **lon_kw):
        # The 2026-11-04 player (old tyre) at Unity's awake 50 ms period — the plant these reproducers were anchored on.
        noise = dict(UNITY_NOISE, speed_noise_sigma_mps=sigma)
        return run_g2_from_brake_onset(cfg, plant=measured_map_plant_2026_11_04(), longitudinal=self._lon(cfg, **lon_kw),
                                       dt=self.DT, n_frames=int(40.0 / self.DT), **noise)

    @pytest.mark.parametrize("sigma", [0.03, 0.05])
    def test_fixed_inner_loop_alone_misses_the_gate_at_the_real_frame_period(self, hill_cfg, sigma):
        """Reproducer of the 2026-11-04 23:40 Unity runs (1.57 / 2.03 / 2.29 with the cap on)."""
        r = self._g2(hill_cfg, sigma, measured_jerk_cap_enabled=True, **LEGACY_GRADE)
        assert r.ttc_min_acc_active() < 2.0, r.summary()

    @pytest.mark.parametrize("sigma", [0.03, 0.05, 0.07, 0.10])
    def test_g2_meets_the_gate_with_the_cap_retired_at_any_noise_level(self, hill_cfg, sigma):
        r = self._g2(hill_cfg, sigma)
        assert r.ttc_min_acc_active() >= 2.1, r.summary()
        assert not r.collided and r.frames_in(*ESTOP_STATES) == 0, r.summary()

    def test_cap_retirement_alone_is_not_enough(self, hill_cfg):
        """Both limiters stacked: the legacy inner loop with the cap retired still arrives late (harness 1.80)."""
        r = self._g2(hill_cfg, 0.05, accel_tracking_measured_accel_source="cross_filter_legacy", **LEGACY_GRADE)
        assert r.ttc_min_acc_active() < 2.0, r.summary()

    def test_h5_at_the_real_frame_period(self, highway_cfg):
        noise = dict(UNITY_NOISE, speed_noise_sigma_mps=0.05)
        r = run_h5_stop_go(highway_cfg, plant=MeasuredBrakeMapPlant(), dt=self.DT, n_frames=int(60.0 / self.DT), **noise)
        assert r.ttc_min_acc_active() >= 2.5 and not r.collided and r.frames_in(*ESTOP_STATES) == 0, r.summary()

    def test_h6_following_at_the_real_frame_period(self, highway_cfg):
        noise = dict(UNITY_NOISE, speed_noise_sigma_mps=0.05)
        m = following_metrics(run_h6_close_gap(highway_cfg, plant=MeasuredBrakeMapPlant(), dt=self.DT, n_frames=int(120.0 / self.DT), **noise))
        assert m["jerk_p95"] < 1.0 and m["speed_std"] < 0.1 and m["dips"] < 5, m

    def test_cap_retirement_does_not_reopen_the_h6_cycle_on_the_new_plant(self, highway_cfg):
        """F2 alone on the LEGACY map made the h6 cycle worse (48 dips) — the plant defect was the plant's; on the
        deceleration-request plant retiring the cap changes nothing (0 dips either way)."""
        for cap in (True, False):
            m = following_metrics(run_h6_close_gap(highway_cfg, plant=MeasuredBrakeMapPlant(),
                                                   longitudinal=self._lon(highway_cfg, measured_jerk_cap_enabled=cap), **UNITY_NOISE))
            assert m["dips"] < 5 and m["jerk_p95"] < 1.0, (cap, m)


# ===========================================================================
# 9.  Outer speed loop — T-LONG-ARC-SPEED-SHORTFALL (2026-11-07)
# ===========================================================================

class TestOuterSpeedLoop:
    """The speed planner never re-closes on the car and the legacy speed-error bias (0.042 m/s² per m/s) sits under the
    0.05 m/s² command deadband, so the production stack held s_loop's R40 arcs 0.1 m/s under the 5.60 profile and
    hairpin's R13 0.7 m/s under. speed_loop_mode closed_pi adds a PI on the speed error to the inner loop's reference on
    planner-owned frames; IDM-owned frames are untouched."""

    @pytest.mark.parametrize("drag", [0.05, 0.1, 0.2, 0.3])
    def test_closed_pi_holds_the_profile_speed_and_legacy_parks_under_it(self, highway_cfg, drag):
        legacy = run_profile_hold(highway_cfg, drag_mps2=drag, v0=5.4, speed_loop_mode="legacy_bias").steady_error()
        closed = run_profile_hold(highway_cfg, drag_mps2=drag, v0=5.4, speed_loop_mode="closed_pi").steady_error()
        assert legacy <= -0.10, legacy
        assert abs(closed) <= 0.05, closed

    def test_production_config_is_closed_pi(self, highway_cfg, hill_cfg):
        for cfg in (highway_cfg, hill_cfg):
            assert cfg["control"]["longitudinal"]["speed_loop_mode"] == "closed_pi"

    def test_g2_and_h5_keep_their_ttc_margin_with_the_outer_loop(self, hill_cfg, highway_cfg):
        """IDM-owned approach frames bypass the outer loop; the free-flow run-up is planner-owned and now tracks its target."""
        g2 = run_g2_from_rest(hill_cfg); h5 = run_h5_stop_go(highway_cfg)
        for r in (g2, h5):
            assert not r.collided and r.frames_in(*ESTOP_STATES) == 0, r.summary()
            assert r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()

    def test_h6_following_stays_smooth_with_the_outer_loop(self, highway_cfg):
        m = following_metrics(run_h6_close_gap(highway_cfg, plant=PointMassPlant()))
        assert m["jerk_p95"] <= 1.0 and m["dips"] == 0, m


class TestSpeedClampPlant:
    """T-UNITY-SPEED-PREVENTION-BAND (2026-11-08): Unity's posted-limit plant. The legacy soft band (throttle × 0.15 above 0.90 of
    the limit, 0 above 0.98) held a limit-bound car at ≈ 0.975 of the limit whatever the stack commanded and wound the outer
    loop's integral to its clip; the clamp-only player (hard velocity clamp, no band) lets the stack hold the limit itself."""

    LIMIT = 6.706   # hairpin_15's 15 mph straights

    def test_legacy_band_holds_the_car_under_the_limit_and_winds_the_integral(self, highway_cfg):
        plant = PointMassPlant(speed_clamp_mps=self.LIMIT, prevention_band=True, drag_per_mps=0.1 / self.LIMIT)
        r = run_profile_hold(highway_cfg, v_ref=self.LIMIT, v0=6.3, drag_mps2=0.1, T=30, plant=plant, speed_loop_mode="closed_pi")
        assert 0.965 <= r.steady_ratio() <= 0.985, r.steady_ratio()           # Unity read 0.972–0.977 on hairpin
        assert r.integral[-1] > 3.0                                           # the error never closes → windup to the clip

    def test_clamp_only_plant_reaches_the_limit_without_a_limit_cycle(self, highway_cfg):
        for drag in (0.1, 0.3):
            plant = PointMassPlant(speed_clamp_mps=self.LIMIT, prevention_band=False, drag_per_mps=drag / self.LIMIT)
            r = run_profile_hold(highway_cfg, v_ref=self.LIMIT, v0=6.3, drag_mps2=drag, T=30, plant=plant, speed_loop_mode="closed_pi")
            assert r.steady_ratio() >= 0.995, (drag, r.steady_ratio())
            assert r.steady_std(20.0) < 0.02, (drag, r.steady_std(20.0))      # no 0.95 ↔ 1.00 cycle
            assert r.integral[-1] * 0.05 < 0.2                                # the integral stays far from its 0.3 clip (the inner PID carries part of the drag)

    def test_clamp_at_the_target_matches_the_unclamped_plant(self, highway_cfg):
        """The clamp is a bounding invariant: with the stack holding the limit it changes nothing the controller can see."""
        a = run_profile_hold(highway_cfg, v_ref=self.LIMIT, v0=6.3, drag_mps2=0.1, T=30, speed_loop_mode="closed_pi",
                             plant=PointMassPlant(speed_clamp_mps=self.LIMIT, drag_per_mps=0.1 / self.LIMIT))
        b = run_profile_hold(highway_cfg, v_ref=self.LIMIT, v0=6.3, drag_mps2=0.1, T=30, speed_loop_mode="closed_pi",
                             plant=PointMassPlant(drag_per_mps=0.1 / self.LIMIT))
        assert abs(a.steady_error() - b.steady_error()) < 0.01 and abs(a.integral[-1] - b.integral[-1]) < 0.1


class TestPlantIdentification2026_11_08:
    """T-HARNESS-PLANT-REFIT-POST-TYRE: the plant constants are the sub-stepped player's measured values, the lag is a time."""

    def test_constants_match_the_identification(self):
        p = PointMassPlant()
        assert p.k_throttle == pytest.approx(10.1) and p.k_brake == pytest.approx(5.0) and p.actuator_lag_s == pytest.approx(0.09)
        assert PointMassPlant.legacy_constants().k_throttle == 7.0 and PointMassPlant.legacy_constants().k_brake == 4.5
        assert FRAME_DT_MEASURED_S == pytest.approx(0.035) and FRAME_DT_LEGACY_SYNTHETIC_S == pytest.approx(0.0769)

    def test_lag_converts_to_frames_at_each_time_base(self):
        p = PointMassPlant()
        assert p.lag_frames(0.035) == 3 and p.lag_frames(0.05) == 2 and p.lag_frames(0.0769) == 1
        assert PointMassPlant.legacy_constants().lag_frames(0.035) == 1          # explicit frame override wins
        # the delayed command reaches the plant after lag_frames steps
        v = 5.0
        for k in range(3):
            v2 = p.step(v, 1.0, 0.0, 0.0, 0.035)
            assert v2 == pytest.approx(v), k     # still the zero-filled buffer
            v = v2
        assert p.step(v, 1.0, 0.0, 0.0, 0.035) > v

    def test_a_longer_buffer_repeats_the_oldest_command(self):
        """T-HARNESS-LAG-BUFFER-RESIZE (2026-11-29): on the asleep pattern the lag is 3 frames at 34 ms and 1 at 70 ms, so the buffer is
        resized every frame. Zero-padding the longer one delivered (0, 0) on every 34 ms frame — a car held on G2's grade by its brake
        rolled 0.017 m/s on each and 1.2 m in 67 s (Unity: 2–4 mm). Only a cold start has nothing older to repeat."""
        p = PointMassPlant()
        held = [p._delayed(0.0, 0.2, dt) for _ in range(20) for dt in FRAME_DT_PATTERN_ASLEEP]
        assert held[0] == (0.0, 0.0) and set(held[1:]) == {(0.0, 0.2)}
        p = PointMassPlant()
        sent = [p._delayed(float(k), 0.0, dt)[0] for k, dt in enumerate(FRAME_DT_PATTERN_ASLEEP * 20)]
        age = [k - int(c) for k, c in enumerate(sent)][2:]
        assert sent[2:] == sorted(sent[2:]) and set(age) == {1, 2}, age        # never back in time; one frame old on 70 ms, two on 34 ms

    def test_measured_brake_map_is_the_linear_contract(self):
        mp = MeasuredBrakeMapPlant()
        for b in (0.03, 0.055, 0.095, 0.185, 0.5):
            assert mp.brake_decel(6.0, b) == pytest.approx(-5.0 * b, rel=0.25), (b, mp.brake_decel(6.0, b))
        assert UNITY_BRAKE_MAP_2026_11_08_DECEL[-1] == -5.0 and UNITY_BRAKE_MAP_2026_11_04_DECEL[5] == -0.45   # the tyre-polluted bin, kept for the record


class TestCorridorBrakeToStop:
    """C5 (2026-11-29, O2), scenario `i79_nb_km3_c5_brake_to_stop`: on the km 3 descent (−2.9 %) a 10 m/s lead brakes at 3 m/s² to a
    stop at 45 s; production corridor config, both display-mode frame patterns. Unity's probes of 2026-11-27 (awake 18:11 / asleep 18:15):
    TTC min 3.15 / 3.11 s, deepest IDM demand −1.29 m/s², first standstill at 58.57 s 2.56 m behind / 57.88 s 2.72 m, rest gap
    2.07 / 2.03 m, 0 collisions, 0 emergency-brake events. The twin's approach is the harder one (−1.48 / −1.84 m/s²)."""

    UNITY_IDM_MIN_MPS2 = -1.29
    BRAKE_AT_S = 45.0

    @pytest.fixture(scope="class", params=["awake", "asleep"])
    def stop(self, request, corridor_cfg):
        return run_corridor_brake_to_stop(corridor_cfg, cadence=request.param)

    def _first_standstill(self, r) -> int:
        t = r.col("t"); v = r.col("speed")
        return next(k for k in range(len(t)) if t[k] >= self.BRAKE_AT_S and v[k] < 0.05)

    def test_no_contact_no_estop_and_ttc_above_the_gate(self, stop):
        assert not stop.collided and stop.frames_in(*ESTOP_STATES) == 0 and stop.frames_in("EMERGENCY_BRAKE") == 0, stop.summary()
        assert stop.ttc_min_acc_active() >= TTC_GATE_S, stop.summary()                       # 3.14 awake / 2.92 asleep

    def test_the_car_comes_to_rest_behind_the_stopped_lead(self, stop):
        k = self._first_standstill(stop)
        assert 56.0 < stop.col("t")[k] < 60.0 and stop.col("true_bumper_gap_m")[k] == pytest.approx(2.5, abs=0.25), stop.summary()
        assert stop.col("speed")[-1] < 0.05 and stop.col("lead_speed")[-1] == 0.0 and stop.min_true_gap() > 1.5, stop.summary()

    def test_the_approach_demand_is_at_least_unitys(self, stop):
        """The twin certifies an ordering on a HARDER approach than Unity drove; if it ever asks for less than Unity did, its pass
        stops being evidence."""
        post = [a for t, a in zip(stop.col("t"), stop.col("acc_idm_accel_mps2")) if t >= self.BRAKE_AT_S and math.isfinite(a)]
        assert -2.2 < min(post) <= self.UNITY_IDM_MIN_MPS2, min(post)                        # −1.48 awake / −1.84 asleep

    def test_a_stopped_car_stays_stopped_behind_a_stopped_lead(self, stop):
        """T-ACC-STANDSTILL-GAP-CREEP's reproducer (a strict xfail from 2026-11-27 until the launch admission of 2026-11-29)."""
        k = self._first_standstill(stop)
        assert max(stop.col("speed")[k:]) < 0.05


class TestCorridorSteadyFollowRolling:
    """C6 (2026-11-30, O2), scenario `i79_nb_km37_c6_steady_follow_blocked`: C1's lead (8 m/s constant, 30 m ahead centre to centre) on the
    km 37 rolling section with the passing lane occupied, so the car FOLLOWS — down the −3.7 % descent, through the sag and up the
    +2.95 % climb; production corridor config, both display-mode frame patterns. The twin is longitudinal: the grade under the car is
    read from the scenario file by station and given to the controller's feed-forward and to the plant alike.

    The twin sized the scenario. IDM's settled gap behind a lead at v is (s0 + v·T) / sqrt(1 − (v / v0)⁴): 24.56 m at 8 m/s, 37.52 m at
    10 m/s. At 10 m/s the car closes at 2 m/s at most and is not within 2 m of that gap until station ≈ 550 m — past the sag (185–510 m) —
    so a "steady following" run there would only ever follow on the constant climb."""

    EQ_GAP_M = (2.0 + 2.5 * CORRIDOR_STEADY_FOLLOW_LEAD_MPS) / math.sqrt(1.0 - (CORRIDOR_STEADY_FOLLOW_LEAD_MPS / 12.0) ** 4)
    SETTLED_FROM_S = 35.0
    SAG_END_STATION_M = 510.0

    @pytest.fixture(scope="class", params=["awake", "asleep"])
    def follow(self, request, corridor_cfg):
        return run_corridor_steady_follow_rolling(corridor_cfg, cadence=request.param)

    def _settled(self, r) -> list:
        return [k for k, t in enumerate(r.col("t")) if t >= self.SETTLED_FROM_S]

    @staticmethod
    def _first_frame_within(r, eq_gap_m: float, band_m: float = 2.0) -> int:
        """First frame from which the bumper gap stays within ``band_m`` of the equilibrium to the end of the run."""
        gap = r.col("true_bumper_gap_m")
        k = len(gap)
        while k > 0 and abs(gap[k - 1] - eq_gap_m) <= band_m:
            k -= 1
        return k

    def test_the_grade_under_the_car_is_the_scenario_files(self):
        grade = track_grade_profile(CORRIDOR_STEADY_FOLLOW_YAML)
        assert grade(30.0) == 0.0                                                            # the level lead-in
        assert math.tan(grade(100.0)) == pytest.approx(-0.03741, abs=1e-6)                   # the descent
        assert math.tan(grade(600.0)) == pytest.approx(0.02947, abs=2e-4)                    # the climb
        assert grade(1.0e6) == grade(4559.0)                                                 # past the end the last grade holds

    def test_a_constant_grade_profile_is_the_constant_grade(self, corridor_cfg):
        """The station-indexed grade is an extension, not a second path: a profile that returns one value drives the run the scalar drove."""
        g = math.atan(0.035)
        kw = dict(cfg=corridor_cfg, lead=LeadProfile(speed=8.0, kind="constant"), gap0=30.0 - RADAR_RANGE_OFFSET_MEASURED_M,
                  n_frames=400, dt=FRAME_DT_AWAKE_S)
        scalar = run_closedloop(grade_rad=g, **kw)
        profile = run_closedloop(grade_profile=lambda station_m: g, **kw)
        assert profile.col("speed") == scalar.col("speed") and profile.col("throttle") == scalar.col("throttle")
        assert profile.col("ego_station_m")[-1] > 100.0 and scalar.col("road_grade") == profile.col("road_grade")

    def test_no_contact_no_estop_and_ttc_above_the_gate(self, follow):
        assert not follow.collided and follow.frames_in(*ESTOP_STATES) == 0 and follow.frames_in("EMERGENCY_BRAKE") == 0, follow.summary()
        assert follow.ttc_min_acc_active() >= TTC_GATE_S, follow.summary()                   # 20.3 awake / 19.8 asleep

    def test_the_gap_settles_at_the_idm_equilibrium(self, follow):
        late = [g for t, g in zip(follow.col("t"), follow.col("true_bumper_gap_m")) if t >= 90.0]
        assert sum(late) / len(late) == pytest.approx(self.EQ_GAP_M, abs=0.5), follow.summary()   # 24.56 both

    def test_the_gap_is_settled_before_the_sag_ends(self, follow):
        k = self._first_frame_within(follow, self.EQ_GAP_M)
        assert follow.col("t")[k] < self.SETTLED_FROM_S and follow.col("ego_station_m")[k] < 300.0, \
            (follow.col("t")[k], follow.col("ego_station_m")[k])                             # 26.4 s / 220 m awake, 26.7 s / 222 m asleep

    def test_the_settled_gap_holds_while_the_grade_changes_sign(self, follow):
        win = self._settled(follow)
        grade = [follow.col("road_grade")[k] for k in win]
        assert math.tan(min(grade)) < -0.01 and math.tan(max(grade)) > 0.029, (min(grade), max(grade))   # −1.5 % … +2.95 %
        gap = [follow.col("true_bumper_gap_m")[k] for k in win]
        speed = [follow.col("speed")[k] for k in win]
        assert max(abs(g - self.EQ_GAP_M) for g in gap) < 1.0, (min(gap), max(gap))          # 24.47 … 24.64 m
        assert max(abs(v - CORRIDOR_STEADY_FOLLOW_LEAD_MPS) for v in speed) < 0.25, (min(speed), max(speed))   # 7.95 … 8.06 m/s

    def test_a_10_mps_lead_is_not_caught_before_the_sag_ends(self, corridor_cfg):
        """Why the scenario's lead is 8 m/s: the faster lead leaves the sag behind before the gap has settled."""
        r = run_corridor_steady_follow_rolling(corridor_cfg, lead=LeadProfile(speed=10.0, kind="constant"))
        eq = (2.0 + 2.5 * 10.0) / math.sqrt(1.0 - (10.0 / 12.0) ** 4)
        k = self._first_frame_within(r, eq)
        assert k < len(r.col("t")) and r.col("ego_station_m")[k] > self.SAG_END_STATION_M, r.col("ego_station_m")[min(k, len(r.col("t")) - 1)]


class TestStandstillLaunchAdmission:
    """T-ACC-STANDSTILL-GAP-CREEP, fixed 2026-11-29 by ``acc.standstill_launch_mode: idm_admission``. At v = 0 IDM is a·(1 − (s0/gap)²),
    positive for every gap above s0: the ACC target integrated up from 0, passed the controller's hold speed, the car hopped (Unity's
    first hop peaks at 0.47–0.63 m/s), IDM turned negative at that speed, it braked, stopped and repeated — C5's gap walked from
    2.69 / 2.86 m to 1.90 / 1.62 m (awake / asleep) and G2's from 2.24–2.49 m to 1.84–1.89 m. A standing car now starts only a move
    IDM would not brake out of at ``standstill_launch_speed_mps``; behind a stopped lead that is a launch threshold of
    s0 + v·T + v²/(2√(ab)) = 3.58 m on the corridor."""

    @staticmethod
    def _relaunches(r) -> int:
        """Times the ego leaves rest after the first 5 s while the lead stays stopped for the whole excursion."""
        t, v, vl = r.col("t"), r.col("speed"), r.col("lead_speed")
        n, k, count = len(t), 1, 0
        while k < n:
            if v[k] >= 0.05 and v[k - 1] < 0.05 and t[k] > 5.0:
                j = k
                while j < n and v[j] >= 0.05:
                    j += 1
                count += int(max(vl[k - 1:j]) < 0.05)
                k = j
            else:
                k += 1
        return count

    @staticmethod
    def _held_frames(r) -> int:
        """The mechanism's own signal, from fields the recorder also has: ACC_ACTIVE, standing, target 0 while raw IDM says go."""
        return sum(1 for st, v, tgt, a in zip(r.col("acc_state_code"), r.col("speed"), r.col("acc_target_speed_mps"),
                                              r.col("acc_idm_accel_mps2"))
                   if st == "ACC_ACTIVE" and v <= 0.3 and tgt == 0.0 and a > 0.0)

    @staticmethod
    def _restart_delay_s(r, above: float) -> float:
        """Seconds from the lead leaving rest (after its stop) to the ego passing ``above`` m/s."""
        t, v, vl = r.col("t"), r.col("speed"), r.col("lead_speed")
        k = next(k for k in range(1, len(t)) if t[k] > 30.0 and vl[k] >= 0.05 and vl[k - 1] < 0.05)
        return t[next(j for j in range(k, len(t)) if v[j] > above)] - t[k]

    def test_production_configs_run_the_admission_and_the_default_is_legacy(self, corridor_cfg, hill_cfg, highway_cfg):
        assert ACCParams().standstill_launch_mode == "legacy" and ACCParams.from_config({}).standstill_launch_mode == "legacy"
        for cfg in (corridor_cfg, hill_cfg, highway_cfg):
            p = ACCParams.from_stack_config(cfg)
            assert (p.standstill_launch_mode, p.standstill_launch_speed_mps) == ("idm_admission", 0.6)
            assert p.standstill_speed_mps == cfg["control"]["longitudinal"]["standstill_hold_speed_mps"] == 0.3

    @pytest.mark.parametrize("overlay", ["acc_corridor.yaml", "acc_hill_highway.yaml", "acc_highway.yaml"])
    def test_kill_overlay_is_the_scenario_overlay_plus_the_key(self, overlay):
        import yaml
        config = Path(__file__).resolve().parents[1] / "config"
        kill = yaml.safe_load((config / f"exp_ab_standstill_launch_legacy_{overlay}").read_text())
        assert kill["acc"].pop("standstill_launch_mode") == "legacy"
        assert kill == yaml.safe_load((config / overlay).read_text())
        assert yaml.safe_load((config / "exp_ab_standstill_launch_legacy.yaml").read_text()) == {"acc": {"standstill_launch_mode": "legacy"}}
        assert load_scenario_config(f"config/exp_ab_standstill_launch_legacy_{overlay}")["acc"]["standstill_launch_mode"] == "legacy"

    @pytest.mark.parametrize("cadence", ["awake", "asleep"])
    def test_legacy_mode_reproduces_the_creep(self, corridor_cfg, cadence):
        """The rollback proof: the kill-switch value brings the defect back, so the switch is what removed it."""
        r = run_corridor_brake_to_stop(corridor_cfg, cadence=cadence, acc=build_acc_controller(corridor_cfg, standstill_launch_mode="legacy"))
        assert self._relaunches(r) >= 3 and self._held_frames(r) == 0, (self._relaunches(r), r.summary())      # 6 awake / 8 asleep

    @pytest.mark.parametrize("cadence", ["awake", "asleep"])
    def test_the_admission_holds_the_car_and_leaves_the_approach_alone(self, corridor_cfg, cadence):
        legacy = run_corridor_brake_to_stop(corridor_cfg, cadence=cadence, acc=build_acc_controller(corridor_cfg, standstill_launch_mode="legacy"))
        r = run_corridor_brake_to_stop(corridor_cfg, cadence=cadence)
        assert self._relaunches(r) == 0 and self._held_frames(r) > 500, (self._relaunches(r), self._held_frames(r))
        assert r.ttc_min_acc_active() == pytest.approx(legacy.ttc_min_acc_active(), abs=0.01)       # the approach is not touched
        assert r.min_true_gap() > legacy.min_true_gap() and r.min_true_gap() > 2.0, (r.min_true_gap(), legacy.min_true_gap())

    @pytest.mark.parametrize("plant", [None, PointMassPlant(unity_brake_hold=True)], ids=["clamp-plant", "unity-hold-plant"])
    def test_a_car_stopped_on_the_uphill_stays_stopped(self, hill_cfg, plant):
        """G2 (+5 %): the second scenario the admission acts on. The legacy controller re-launches 9 / 13 times here."""
        kw = {} if plant is None else {"plant": plant}
        legacy = run_g2_from_rest(hill_cfg, acc=build_acc_controller(hill_cfg, standstill_launch_mode="legacy"), **kw)
        r = run_g2_from_rest(hill_cfg, **kw)
        assert self._relaunches(legacy) >= 5 and self._relaunches(r) == 0, (self._relaunches(legacy), self._relaunches(r))
        assert not r.collided and r.frames_in(*ESTOP_STATES) == 0 and r.ttc_min_acc_active() >= TTC_GATE_S, r.summary()

    def test_a_launch_from_rest_behind_a_moving_lead_is_untouched(self, highway_cfg):
        """H5: the ego starts at rest 5.5 m behind its lead and never stands again. The admission never refuses, so the run is the
        legacy run frame for frame — the offline replay over the pool read the same (0 refused frames outside C5 and G2)."""
        legacy = run_h5_stop_go(highway_cfg, acc=build_acc_controller(highway_cfg, standstill_launch_mode="legacy"))
        r = run_h5_stop_go(highway_cfg)
        assert self._held_frames(r) == 0 and r.col("speed") == legacy.col("speed") and r.col("throttle") == legacy.col("throttle")

    @pytest.mark.parametrize("cadence", ["awake", "asleep"])
    @pytest.mark.parametrize("grade", [-0.029, 0.0, 0.035])
    def test_a_stopped_car_follows_a_lead_that_leaves(self, corridor_cfg, cadence, grade):
        """The cost of the admission: the ego waits for the gap to pass the launch threshold instead of creeping into it. It leaves
        the hold band 1.75–1.95 s after the lead moves (legacy 0.83–1.32 s) and passes 1 m/s within −0.20 … +0.38 s of legacy —
        the legacy head start is the creep itself. Harness-only (see the runner)."""
        legacy = run_corridor_stop_then_go(corridor_cfg, cadence=cadence, grade_rad=grade,
                                           acc=build_acc_controller(corridor_cfg, standstill_launch_mode="legacy"))
        r = run_corridor_stop_then_go(corridor_cfg, cadence=cadence, grade_rad=grade)
        assert self._relaunches(r) == 0 and not r.collided and r.frames_in(*ESTOP_STATES) == 0, r.summary()
        assert 1.5 < self._restart_delay_s(r, 0.3) < 2.5, self._restart_delay_s(r, 0.3)
        assert self._restart_delay_s(r, 1.0) - self._restart_delay_s(legacy, 1.0) < 1.0
        assert r.min_true_gap() > legacy.min_true_gap()
        assert r.col("speed")[-1] > 8.0 and r.ttc_min_acc_active() == pytest.approx(legacy.ttc_min_acc_active(), abs=0.01), r.summary()


# ── T-ACC-CURVE-OWNER-WITH-LEAD (2026-12-01): the curve-speed cap behind a lead ──────────────────────────────────────────────────────────
import acc_closedloop_harness as _H   # noqa: E402  (the profile inputs landed with this section)

CURVE_CAP_MPS = 6.86                  # s_loop's R40 at the 0.12 g budget (curve_cap_profile's default)


def _curve_entry_speed(res) -> float:
    s = res.col("ego_station_m"); v = res.col("speed")
    return float(v[next(i for i, x in enumerate(s) if x >= 300.0)])


class TestCurveCapWithLead:
    """Behind a lead the frames are IDM-owned: the resolver hands min(profile, IDM target) to the controller, routes IDM's acceleration, and the
    outer speed loop is bypassed — so the deceleration into a curve is whatever IDM's free-road term a·(1 − (v/v0)⁴) delivers as v0 falls along
    the profile, and that term has no authority near v0. Harness A/B of 2026-12-01 on the point-mass plant, both cadences: the following car
    enters the R40 cap at 7.37–7.47 m/s (+7–9 %, 0.138–0.142 g against 0.12), the free car with the planner's feed-forward at 6.09–6.92
    (−11 … +1 %). A gentler pass (1.0 m/s²) halves the excess (+4–5 %): the lag scales with the profile's deceleration. Harness-only: no
    Unity scenario puts a lead on a road whose cap sits below the target (the free car's own Unity entry on s_loop reads +13 % on the 11-27
    nightly's second R40 — a separate observation). The harness ranks; it does not measure Unity's magnitude."""

    @pytest.mark.parametrize("cadence", ["asleep", "awake"])
    def test_a_constant_profile_is_the_constant_target(self, cadence):
        """The new inputs are the old scalars when they are constant — bit for bit, so every older harness result stands."""
        a = _H.run_corridor_steady_follow_rolling(cadence=cadence, n_frames=400)
        b = _H.run_corridor_steady_follow_rolling(cadence=cadence, n_frames=400, free_flow_profile=lambda s: 12.0, planned_accel_profile=lambda s: 0.0)
        assert a.col("speed") == b.col("speed") and a.col("target_speed_final") == b.col("target_speed_final")
        assert b.col("free_flow_target_mps") == [12.0] * len(b.col("speed"))

    @pytest.mark.parametrize("cadence", ["asleep", "awake"])
    def test_the_free_car_enters_the_curve_at_its_cap(self, cadence):
        res = _H.run_curve_cap_with_lead(cadence=cadence, lead_speed=None)
        assert set(res.col("final_longitudinal_owner_code")) == {"speed_governor"}
        assert _curve_entry_speed(res) <= 1.02 * CURVE_CAP_MPS                                          # 6.92 asleep / 6.09 awake

    @pytest.mark.parametrize("cadence", ["asleep", "awake"])
    def test_the_following_car_decelerates_on_idm_owned_frames(self, cadence):
        """The mechanism: every brake-pass frame is ACC-owned with IDM's acceleration routed — the planner's feed-forward never reaches the
        controller while the profile falls."""
        res = _H.run_curve_cap_with_lead(cadence=cadence)
        s = res.col("ego_station_m"); on_pass = [i for i, x in enumerate(s) if 273.1 <= x < 300.0]
        owners = {res.col("final_longitudinal_owner_code")[i] for i in on_pass}; sources = [res.col("reference_accel_source")[i] for i in on_pass]
        assert owners == {"acc"} and sources.count("acc_idm") >= 0.95 * len(sources)
        assert _curve_entry_speed(res) > _curve_entry_speed(_H.run_curve_cap_with_lead(cadence=cadence, lead_speed=None)) + 0.4

    @pytest.mark.xfail(strict=True, reason="T-ACC-CURVE-OWNER-WITH-LEAD: behind a lead the curve deceleration is IDM's free-road term, which fades "
                                           "near v0 — the car enters the R40 cap 7–9 % fast (0.138–0.142 g vs 0.12) where the free car is at its cap")
    @pytest.mark.parametrize("cadence", ["asleep", "awake"])
    def test_the_following_car_enters_the_curve_at_its_cap(self, cadence):
        assert _curve_entry_speed(_H.run_curve_cap_with_lead(cadence=cadence)) <= 1.02 * CURVE_CAP_MPS
