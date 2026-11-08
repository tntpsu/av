"""tools/longitudinal_delivery.py — IDM demand delivery and the inner-loop measurement contract (2026-11-04)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import longitudinal_delivery as ld  # noqa: E402

DT = 0.05


def _stop(n=120, idm=-3.0, delivered=1.0, throttle_on=False, pid_ratio=None, v0=20.0):   # 20 → 2 m/s: never stops (a stopped car delivers nothing)
    """Ego braking at `delivered`·|idm| while IDM asks `idm`; optional throttle and an inner-loop field at `pid_ratio`× the truth."""
    t = np.arange(n) * DT
    a = np.full(n, idm * delivered)
    v = np.maximum(0.0, v0 + np.cumsum(a) * DT)
    idm_arr = np.full(n, idm)
    thr = np.full(n, 0.10 if throttle_on else 0.0)
    pid = None if pid_ratio is None else np.gradient(v, t) * pid_ratio
    return v, t, idm_arr, thr, pid


def test_delivery_ok_when_the_demand_is_met():
    v, t, idm, thr, _ = _stop()
    d = ld.idm_delivery(v, t, idm, acc_active=np.ones_like(v), throttle=thr, brake=np.full_like(v, 0.5), accel_cmd_raw=np.full_like(v, -2.0))
    assert d["verdict"] == "ok" and 0.9 <= d["delivered_ratio_p50"] <= 1.1 and d["throttle_frac"] == 0.0 and d["pinned_frac"] == 0.0


def test_under_delivery_and_throttle_are_named():
    v, t, idm, thr, _ = _stop(delivered=0.4, throttle_on=True)
    d = ld.idm_delivery(v, t, idm, acc_active=np.ones_like(v), throttle=thr, brake=np.zeros_like(v), accel_cmd_raw=np.full_like(v, -0.432))
    assert d["verdict"] == "under_delivered" and d["delivered_ratio_p50"] < 0.5
    assert d["throttle_frac"] == 1.0 and d["brake_zero_frac"] == 1.0 and d["pinned_frac"] == 1.0
    assert "UNDER_DELIVERED" in d["summary"]


def test_delivery_not_exercised_below_the_threshold():
    v, t, idm, thr, _ = _stop(idm=-0.6)          # IDM above the −1.0 braking threshold → not counted
    assert ld.idm_delivery(v, t, idm, throttle=thr)["verdict"] == "not_exercised"
    assert ld.idm_delivery(v[:10], t[:10], idm[:10])["verdict"] == "not_exercised"


@pytest.mark.parametrize("ratio,verdict", [(1.0, "ok"), (4.6, "mismatch"), (0.3, "mismatch")])
def test_measurement_ratio_verdicts(ratio, verdict):
    v, t, _, _, pid = _stop(pid_ratio=ratio)
    m = ld.measurement_ratio(pid, v, t)
    assert m["verdict"] == verdict, m
    assert abs(m["ratio_p50"] - ratio) < 0.15 * ratio


def test_measurement_absent_and_not_exercised():
    v, t, _, _, _ = _stop()
    assert ld.measurement_ratio(None, v, t)["verdict"] == "absent"
    assert ld.measurement_ratio(np.full_like(v, np.nan), v, t)["verdict"] == "absent"
    flat_v = np.full(200, 8.0); flat_t = np.arange(200) * DT
    assert ld.measurement_ratio(np.zeros(200), flat_v, flat_t)["verdict"] == "not_exercised"


def test_mismatch_runs_find_the_inflated_segment():
    n = 300; t = np.arange(n) * DT
    a = np.zeros(n); a[100:160] = -2.0
    v = 10.0 + np.cumsum(a) * DT
    pid = np.gradient(v, t) * 4.6
    runs = ld.mismatch_runs(pid, v, t)
    assert len(runs) == 1 and 95 <= runs[0][0] <= 105 and 150 <= runs[0][1] <= 165, runs
    assert ld.mismatch_runs(np.gradient(v, t), v, t) == []


def test_throttle_into_lead_onsets_are_rising_edges():
    n = 100
    thr = np.zeros(n); thr[10:20] = 0.1; thr[50:60] = 0.1; thr[80:90] = 0.1
    idm = np.full(n, -1.5); idm[80:90] = -0.2                 # third episode: IDM not braking → not an onset
    act = np.ones(n)
    assert list(ld.throttle_into_lead_onsets(thr, idm, act)) == [10, 50]
    act[50:60] = 0.0                                           # ACC inactive → not counted
    assert list(ld.throttle_into_lead_onsets(thr, idm, act)) == [10]


def _hold_arrays(n=400, err=-0.13, cmd=0.0, owner=b"profile", acc=0.0, target_step=False):
    t = np.arange(n) * 0.05
    v = 5.60 + err + 0.01 * np.sin(t)
    tgt = np.full(n, 5.60)
    ra = np.zeros(n)
    if target_step:
        tgt[: n // 2] = np.linspace(15.6, 5.6, n // 2)   # launch ramp (0.05 m/s per frame > HOLD_STEADY_TARGET_RATE): not steady
        ra[: n // 2] = -1.0                                # and the planner is still asking for acceleration there
    return dict(speed=v, target_final=tgt, owner=np.array([owner] * n), accel_cmd_raw=np.full(n, cmd),
                curvature=np.full(n, 0.025), acc_active=np.full(n, acc), reference_accel=ra)


def test_speed_hold_authority_reports_the_legacy_shortfall():
    from tools.longitudinal_delivery import speed_hold_authority
    r = speed_hold_authority(**_hold_arrays())
    assert r["verdict"] == "shortfall" and abs(r["err_median_mps"] + 0.13) < 0.01 and r["dead_zone_frac"] > 0.9


def test_speed_hold_authority_passes_when_held_and_when_the_loop_is_pushing():
    from tools.longitudinal_delivery import speed_hold_authority
    assert speed_hold_authority(**_hold_arrays(err=0.02))["verdict"] == "ok"
    pushing = speed_hold_authority(**_hold_arrays(err=-0.13, cmd=0.12))
    assert pushing["verdict"] == "shortfall" and pushing["dead_zone_frac"] == 0.0   # off target but the loop has authority → median rule


def test_speed_hold_authority_excludes_acc_owned_and_unsteady_frames():
    from tools.longitudinal_delivery import speed_hold_authority
    assert speed_hold_authority(**_hold_arrays(acc=1.0))["verdict"] == "not_exercised"
    assert speed_hold_authority(**_hold_arrays(owner=b"acc"))["verdict"] == "not_exercised"
    half = speed_hold_authority(**_hold_arrays(target_step=True))
    assert half["frames"] < 220, half["frames"]                       # only the steady half counts
    assert speed_hold_authority(None, None, None, None)["verdict"] == "absent"


# ── posted limit (T-LONG-POSTED-LIMIT-NOT-IN-TARGET, 2026-11-08) ──────────────────────────────────────────────────────

def _hairpin_like(n=600, v_straight=6.63, target=12.0, limit=6.706):
    """Legacy-chain hairpin straight: target 12.0, posted 6.706, the car at 6.63 on Unity's clamp."""
    v = np.full(n, v_straight) + 0.01 * np.sin(np.arange(n) * 0.05)
    tgt = np.full(n, target); lim = np.full(n, limit)
    own = np.array([b"target_limit"] * n); cmd = np.full(n, 0.54); aa = np.zeros(n)
    return v, tgt, lim, own, cmd, aa


def test_speed_hold_measures_against_min_of_target_and_posted_limit():
    v, tgt, lim, own, cmd, aa = _hairpin_like()
    without = ld.speed_hold_authority(v, tgt, own, cmd, acc_active=aa)
    with_lim = ld.speed_hold_authority(v, tgt, own, cmd, acc_active=aa, speed_limit=lim)
    assert without["err_median_mps"] < -5.0                                  # the −5.37 the hairpin sample printed
    assert abs(with_lim["err_median_mps"] + 0.076) < 0.02 and with_lim["verdict"] == "shortfall"   # 6.63 vs 6.706: a real −0.08
    assert with_lim["limit_bound_frac"] > 0.99 and "posted limit" in with_lim["summary"]


def test_speed_hold_ignores_an_absent_zero_or_higher_limit():
    v, tgt, lim, own, cmd, aa = _hairpin_like(target=6.60, limit=0.0)
    a = ld.speed_hold_authority(v, tgt, own, cmd, acc_active=aa)
    b = ld.speed_hold_authority(v, tgt, own, cmd, acc_active=aa, speed_limit=lim)
    c = ld.speed_hold_authority(v, tgt, own, cmd, acc_active=aa, speed_limit=np.full_like(lim, np.nan))
    d = ld.speed_hold_authority(v, tgt, own, cmd, acc_active=aa, speed_limit=np.full_like(lim, 29.06))
    assert a["err_median_mps"] == b["err_median_mps"] == c["err_median_mps"] == d["err_median_mps"]
    assert d["limit_bound_frac"] == 0.0 and "posted limit" not in d["summary"]


def test_posted_limit_unbound_predicate():
    v, tgt, lim, own, cmd, aa = _hairpin_like()
    r = ld.posted_limit_unbound(v, tgt, lim, acc_active=aa)
    assert r["verdict"] == "unbound" and r["frac"] > 0.99 and abs(r["max_excess_mps"] - 5.294) < 0.01
    ok = ld.posted_limit_unbound(v, np.full_like(tgt, 6.706), lim, acc_active=aa)
    assert ok["verdict"] == "ok" and ok["frac"] == 0.0
    assert ld.posted_limit_unbound(v, tgt, lim, acc_active=np.ones_like(aa))["verdict"] == "absent"    # ACC-owned frames do not count
    assert ld.posted_limit_unbound(v, tgt, None)["verdict"] == "absent"
    assert "posted_limit" in ld.PLANNER_OWNERS


def test_posted_limit_owned_frames_are_reported_as_a_ratio_not_judged():
    """Unity's CarController attenuates throttle above 0.90 of the posted limit and cuts it above 0.98, so a posted-limit-owned
    frame holds ~0.975 of the limit whatever the stack commands (T-UNITY-SPEED-PREVENTION-BAND)."""
    n = 600
    v = np.full(n, 6.54) + 0.01 * np.sin(np.arange(n) * 0.05); tgt = np.full(n, 6.706); lim = np.full(n, 6.706)
    own = np.array([b"posted_limit"] * 300 + [b"profile"] * 300); cmd = np.full(n, 0.05); aa = np.zeros(n)
    v[300:] = 3.95 + 0.01 * np.sin(np.arange(300) * 0.05); tgt[300:] = 3.96; lim[300:] = 5.36
    r = ld.speed_hold_authority(v, tgt, own, cmd, acc_active=aa, speed_limit=lim)
    assert r["verdict"] == "ok" and 280 <= r["frames"] <= 300 and 280 <= r["limit_frames"] <= 300, r   # the target step costs a few "steady" frames
    assert abs(r["err_median_mps"] + 0.01) < 0.01 and "v/limit median 0.97" in r["summary"], r["summary"]
    only_limit = ld.speed_hold_authority(v[:300], tgt[:300], own[:300], cmd[:300], acc_active=aa[:300], speed_limit=lim[:300])
    assert only_limit["verdict"] == "not_exercised" and only_limit["limit_frames"] >= 280


def test_posted_limit_frames_are_judged_when_the_plant_delivers_the_throttle():
    """T-UNITY-SPEED-PREVENTION-BAND: on the 2026-11-08 player (throttle_effective ≈ throttle) posted-limit frames are judged;
    on a legacy player (effective ≈ 0.15 × command near the limit) they stay reported-only."""
    n = 400; limit = 6.706
    v = np.full(n, limit - 0.01) + 0.005 * np.sin(np.arange(n) * 0.05); tgt = np.full(n, limit); lim = np.full(n, limit)
    own = np.array([b"posted_limit"] * n); cmd = np.full(n, 0.03); aa = np.zeros(n); thr = np.full(n, 0.04)
    new = ld.speed_hold_authority(v, tgt, own, cmd, acc_active=aa, speed_limit=lim, throttle=thr, throttle_effective=thr)
    assert new["verdict"] == "ok" and new["frames"] >= 380 and "judged" in new["summary"], new["summary"]
    v_leg = np.full(n, 0.975 * limit) + 0.005 * np.sin(np.arange(n) * 0.05)
    legacy = ld.speed_hold_authority(v_leg, tgt, own, cmd, acc_active=aa, speed_limit=lim, throttle=thr, throttle_effective=thr * 0.15)
    assert legacy["verdict"] == "not_exercised" and legacy["limit_frames"] >= 380 and "legacy player" in legacy["summary"]
    absent = ld.speed_hold_authority(v_leg, tgt, own, cmd, acc_active=aa, speed_limit=lim)
    assert absent["verdict"] == "not_exercised" and "reported, not judged" in absent["summary"]
