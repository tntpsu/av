"""Regime-transition crossfade windows of a recording (T-LAUNCH-LOW-SPEED-WRITER-PERCEPTION-REFERENCE, 2026-11-11).

A window is a run of frames with `control/regime_blend_weight` < 1. The crossfade's PARTNER (`control/regime_blend_partner_cmd`) must be the
outgoing controller's last command — the command sent on the frame before the window opened. Under the legacy `pp_pipeline` arm the partner
was the Pure Pursuit pipeline's live command on the perception reference point: on the first three-lane drive (recording_20261111_125107)
it sat at +0.70 while both lane-model controllers read 0, and both launch transitions injected it (1.06 m at 4 s). ONE helper for the lint
(`regime_transition_partner`), analyze §25, and the PhilViz issue / triage / layer-health consumers.

    python3 tools/regime_transitions.py <recording.h5>
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import h5py
import numpy as np

F_W = "control/regime_blend_weight"
F_REGIME = "control/regime"
F_SENT = "control/steering"
F_PARTNER = "control/regime_blend_partner_cmd"
F_SOURCE = "control/regime_blend_partner_source"
F_INCOMING = "control/regime_blend_incoming_cmd"
F_PP_LEGACY = "control/steering_post_smoothing"   # the PP pipeline's final command — the legacy partner, for files without the fields
INJECTION_WARN_CMD = 0.05      # partner further than this from BOTH parties (outgoing command, incoming command) = a third controller entered the hand-off
REGIME_NAMES = {-1: "Stanley", 0: "PP", 1: "LMPC", 2: "NMPC"}


def _s(x) -> str:
    return x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x)


def transition_windows(f: h5py.File) -> Dict[str, Any]:
    """Per window: frames, regimes, outgoing command, partner (mean / max distance from the nearest party), source, incoming + sent means."""
    if F_W not in f or F_REGIME not in f or F_SENT not in f:
        return {"status": "absent", "windows": [], "n_windows": 0, "max_injection": float("nan"), "source_counts": {}}
    w = np.asarray(f[F_W][:], dtype=float); reg = np.asarray(f[F_REGIME][:], dtype=float); sent = np.asarray(f[F_SENT][:], dtype=float)
    n = min(len(w), len(reg), len(sent))
    has_fields = F_PARTNER in f and F_SOURCE in f
    partner = np.asarray(f[F_PARTNER][:n], dtype=float) if has_fields else None
    source = [_s(x) for x in f[F_SOURCE][:n]] if has_fields else None
    estimated = False
    if partner is None:
        # Files before 2026-11-11 PM: the legacy partner was the PP pipeline's final command — recorded as the last PP limiter stage.
        for key in (F_PP_LEGACY, "control/steering_post_rate_limit"):
            if key in f:
                partner = np.asarray(f[key][:n], dtype=float); source = ["pp_pipeline(est)"] * n; estimated = True
                break
    incoming = np.asarray(f[F_INCOMING][:n], dtype=float) if F_INCOMING in f else None
    t = None
    if "vehicle/unity_time" in f:
        ut = np.asarray(f["vehicle/unity_time"][:n], dtype=float); t = ut - ut[0]
    inwin = w[:n] < 1.0
    idx = np.where(inwin)[0]
    windows: List[Dict[str, Any]] = []
    if len(idx):
        for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            a, b = int(run[0]), int(run[-1])
            if a == 0:
                continue   # a window open at frame 0 has no outgoing command
            outgoing = float(sent[a - 1])
            row = {"start": a, "end": b, "n": b - a + 1, "t0_s": float(t[a]) if t is not None else float("nan"),
                   "from": int(reg[a - 1]), "to": int(reg[a]), "from_name": REGIME_NAMES.get(int(reg[a - 1]), "?"), "to_name": REGIME_NAMES.get(int(reg[a]), "?"),
                   "outgoing_cmd": outgoing, "sent_mean": float(np.mean(sent[a:b + 1]))}
            if incoming is not None:
                row["incoming_mean"] = float(np.nanmean(incoming[a:b + 1]))
            if partner is not None:
                # The injection is the partner's distance from the NEAREST party of the switch: the outgoing command (the frame before the
                # window) or the incoming controller's own command — a live party (the Stanley law in an X→Stanley window IS the incoming
                # one) reads 0; a third controller (legacy PP on the perception reference) reads its full offset.
                dev = np.abs(partner[a:b + 1] - outgoing)
                if incoming is not None:
                    dev = np.minimum(dev, np.abs(partner[a:b + 1] - incoming[a:b + 1]))
                srcs = source[a:b + 1]
                row.update({"partner_mean": float(np.mean(partner[a:b + 1])), "partner_max_dev": float(np.nanmax(dev)),
                            "source": max(set(srcs), key=srcs.count)})
            windows.append(row)
    counts: Dict[str, int] = {}
    if source is not None:
        for j in idx:                      # inside windows only
            x = source[j]
            if x and x != "none":
                counts[x] = counts.get(x, 0) + 1
    if not windows:
        return {"status": "no_transitions", "windows": [], "n_windows": 0, "max_injection": 0.0, "source_counts": counts, "fields_present": has_fields}
    if partner is None:
        return {"status": "legacy_fields", "windows": windows, "n_windows": len(windows), "max_injection": float("nan"), "source_counts": counts, "fields_present": False}
    max_inj = max(wd["partner_max_dev"] for wd in windows)
    return {"status": "injection" if max_inj > INJECTION_WARN_CMD else "ok", "windows": windows, "n_windows": len(windows),
            "max_injection": float(max_inj), "source_counts": counts, "fields_present": has_fields, "partner_estimated": estimated}


def format_windows(r: Dict[str, Any]) -> List[str]:
    out = [f"Regime transitions: {r['n_windows']} window(s), status {r['status']}, max |partner − nearest party| "
           f"{r['max_injection']:.3f} (sources {r.get('source_counts', {})})"]
    for wd in r.get("windows", []):
        extra = (f"partner {wd['partner_mean']:+.3f} (dev {wd['partner_max_dev']:.3f}, {wd['source']})" if "partner_mean" in wd else "partner n/a")
        inc = f" incoming {wd['incoming_mean']:+.3f}" if "incoming_mean" in wd else ""
        out.append(f"   t {wd['t0_s']:5.1f}s {wd['from_name']}→{wd['to_name']} {wd['n']} fr: outgoing {wd['outgoing_cmd']:+.3f} {extra}{inc} sent {wd['sent_mean']:+.3f}")
    return out


def main(argv: List[str]) -> int:
    if len(argv) < 2:
        print(__doc__); return 2
    with h5py.File(argv[1], "r") as f:
        r = transition_windows(f)
    print("\n".join(format_windows(r)))
    return 1 if r["status"] == "injection" else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
