"""Bounded development scenes and measurement-only replay, separate from all driving."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import gzip
from pathlib import Path

import numpy as np

from behavior.actor_motion_kernel import IDENTITY
from perception.surround_radar import RIG, SIGMA
from perception.surround_replay import encode, run
from training.surround_sensor import Body, CLEAN, DEGRADED, capture
from training.traffic_audit import require
from training.traffic_dataset import SOURCES as ACTOR_SOURCES, sha
from training.traffic_scenarios import HZ, MODES, ROOT
from training.traffic_train import write
from training.traffic_v2_scenarios import draw, simulate

ARMS = {"clean": CLEAN, "degraded": DEGRADED}
FAMILIES = ("long_release", "three_pulses", "late_gain", "fast_gain", "fast_lift")
EXTRA = ("occlusion", "visible_control", "front", "blind", "outage", "reaccelerate", "empty")
SOURCES = ("perception/surround_radar.py", "perception/surround_tracking.py",
           "perception/surround_replay.py", "training/surround_sensor.py",
           "training/surround_study.py", "training/surround_metrics.py", "training/traffic_v2_scenarios.py")
STEP_MS = 100


def fixture(name, side, t):
    y = side*3.6
    if name == "occlusion":
        return (Body(-33.+6.2*t, y, 6.2), Body(-42.+2.*t, y, 2.))
    if name == "visible_control":
        return (Body(-42.+2.*t, y, 2.),)
    if name == "front":
        return (Body(35.-2.*t, 0., -2.),)
    if name == "blind":
        return (Body(12., y, 0.),)
    if name == "outage":
        return (Body(-22.+t, y, 1.),)
    if name == "reaccelerate":
        # Two seconds of slowing, followed by two of renewed acceleration.
        a, b = min(2., max(0., t-2.)), min(2., max(0., t-4.))
        x = -48.+6.*min(t, 2.)+6.*a-a*a+2.*b+b*b+6.*max(0., t-6.)
        return (Body(x, y, 6.-2.*a+2.*b),)
    if name == "empty":
        return ()
    raise ValueError("Unknown fixture")


def encounters(seed, worlds):
    for name in EXTRA:
        for side in (-1, 1):
            yield name, f"{name}/{side}", [fixture(name, side, i/10) for i in range(81)]
    for name in FAMILIES:
        for i in range(worlds):
            scene = draw("train", name, seed, i)
            for mode in MODES:
                path = simulate(scene, mode)[::HZ//10]
                # Full-precision, straight road. Use native lane offset only in
                # rendering and evaluation. The estimator receives no lane index.
                yield name, scene.group, [
                    tuple(Body(row[j]-row[0], row[9]*3.6, row[j+1]-row[1]) for j in (2, 4, 6))
                    for row in path.tolist()]


def render(folder, seed, worlds):
    require(type(worlds) is int and 1 <= worlds <= 32, "Use 1 to 32 draws per family")
    with ExitStack() as files:
        def stream(name):
            handle = files.enter_context((folder/name).open("xb"))
            return files.enter_context(gzip.GzipFile(filename="", fileobj=handle, mode="wb",
                                                       mtime=0, compresslevel=3))
        truth = stream("truth.jsonl.gz")
        scans = {arm: stream(arm+"-scans.jsonl.gz") for arm in ARMS}
        for index, (name, group, scenes) in enumerate(encounters(seed, worlds)):
            truth.write(encode(dict(family=name, group=group,
                                    frames=[[asdict(b) for b in bodies] for bodies in scenes])))
            for arm, effects in ARMS.items():
                rows = []
                for i, bodies in enumerate(scenes):
                    # End before either arm would require extrapolated labels.
                    if i*STEP_MS+max(a.delay_ms for a in ARMS.values()) > (len(scenes)-1)*STEP_MS:
                        break
                    healthy = () if name == "outage" and 30 <= i < 40 else tuple(RIG)
                    packet = capture(bodies, i*STEP_MS, f"{seed}/{index}", effects, healthy)
                    rows.append(packet.wire())
                scans[arm].write(encode(rows))


def spec(seed, worlds):
    import scipy
    require(type(seed) is int and 0 <= seed < 2**63, "Invalid study seed")
    sources = {s: sha(ROOT/s) for s in ACTOR_SOURCES + SOURCES}
    return dict(schema="surround_radar_study_v1", synthetic=True, offline_only=True,
                command_authority=False, qualification_credit=False, seed=seed,
                draws_per_family=worlds, simulator_families=FAMILIES, modes=MODES, fixtures=EXTRA,
                backend=IDENTITY, step_ms=STEP_MS, sources=sources,
                radar={k: asdict(m) for k, m in RIG.items()}, sigma=SIGMA,
                arms={k: asdict(a) for k, a in ARMS.items()}, numpy=np.__version__, scipy=scipy.__version__)


def study(folder, seed, worlds):
    from training.surround_metrics import evaluate
    plan = spec(seed, worlds)
    folder.mkdir(parents=True, exist_ok=False)
    write(folder/"plan.json", plan)
    render(folder, seed, worlds)
    retained = {p.name: sha(p) for p in folder.iterdir()}
    metrics = {}
    for arm in ARMS:
        print("Replaying", arm, flush=True)
        source, out = folder/(arm+"-scans.jsonl.gz"), folder/(arm+"-tracks.jsonl.gz")
        run(source, out)
        metrics[arm] = evaluate(folder/"truth.jsonl.gz", out)
    require(plan == spec(seed, worlds) and all(sha(folder/name) == value for name, value in retained.items()),
            "Study changed")
    write(folder/"metrics.json", metrics)
    write(folder/"completed.json", dict(command_authority=False, qualification_credit=False,
                                        files={p.name: sha(p) for p in sorted(folder.iterdir())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=2026123103)
    parser.add_argument("--worlds", type=int, default=8)
    args = parser.parse_args()
    study(args.folder, args.seed, args.worlds)
