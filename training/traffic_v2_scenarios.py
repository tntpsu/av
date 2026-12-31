"""New adjacent-traffic experiments. Events change preferences, never measured velocities."""
from dataclasses import asdict, dataclass, replace
import random

import numpy as np

from behavior.coordinated_prediction import actor_step
from behavior.driver_response_model import DriverResponse, ResponseBounds, ResponseMode
from behavior.exit_yield import YieldActor
from training.traffic_scenarios import DURATION, HZ, LANES, MODES, RAW, START, config, digest, smooth

FAMILIES = {
    "train": ("short_release", "long_release", "lighter_repeat", "sudden_stop",
              "partial_recovery", "three_pulses", "early_gain", "late_gain",
              "rear_burst", "fast_coast", "fast_lift", "fast_gain"),
    "validation": ("fading_train", "slow_then_stop", "rear_restarts", "fast_return", "steady_drift"),
    "test": ("harder_repeat", "brake_after_gain", "rear_two_stage", "fast_lift_retry",
             "late_gain_ego_lift", "steady_ripple"),
}
# Distinct timing sets also exclude the first dataset's training delays.
DELAYS = {"train": (.2, .45, .7, .95, 1.2, 1.6), "validation": (.35, 1.35), "test": (.55, 1.85)}
REAR = {"early_gain", "late_gain", "rear_burst", "rear_restarts", "rear_two_stage", "late_gain_ego_lift"}
FAST = {"fast_coast", "fast_lift", "fast_gain", "fast_return", "fast_lift_retry"}
CONTROL = {"steady_drift", "steady_ripple"}


@dataclass(frozen=True)
class Scene:
    family: str
    side: int
    ego: float
    gap: float
    speed: float
    headway: float
    tailway: float
    leader: float
    follower: float
    bounds: ResponseBounds
    # (start, rise time, desired-speed increment) in seconds and m/s
    lead_events: tuple = ()
    actor_events: tuple = ()
    ego_events: tuple = ()

    @property
    def group(self):
        return digest(asdict(self))


def draw(split, family, seed, number):
    if family not in FAMILIES[split]:
        raise ValueError("Scenario assigned to a different split")
    rng = random.Random(digest(["v2", seed, split, family, number]))
    u = rng.uniform
    side = 1 if number % 2 else -1
    gap = (1 if (number // 2) % 2 else -1) * u(5., 48.)
    ego = u(6., 12.)
    speed = u(7., 12.)
    headway = u(17., 32.)
    lead, actor, own = (), (), ()
    t = u(2.15, 4.8)
    if family in FAST:
        speed = ego + u(4., 8.)
        gap, headway = -u(26., 74.), u(75., 125.)
        k = u(2., 4.)
        if family == "fast_lift":
            actor = ((t, 1., -k),)
        elif family == "fast_gain":
            actor = ((t, 1.5, k),)
        elif family == "fast_return":
            actor = ((t, 1., k), (t+2.1, .7, -k))
        elif family == "fast_lift_retry":
            actor = ((t, .9, -k), (t+u(1.4, 3.), 1.1, k+1.5))
    elif family in REAR:
        gap, headway = -u(4., 26.), u(60., 110.)
        speed = ego + u(-.65, 1.35)
        k = u(3., 7.)
        if family == "early_gain":
            actor = ((t, u(.4, 2.), k),)
        elif family == "late_gain":
            actor = ((u(4.8, 8.), u(.45, 1.8), k),)
        elif family == "rear_burst":
            actor = ((t, .85, k), (t+u(1., 3.), 1.2, -.8*k))
        elif family == "rear_restarts":
            actor = ((t, .75, -1.5), (t+2., 1., k+1.5))
        elif family == "rear_two_stage":
            actor = ((t, .9, .35*k), (t+u(1.3, 3.), 1.1, .65*k))
        else:
            t = u(4.6, 7.35)
            actor = ((t, 1.15, k),)
            own = ((t+u(-.9, .9), 2., -u(.5, 2.)),)
    elif family in CONTROL:
        speed, headway = ego + u(-.6, .6), u(50., 105.)
        k = u(-.6, .6)
        lead = ((t, 2., k),)
        if family == "steady_ripple":
            lead += ((t+2.5, 2., -k),)
    leader = speed + u(-.5, 1.25)
    if family not in REAR | FAST | CONTROL:
        k = u(.45, .9)*leader
        width = u(.55, 1.55)
        rest = u(.35, 1.1)
        release = t+width+rest
        if family == "brake_after_gain":
            lead = ((t, 1., 2.), (release+.45, width, -k-2.))
        elif family == "slow_then_stop":
            lead = ((t, 1.4, -.25*k), (release, .6, -.75*k))
        else:
            lead = ((t, width, -k),)
            if family == "partial_recovery":
                lead += ((release, 1.3, .6*k),)
            elif family != "sudden_stop":
                resume = release + (u(2.4, 3.3) if family == "long_release" else u(1.2, 2.1))
                f = {"lighter_repeat": .55, "harder_repeat": 1., "fading_train": .7}.get(family, 1.)
                if family == "harder_repeat":
                    lead = ((t, width, -.55*k), (release, 1., .55*k))
                else:
                    lead += ((release, 1., k),)
                lead += ((resume, .95, -f*k),)
                if family in ("three_pulses", "fading_train"):
                    last = .35 if family == "fading_train" else 1.
                    lead += ((resume+1.15, .75, f*k), (resume+2.2, .8, -last*k))
    bounds = ResponseBounds(u(.6, 1.9), rng.choice(DELAYS[split]), u(.7, 1.35), u(1.5, 2.6), 75.)
    return Scene(family, side, ego, gap, speed, headway, u(26., 75.), leader, speed+u(-1., 1.),
                 bounds, lead, actor, own)


def profile(initial, events, t):
    return initial + sum(change*smooth(t-start, rise) for start, rise, change in events)


def simulate(s, mode, step=actor_step):
    """Four matched variants with independent longitudinal preference schedules."""
    if mode not in MODES:
        raise ValueError("Unknown response mode")
    response = DriverResponse(ResponseMode.OFF if mode == "no_signal" else ResponseMode[mode.upper()], s.bounds)
    station, lane = 500., 1+s.side
    x = station+s.gap
    actors = tuple(YieldActor("traffic/"+str(i), lane, pos, v, v, True)
                   for i, (pos, v) in enumerate(((x, s.speed), (x+s.headway, s.leader),
                                                 (x-s.tailway, s.follower))))
    path = np.empty((DURATION*HZ+1, len(RAW)), dtype="<f8")
    cfg = config()
    for tick in range(len(path)):
        t = tick/HZ
        speed = profile(s.ego, s.ego_events, t)
        lit = tick >= START and mode != "no_signal"
        path[tick] = (station, speed, *(v for a in actors for v in (a.station_m, a.speed_mps)), int(lit), s.side)
        if tick == len(path)-1:
            break
        response.observe(lit, lane if lit else -1, lane, True, actors[0].station_m-station)
        prefs = (response.step(profile(s.speed, s.actor_events, t), 1/HZ),
                 profile(s.leader, s.lead_events, t), s.follower)
        inputs = tuple(replace(a, desired_speed_mps=v) for a, v in zip(actors, prefs, strict=True))
        actors, _ = step(inputs, station, speed, 0., LANES, cfg, 1/HZ)
        station += profile(s.ego, s.ego_events, (tick+1)/HZ)/HZ
    return path
