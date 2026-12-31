"""Small reproducible adjacent-lane interactions for offline model development.

Use the car-following and conditional response laws from this repository. Ego
is a prescribed longitudinal trajectory, with no vehicle or simulator commands.
"""
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import yaml

from behavior.coordinated_prediction import actor_step
from behavior.driver_response_model import DriverResponse, ResponseBounds, ResponseMode
from behavior.exit_yield import YieldActor
from behavior.lane_change import LaneChangeConfig


ROOT = Path(__file__).resolve().parents[1]
HZ = 20
DURATION = 12
START = 2 * HZ
LANES = SimpleNamespace(lane_count=3, lane_width_m=3.6)
RAW = ('ego_station_m', 'ego_mps', 'actor_station_m', 'actor_mps',
       'leader_station_m', 'leader_mps', 'follower_station_m', 'follower_mps',
       'ego_signal_toward_actor', 'lane_delta')
MODES = ('no_signal', 'open', 'hold', 'close')
# Split scenario mechanisms and response timing profiles before drawing any motion.
FAMILIES = {
    'train': ('parallel', 'rear_pass', 'slower_lead', 'braking_wave',
              'rear_accelerates', 'ego_yields', 'queue_restart', 'signal_cancelled'),
    'validation': ('brake_and_release', 'signal_repeated'),
    'test': ('double_brake', 'delayed_rear_surge'),
}
DELAYS = {'train': (.25, .5, .75, 1., 1.5), 'validation': (.375, 1.25), 'test': (.625, 1.75)}


def digest(value):
    raw = json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def config():
    return LaneChangeConfig.from_config(yaml.safe_load((ROOT/'config/av_stack_config.yaml').read_text()))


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
    onset: float
    strength: float
    bounds: ResponseBounds

    @property
    def group(self):
        return digest(asdict(self))


def draw(split, family, seed, number):
    if family not in FAMILIES[split]:
        raise ValueError('Scenario assigned to a different split')
    rng = random.Random(digest([seed, family, number]))
    u = rng.uniform
    # Balance the two adjacent lanes and the initial role independently.
    side = 1 if number % 2 else -1
    sign = 1 if (number // 2) % 2 else -1
    ego = u(6.25, 12.)
    speed = ego + u(-1.2, 1.2)
    gap = sign * u(4., 54.)
    headway = u(26., 85.)
    strength = u(.45, .85)
    onset = u(2.3, 4.4)
    if family == 'parallel':
        speed, headway = ego + u(-.25, .25), u(72., 125.)
    elif family == 'rear_pass':
        gap, speed, headway = -u(14., 52.), ego + u(3., 7.), u(75., 115.)
    elif family == 'slower_lead':
        gap, speed = u(9., 39.), ego - u(1.5, 4.)
    elif family in ('rear_accelerates', 'delayed_rear_surge'):
        speed, gap, headway = ego + u(-.5, .5), -u(7., 35.), u(52., 96.)
        if family == 'delayed_rear_surge':
            onset = u(5.1, 7.1)
    elif family in ('braking_wave', 'brake_and_release', 'double_brake'):
        headway = u(18., 32.)
        speed = u(7.5, 12.)
    elif family == 'queue_restart':
        ego, speed, headway = u(2.5, 5.), u(.6, 2.5), u(7.5, 12.)
    elif family == 'ego_yields':
        gap, speed = -u(4., 20.), ego + u(.15, 1.5)
    leader = max(0., speed + u(-.75, 1.25))
    if family == 'queue_restart':
        leader = 0.
    bounds = ResponseBounds(u(.65, 1.8), rng.choice(DELAYS[split]), u(.7, 1.3), u(1.5, 2.5), 75.)
    return Scene(family, side, ego, gap, speed, headway, u(24., 70.), leader,
                 max(0., speed + u(-1., 1.)), onset, strength, bounds)


def signal(s, tick, mode):
    if mode == 'no_signal' or tick < START:
        return False
    age = (tick - START) / HZ
    if s.family == 'signal_cancelled':
        return age < s.onset - 1.
    if s.family == 'signal_repeated':
        return age < 1. or age >= s.onset
    return True


def smooth(age, duration):
    x = min(1., max(0., age/duration))
    return x*x*(3.-2.*x)


def profiles(s, time):
    """Exogenous motion affects preferences only. Other cars still follow their leaders."""
    age = time - s.onset
    ego, base, leader = s.ego, s.speed, s.leader
    if s.family == 'ego_yields':
        ego -= s.strength * 2.4 * smooth(age, 2.5)
    elif s.family in ('rear_accelerates', 'delayed_rear_surge'):
        base += s.strength * 5. * smooth(age, 1.5)
    elif s.family == 'queue_restart':
        leader = 7. * smooth(age, 2.)
        base += 6. * smooth(age - .4, 2.)
    elif s.family in ('braking_wave', 'brake_and_release', 'double_brake'):
        brake = smooth(age, 1.6)
        if s.family != 'braking_wave':
            brake -= smooth(age - 2., 1.7)
        if s.family == 'double_brake':
            brake += smooth(age - 4., 1.6)
        leader *= 1. - s.strength * brake
    return ego, base, leader


def simulate(s, mode, step=actor_step):
    """Return one 20 Hz path. All four branches start from identical geometry."""
    if mode not in MODES:
        raise ValueError('Unknown signal/response variant')
    response = DriverResponse(ResponseMode[mode.upper() if mode != 'no_signal' else 'OFF'], s.bounds)
    station = 500.
    x, lane = station+s.gap, 1+s.side
    actors = tuple(YieldActor('traffic/'+str(k), lane, position, v, v, True)
                   for k, (position, v) in enumerate(((x, s.speed), (x+s.headway, s.leader),
                                                        (x-s.tailway, s.follower))))
    path = np.empty((HZ*DURATION+1, len(RAW)), dtype='<f8')
    cfg = config()
    for tick in range(len(path)):
        speed, base, lead = profiles(s, tick/HZ)
        lit = signal(s, tick, mode)
        path[tick] = (station, speed, *(x for car in actors for x in (car.station_m, car.speed_mps)),
                      int(lit), s.side)
        if tick == len(path)-1:
            break
        response.observe(lit, lane if lit else -1, lane, True, actors[0].station_m-station)
        preferences = (response.step(base, 1/HZ), lead, s.follower)
        inputs = tuple(replace(car, desired_speed_mps=v) for car, v in zip(actors, preferences, strict=True))
        actors, _ = step(inputs, station, speed, 0., LANES, cfg, 1/HZ)
        station += profiles(s, (tick+1)/HZ)[0]/HZ
    return path
