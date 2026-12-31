"""Observation-only comparisons for the adjacent-traffic learning study.

The full native planner requires a vehicle, permissions and a registered traffic
domain. Here only its conditional driver law and actor dynamics are exercised.
"""
from types import SimpleNamespace

import numpy as np

from behavior.coordinated_prediction import actor_step
from behavior.driver_response_model import DriverResponse, ResponseBounds, ResponseMode
from behavior.exit_yield import YieldActor
from behavior.response_hypotheses import ConditionalDriver, MODES, ResponseDomain, ResponseSeed
from training.traffic_dataset import BAND_M, CLASSES, FEATURES, HORIZONS, PAST
from training.traffic_scenarios import HZ, config

BOUNDS = ResponseBounds(1.5, .75, 1., 2., 75.)
DT = 1/HZ
STEPS = np.array(HORIZONS)*HZ


def checked(x):
    a = np.asarray(x, dtype=float)
    if (a.ndim != 3 or a.shape[1:] != (len(PAST), len(FEATURES)) or not len(a)
            or not np.isfinite(a).all() or np.any(a[:, :, [0, 2, 4, 6]] < 0.)
            or np.any(a[:, :, [3, 5]] <= 4.43)
            or not np.all(np.isin(a[:, :, 7], (0., 1.)))
            or not np.all(np.isin(a[:, :, 8], (-1., 1.))) or np.any(np.diff(a[:, :, 8], axis=1))):
        raise ValueError('Expected complete, finite fixed-lane histories from the offline dataset')
    return a


def straight_line(x):
    """Constant-speed reference for both vehicles."""
    v, g, u = checked(x)[:, -1, :3].T[:, :, None]
    t = np.array(HORIZONS)
    return np.stack((u*t, np.broadcast_to(u, (len(x), len(t))), g+(u-v)*t), axis=-1)


def _preferences(history):
    """Estimate effective desired speeds by inverting uncapped IDM on the last sample interval.

    Use the midpoint because each observation spans two actor steps. Saturated or
    poorly conditioned readings fall back to measured speed. No latent parameters.
    """
    p = config().idm
    a, b = history[-2:]
    m = (a+b)/2
    desired = []
    for col, front, gap in ((2, 4, 3), (4, None, None), (6, 2, 5)):
        v = m[col]
        accel = (b[col]-a[col])/(2*DT)
        closing = 0. if front is None else v-m[front]
        distance = 1e6 if gap is None else m[gap]-4.43
        target = p.min_gap_m + max(0., v*p.time_headway_s +
                                    v*closing/(2*np.sqrt(p.max_accel_mps2*p.comfortable_decel_mps2)))
        ratio = 1.-accel/p.max_accel_mps2-(target/max(distance, .001))**2
        inferred = v/ratio**.25 if ratio > 1e-7 and accel > -4*p.comfortable_decel_mps2 else b[col]
        desired.append(float(max(.01, min(inferred, max(20., b[col])))))
    return desired


def _branch(history, mode, speeds):
    v, gap, u, headway, front, tailway, rear, signal, side = map(float, history[-1])
    lane = 1+int(side)
    state = DriverResponse(mode, BOUNDS)
    for row in history[:-1]:
        lit = bool(row[7])
        state.observe(lit, lane if lit else -1, lane, True, float(row[1]))
        for _ in range(2):
            state.step(speeds[0], DT)
    # The effective speed inferred at the current tick already includes any
    # response so far. Do not add the observed preference shift twice.
    bases = (max(.01, speeds[0]-state.offset_mps), speeds[1], speeds[2])
    names = ('traffic/0', 'traffic/1', 'traffic/2')
    domain = ResponseDomain(names[0], tuple(zip(names, bases)), BOUNDS, 1.1, .2)
    # Relative time zero is the prediction instant. Probe mode just keeps the
    # last observed indication. No synthetic receipt or admission is created.
    seed = ResponseSeed(0., 0, domain, mode, state, lane if signal else -1, 'native_probe')
    driver = ConditionalDriver(seed, signal_policy='probe_physical_lane')
    actors = tuple(YieldActor(name, lane, pos, speed, base, True)
                   for name, pos, speed, base in zip(names, (0., headway, -tailway),
                                                     (u, front, rear), bases, strict=True))
    obs = SimpleNamespace(time_s=0., actors=actors, lane_width_m=3.6, lane_count=3)
    actors = driver.bind(obs)
    cfg = config()
    trace = np.empty((int(STEPS[-1]), 3))
    for tick in range(len(trace)):
        ego = -gap + tick*DT*v
        actors = driver.advance(actors, ego, 0., obs, DT)
        actors, _ = actor_step(actors, ego, v, 0., obs, cfg, DT)
        a = actors[0]
        trace[tick] = a.station_m, a.speed_mps, a.station_m-(ego+DT*v)
    return trace


def classify(start, gaps):
    """Use the same one-meter descriptive bin and intermediate crossing rule as the data."""
    change = abs(gaps[..., STEPS-1])-abs(start[..., None])
    crossing = np.maximum.accumulate(np.sign(gaps) != np.sign(start[..., None]), axis=-1)
    return np.select((crossing[..., STEPS-1], change < -BAND_M, change > BAND_M),
                     (3, 0, 2), default=1)


def responses(x):
    x = checked(x)
    # Matched variants can have exactly the same evidence. Compute those once.
    distinct, index = np.unique(x.reshape(len(x), -1), axis=0, return_inverse=True)
    motion = np.empty((len(distinct), len(MODES), len(HORIZONS), 3))
    codes = np.empty(motion.shape[:-1], dtype='u1')
    for i, row in enumerate(distinct):
        history = row.reshape(x.shape[1:])
        prefs = _preferences(history)
        modes = MODES if history[:, 7].any() else (ResponseMode.HOLD,)
        paths = np.array([_branch(history, m, prefs) for m in modes])
        motion[i] = paths[:, STEPS-1]
        codes[i] = classify(history[-1, 1], paths[..., 2])
    return motion[index], codes[index]


def comparisons(x):
    x = checked(x)
    cv = straight_line(x)
    gaps = x[:, -1, 1, None] + (x[:, -1, 2]-x[:, -1, 0])[:, None]*DT*np.arange(1, STEPS[-1]+1)
    cv_codes = classify(x[:, -1, 1], gaps)
    branches, codes = responses(x)
    hold = MODES.index(ResponseMode.HOLD)
    hot = np.eye(len(CLASSES))
    # Equal masses supply a diagnostic point/probability comparator only.
    # The actual planner keeps its full union and assigns no probabilities.
    return dict(constant=(np.repeat(cv[:, None], 3, axis=1), hot[cv_codes]),
                idm=(np.repeat(branches[:, hold:hold+1], 3, axis=1), hot[codes[:, hold]]),
                response=(np.sort(branches, axis=1), hot[codes].mean(axis=1)))
