"""Truth is joined only here, after estimates are final. Metrics grant no authority."""
from collections import Counter
from dataclasses import dataclass, field
import gzip
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.surround_radar import RIG
from training.surround_sensor import Body, ray
from training.traffic_audit import require

MATCH_M = 2.  # diagnostic center match only
ANCHORS_MS = (2000, 3500, 5500, 7000)


def match(scene, tracks):
    """Maximize matches under the spatial cutoff before minimizing residuals."""
    if not scene or not tracks:
        return {}
    truth = np.array([(b.x, b.y) for b in scene])
    prediction = np.array([t["state"][:2] for t in tracks])
    distances = np.linalg.norm(truth[:, None]-prediction, axis=-1)
    penalty = MATCH_M*(len(scene)+1)
    rows, cols = linear_sum_assignment(np.where(distances <= MATCH_M, distances, penalty))
    return {int(i): tracks[j] for i, j in zip(rows, cols, strict=True) if distances[i, j] <= MATCH_M}


@dataclass
class Counts:
    counts: Counter = field(default_factory=Counter)
    groups: set = field(default_factory=set)
    residuals: list = field(default_factory=list)

    def merge(self, other):
        self.counts.update(other.counts)
        self.groups.update(other.groups)
        self.residuals.extend(other.residuals)

    def result(self):
        counts = dict(self.counts)
        for key in ("identity_switches", "reacquisitions", "unmatched_tracks", "ambiguous_returns",
                    "occluded", "outside", "front_blind_sector", "beyond_front_range", "outside_rear"):
            counts.setdefault(key, 0)
        result = dict(worlds=len(self.groups), counts=counts)
        if self.residuals:
            errors = np.abs(np.asarray(self.residuals))
            result["matched_mae"] = errors.mean(axis=0).tolist()
            result["matched_p95"] = np.quantile(errors, .95, axis=0).tolist()
        return result


def inspect_episode(truth, snapshots):
    scenes = [tuple(Body(**b) for b in row) for row in truth["frames"]]
    require(len(snapshots) == len(scenes)-1, "Missing observations")
    result = Counts()
    result.groups.add(truth["group"])
    c = result.counts
    c["episodes"] += 1
    history, carried, last = {}, {}, {}
    for i, frame in enumerate(snapshots):
        now = frame["now_ms"]
        require(frame["capture_ms"] == i*100 and now in (100*i, 100*i+100)
                and now not in history and frame["free_space"] == "unknown"
                and frame["command_authority"] is False, "Invalid time or authority")
        scene = scenes[now//100]
        seen = set()
        # Both arms sample the same visibility at exposure. Match returned
        # positions to the later decision time, including communication lag.
        for j, body in enumerate(scenes[i]):
            reasons = {s: ray(s, body, scenes[i])[0] for s in RIG}
            if "visible" in reasons.values():
                seen.add(j)
            elif "blocked" in reasons.values():
                c["occluded"] += 1
            else:
                c["outside"] += 1
                if body.x > 0:
                    c["beyond_front_range" if reasons["front"] == "range" else "front_blind_sector"] += 1
                else:
                    c["outside_rear"] += 1
        tracks = [t for t in frame["tracks"] if t["status"] != "tentative"]
        require(len({t["track_id"] for t in tracks}) == len(tracks), "Duplicate track ID")
        found = match(scene, tracks)
        c["frames"] += 1
        c["bodies"] += len(scene)
        c["visible"] += len(seen)
        c["matched"] += len(found)
        c["visible_matched"] += len(seen.intersection(found))
        c["unmatched_tracks"] += len(tracks)-len(found)
        c["tentative"] += len(frame["tracks"])-len(tracks)
        c["ambiguous_returns"] += frame["ambiguous_returns"]
        c["coasting"] += sum(t["status"] == "coasting" for t in tracks)
        history[now] = {}
        carried[now] = {j: t["track_id"] for j, t in found.items()}
        for j, t in found.items():
            if j in last:
                stamp, identity = last[j]
                if stamp != now-100:
                    c["reacquisitions"] += 1
                elif t["track_id"] != identity:
                    c["identity_switches"] += 1
            last[j] = now, t["track_id"]
            b = scene[j]
            err = np.subtract(t["state"], [b.x, b.y, b.vx, b.vy])
            cov = np.asarray(t["covariance"])
            require(np.isfinite(cov).all() and np.allclose(cov, cov.T)
                    and np.linalg.eigvalsh(cov).min() >= -1e-10, "Invalid uncertainty")
            c["within_2sigma_x"] += int(abs(err[0]) <= 2*np.sqrt(cov[0, 0]))
            result.residuals.append(err)
            if t["status"] == "observed":
                history[now][j] = t["track_id"]
                c["visible_observed"] += int(j in seen)
        if len(scene) == 3 and now in ANCHORS_MS:
            # Optimistic diagnostic using evaluator matches. No truth-built
            # histories are emitted for training or inference.
            c["anchors"] += 1
            if now == 2000:
                c["startup_anchors"] += 1
            for source, suffix in ((history, ""), (carried, "_including_coast")):
                complete = []
                for j in range(3):
                    ids = {source.get(k, {}).get(j) for k in range(now-2000, now+1, 100)}
                    complete.append(None not in ids and len(ids) == 1)
                c["target_history"+suffix] += int(complete[0])
                c["triple_history"+suffix] += int(all(complete))
    return result


def evaluate(truth_file, states_file):
    groups = {}
    total = Counts()
    with gzip.open(truth_file, "rb") as a, gzip.open(states_file, "rb") as b:
        for truth, estimates in zip(a, b, strict=True):
            label = json.loads(truth)
            run = inspect_episode(label, json.loads(estimates))
            groups.setdefault(label["family"], Counts()).merge(run)
            if run.counts["anchors"]:
                total.merge(run)
    require(total.counts["anchors"] == 4*total.counts["episodes"] > 0, "Incomplete anchor set")
    return dict(dynamic=total.result(), families={k: x.result() for k, x in groups.items()},
                match_limit_m=MATCH_M, motion=["x_m", "y_m", "vx_mps", "vy_mps"],
                qualification_credit=False, command_authority=False)
