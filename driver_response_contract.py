"""Current native driver-response observations; private audit traits are excluded.

This contract records an experimental world mechanism. It grants no prediction
qualification or maneuver authority. Actor IDs are the hashed track's native
spawn order, as in the existing complete traffic arrays.
"""
import json
import math

FIELDS = frozenset(("schema", "unityFrameCount", "targetLane", "side", "signalProbe", "lit", "signalAgeS", "actors"))
ACTOR_FIELDS = frozenset(("actorId", "phase", "role", "capable", "baseDesiredMps", "effectiveDesiredMps", "ageS", "offsetMps", "offsetRateMps2", "deltaMps", "delayS", "rateMps2", "jerkMps3", "rangeM", "idmMaxAccelMps2"))


def parse_observation(raw, *, expected_frame, actor_count):
    """Reject missing, stale, malformed or mixed-epoch current observations."""
    if type(expected_frame) is not int or expected_frame < 0 or type(actor_count) is not int or actor_count < 0:
        raise ValueError("Explicit native epoch and actor count required")
    p = json.loads(raw)
    if not isinstance(p, dict) or set(p) != FIELDS:
        raise ValueError("Current public response observation required")
    if type(p["schema"]) is not int or p["schema"] != 1 or type(p["unityFrameCount"]) is not int or p["unityFrameCount"] != expected_frame:
        raise ValueError("Response observation schema/body epoch mismatch")
    if type(p["targetLane"]) is not int or p["targetLane"] < -1 or type(p["side"]) is not int or p["side"] not in (-1, 0, 1):
        raise ValueError("Invalid observed indication")
    if type(p["signalProbe"]) is not bool or type(p["lit"]) is not bool:
        raise ValueError("Explicit indication flags required")
    finite = lambda x: type(x) in (int, float) and math.isfinite(x)
    if not finite(p["signalAgeS"]) or p["signalAgeS"] < 0:
        raise ValueError("Invalid indication age")
    if (p["targetLane"] == -1 and (p["side"] != 0 or p["signalAgeS"] != 0 or p["lit"])) or (p["targetLane"] >= 0 and p["side"] == 0):
        raise ValueError("Indication state disagrees")
    if not isinstance(p["actors"], list) or len(p["actors"]) != actor_count:
        raise ValueError("Complete stable response actor identities required")
    for i, a in enumerate(p["actors"]):
        if not isinstance(a, dict) or set(a) != ACTOR_FIELDS or type(a["actorId"]) is not int or a["actorId"] != i:
            raise ValueError("Public actor identity/schema mismatch")
        if type(a["capable"]) is not bool or type(a["phase"]) is not int or a["phase"] not in range(5) or type(a["role"]) is not int or a["role"] not in (-1, 0, 1):
            raise ValueError("Invalid current response state")
        numbers = ACTOR_FIELDS - {"actorId", "phase", "role", "capable"}
        if not all(finite(a[k]) for k in numbers) or any(a[k] < 0 for k in ("baseDesiredMps", "effectiveDesiredMps", "ageS", "deltaMps", "delayS", "rateMps2", "jerkMps3", "rangeM")):
            raise ValueError("Finite current response bounds required")
        if a["capable"] and any(a[k] <= 0 for k in ("deltaMps", "rateMps2", "jerkMps3", "rangeM", "idmMaxAccelMps2")):
            raise ValueError("Positive declared response bounds required")
        if abs(a["offsetMps"]) > a["deltaMps"] + 1e-9 or abs(a["offsetRateMps2"]) > a["rateMps2"] + 1e-9:
            raise ValueError("Current response exceeds its declared bounds")
        if not a["capable"] and any(a[k] != 0 for k in ("phase", "role", "ageS", "offsetMps", "offsetRateMps2")):
            raise ValueError("Disabled actor has active response state")
        # Effective preference is a native float; offset/base are serialized doubles.
        if not math.isclose(a["effectiveDesiredMps"], max(0, a["baseDesiredMps"] + a["offsetMps"]), rel_tol=1e-6, abs_tol=2e-6):
            raise ValueError("Effective preference disagrees with the recorded response")
    return p


def free_road_response_excess_bound(actor):
    """Comparison bound for decreasing preference under the unchanged IDM.

    x=v-v0; at x=vmax*((1+r/a)**.25-1), a*(1-(v/v0)**4)<=-r,
    so x cannot increase through that boundary while dv0/dt>=-r.
    Supported base profiles are constant/monotone startup; vmax=base+delta.
    Native initialization requires r below its emergency braking clamp.
    The original 0.1m/s numerical allowance is retained additively.
    This is a recording invariant, never a forecast error/acceptance policy.
    """
    if not actor["capable"]:
        return 0.1
    vmax=actor["baseDesiredMps"]+actor["deltaMps"]
    return 0.1+vmax*((1+actor["rateMps2"]/actor["idmMaxAccelMps2"])**0.25-1)
