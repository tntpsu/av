"""Conservative preference bounds for a declared conditional response domain."""
import math
from behavior.driver_response_model import native_float
from behavior.response_hypotheses import ResponseDomain


def minimum_preference(domain, before, after, dt):
    if type(domain) is not ResponseDomain:raise ValueError('Explicit response domain required')
    if before['id']!=after['id'] or before['lane']!=after['lane']:
        raise ValueError('Unsupported actor lane/identity change')
    bases=dict(domain.base_preferences)
    if before['id'] not in bases:raise ValueError('Actor outside registered response domain')
    base=native_float(bases[before['id']])
    responding=before['id']==domain.responder_id
    if responding:
        lower=native_float(max(0.,base+native_float(-domain.bounds.delta_mps)))
        upper=native_float(max(0.,base+native_float(domain.bounds.delta_mps)))
    else:lower=upper=base
    if any(not lower<=a['desired_speed_mps']<=upper for a in (before,after)):
        raise ValueError('Preference outside registered response bounds')
    if type(dt) not in (int,float) or not math.isfinite(dt) or not 0<dt<=.2+1e-8:
        raise ValueError('Bounded common prediction interval required')
    if not responding:return lower
    # The qualified law has a bounded derivative, including its return. The
    # distance from any interior point to the nearer endpoint is at most dt/2.
    # Account for binary32 offset conversion and preference addition at both
    # endpoints; do not mix the minimum of a different response mode into this
    # conditional actor's braking preference.
    rounding=math.ldexp(max(abs(base)+domain.bounds.delta_mps,1.),-22)
    if abs(after['desired_speed_mps']-before['desired_speed_mps'])>domain.bounds.rate_mps2*dt+2*rounding:
        raise ValueError('Preference exceeds the registered response rate')
    return max(lower,min(before['desired_speed_mps'],after['desired_speed_mps'])-domain.bounds.rate_mps2*dt/2-rounding)
