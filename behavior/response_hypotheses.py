"""Causal conditional response states and private coupled forecast branches.

All three modes remain possible. Pruning requires separate error qualification;
this development implementation never prunes on native intent or future data.
"""
from copy import deepcopy
from dataclasses import dataclass, replace
import math

from behavior.driver_response_model import DriverResponse, ResponseBounds, ResponseMode, finite
from behavior.response_observation import ResponseObservation, ActiveResponseContinuation
from behavior.response_policy import ORIGINAL_POLICY

MODES = (ResponseMode.OPEN, ResponseMode.HOLD, ResponseMode.CLOSE)


@dataclass(frozen=True)
class ResponseDomain:
    responder_id: str
    base_preferences: tuple[tuple[str, float], ...]
    bounds: ResponseBounds
    activation_relative_bound_m: float
    maximum_source_gap_s: float
    maximum_own_speed_mps: float = 13.
    maximum_actor_speed_mps: float = 15.1

    def __post_init__(self):
        if not isinstance(self.responder_id, str) or not self.responder_id or type(self.base_preferences) is not tuple:
            raise ValueError('Explicit potential responder and immutable simulation priors required')
        ids = []
        for item in self.base_preferences:
            if type(item) is not tuple or len(item) != 2 or not isinstance(item[0], str) or not item[0] or not finite(item[1]) or item[1] <= 0:
                raise ValueError('Explicit positive static base-speed priors required')
            ids.append(item[0])
        if len(set(ids)) != len(ids) or self.responder_id not in ids or type(self.bounds) is not ResponseBounds:
            raise ValueError('Complete unique response model domain required')
        if not finite(self.activation_relative_bound_m) or self.activation_relative_bound_m < 0 or not finite(self.maximum_source_gap_s) or not 0 < self.maximum_source_gap_s <= .2:
            raise ValueError('Existing source position/gap bounds required')
        if not finite(self.maximum_own_speed_mps) or not finite(self.maximum_actor_speed_mps) or min(self.maximum_own_speed_mps,self.maximum_actor_speed_mps)<=0:
            raise ValueError('Declared supported speed domain required')


@dataclass(frozen=True)
class ResponseSeed:
    source_time_s: float
    source_unity_frame: int
    domain: ResponseDomain
    mode: ResponseMode
    response: DriverResponse
    target_lane: int
    signal_origin: str


def _relative_station_interval(gap0, gap1, before_s, after_s, domain):
    """Enclose the gap at an already observed event, from both body receipts.

    Same-direction motion gives -own_max <= gap_rate <= actor_max. Each
    endpoint therefore supplies a necessary interval at the event epoch.
    Their intersection uses no acceleration, intent or constant-speed prior.
    The later receipt is already available to the current history update;
    nothing after that receipt is consulted. Round every bound outwards.
    """
    if not all(finite(v) for v in (gap0, gap1, before_s, after_s)) or min(before_s, after_s) < 0:
        raise ValueError('Causal finite response event interval required')
    down = lambda v: math.nextafter(v, -math.inf)
    up = lambda v: math.nextafter(v, math.inf)
    before, after = up(before_s), up(after_s)
    bound = domain.activation_relative_bound_m
    own, actor = domain.maximum_own_speed_mps, domain.maximum_actor_speed_mps
    lower = max(down(down(down(gap0)-bound)-up(own*before)),
                down(down(down(gap1)-bound)-up(actor*after)))
    upper = min(up(up(up(gap0)+bound)+up(actor*before)),
                up(up(up(gap1)+bound)+up(own*after)))
    if not all(math.isfinite(v) for v in (lower, upper)) or lower > upper:
        raise ValueError('Observed response geometry has no admissible relative motion')
    return lower, upper


class ResponseHistory:
    """Latent phase reconstructed from past actual own indication events only.

    An ambiguous activation geometry or missing history is unsupported, never a
    favorable inferred role. A new history must observe inactivity first.
    """
    def __init__(self, domain):
        if type(domain) is not ResponseDomain:
            raise ValueError('Registered simulation response domain required')
        self.domain = domain
        self.last = None
        self.fixed_dt_s = None
        self.responses = {mode: DriverResponse(mode, domain.bounds) for mode in MODES}
        self.unavailable_reason = None
        self.active_target = -1
        self.same_body_station_interval = None

    def _reject(self, reason):
        self.unavailable_reason = reason
        raise ValueError(reason)

    def update(self, observation):
        if type(observation) is not ResponseObservation:
            self._reject('Explicit current response decision observation required')
        expected = tuple(k for k, _ in self.domain.base_preferences)
        if tuple(a.id for a in observation.actors) != expected:
            self._reject('Response actor registry changed')
        if self.unavailable_reason is not None:
            raise ValueError(self.unavailable_reason)
        old = self.last
        if observation.own_speed_mps>self.domain.maximum_own_speed_mps or any(a.speed_mps>self.domain.maximum_actor_speed_mps for a in observation.actors):
            self._reject('Response source exceeds its registered speed domain')
        if old is None:
            if observation.indication.target_lane >= 0 or observation.indication.last_event_seq!=0:
                self._reject('History must precede the actual indication episode')
            self.last = observation
            b=ORIGINAL_POLICY['own_station_m']
            self.same_body_station_interval=(observation.own_station_m-b,observation.own_station_m+b)
            self.fixed_dt_s = observation.fixed_dt_s
            return
        if observation.fixed_dt_s != self.fixed_dt_s:
            self._reject('Native fixed step changed within response history')
        if type(old) is ActiveResponseContinuation:
            if (observation.lane_count != old.lane_count or
                    tuple(a.lane for a in observation.actors) != tuple(a.lane for a in old.actors)):
                self._reject('Response actor registry changed')
            if observation.time_s == old.time_s:
                self._continue_active(observation)
                return
        dt = observation.time_s - old.time_s
        if dt < 0 or observation.unity_frame < old.unity_frame:
            self._reject('Out-of-order response source history')
        if dt == 0:
            # A new image may refine the assisted station for the same native
            # body sample. It is an estimate revision, not elapsed physics.
            # Render-frame metadata may advance without another fixed step;
            # every native kinematic and causal indication field must agree.
            indication=replace(observation.indication,unity_frame=old.indication.unity_frame)
            native=replace(observation,own_station_m=old.own_station_m,
                           unity_frame=old.unity_frame,indication=indication)
            b=ORIGINAL_POLICY['own_station_m']
            lower=max(self.same_body_station_interval[0],observation.own_station_m-b)
            upper=min(self.same_body_station_interval[1],observation.own_station_m+b)
            if native!=old or lower>upper:
                self._reject('Contradictory response state at one body epoch')
            self.same_body_station_interval=(lower,upper)
            self.last=observation
            return
        if dt > self.domain.maximum_source_gap_s:
            self._reject('Response source history gap exceeded')
        before, now = old.indication, observation.indication
        if now.origin != before.origin:
            self._reject('Indication origin changed within an episode')
        if now.last_event_seq<before.last_event_seq or now.dropped_before_seq>before.last_event_seq:
            self._reject('Missing actual indication transition history')
        cursor=old.time_s
        for event in now.events:
            if event.seq<=before.last_event_seq:continue
            if not cursor<=event.time_s<=observation.time_s:
                self._reject('Missing actual indication transition history')
            self._advance(old,observation,cursor,event.time_s)
            self.active_target=event.target_lane
            self._observe(old,observation,event.time_s)
            cursor=event.time_s
        self._advance(old,observation,cursor,observation.time_s)
        if self.active_target!=now.target_lane:
            self._reject('Current indication lacks its observed transition')
        self.last = observation
        b=ORIGINAL_POLICY['own_station_m']
        self.same_body_station_interval=(observation.own_station_m-b,observation.own_station_m+b)

    def continue_active(self, observation):
        """Advance witnessed response timers; never infer a lane or activation."""
        if type(observation) is not ActiveResponseContinuation:
            self._reject('Explicit active continuation receipt required')
        self._continue_active(observation)

    def _continue_active(self, observation):
        if self.unavailable_reason is not None:
            raise ValueError(self.unavailable_reason)
        old = self.last
        if type(old) not in (ResponseObservation, ActiveResponseContinuation):
            self._reject('A fully observed active episode must precede continuation')
        if (tuple(a.id for a in observation.actors) != tuple(k for k, _ in self.domain.base_preferences) or
                tuple(a.lane for a in observation.actors) != tuple(a.lane for a in old.actors) or
                observation.lane_count != old.lane_count):
            self._reject('Response actor registry changed')
        if (observation.own_speed_mps > self.domain.maximum_own_speed_mps or
                any(a.speed_mps > self.domain.maximum_actor_speed_mps for a in observation.actors)):
            self._reject('Response source exceeds its registered speed domain')
        if observation.fixed_dt_s != self.fixed_dt_s:
            self._reject('Native fixed step changed within response history')
        dt = observation.time_s - old.time_s
        if dt < 0 or observation.unity_frame < old.unity_frame:
            self._reject('Out-of-order response source history')
        if dt > self.domain.maximum_source_gap_s:
            self._reject('Response source history gap exceeded')
        before, now = old.indication, observation.indication
        subject = next(a for a in observation.actors if a.id == self.domain.responder_id)
        if (before.origin != 'accepted_command' or now.origin != before.origin or
                self.active_target < 0 or now.target_lane != self.active_target or
                now.target_lane != before.target_lane or now.target_lane != subject.lane or
                now.side != before.side or now.episode_start_s != before.episode_start_s or
                now.change_time_s != before.change_time_s or now.last_event_seq != before.last_event_seq or
                now.dropped_before_seq != before.dropped_before_seq or now.events != before.events or
                now.trace_session != before.trace_session or now.trace_seq < before.trace_seq or
                set(self.responses) != set(MODES) or len({s.role for s in self.responses.values()}) != 1 or
                not all(s.mode == mode and s.bounds == self.domain.bounds and s.episode and
                    not s.release_requested and s.phase in (1, 2, 3) and s.role in (-1, 1)
                    for mode, s in self.responses.items())):
            self._reject('Fresh camera observation required for unobserved indication or activation')
        b = ORIGINAL_POLICY['own_station_m']
        interval = (observation.own_station_m-b, observation.own_station_m+b)
        if dt == 0:
            indication = replace(now, unity_frame=before.unity_frame)
            if (observation.own_speed_mps != old.own_speed_mps or observation.actors != old.actors or
                    indication != before):
                self._reject('Contradictory response state at one body epoch')
            interval = (max(self.same_body_station_interval[0], interval[0]),
                        min(self.same_body_station_interval[1], interval[1]))
            if interval[0] > interval[1]:
                self._reject('Contradictory response state at one body epoch')
        else:
            # DriverResponse.observe returns before reading geometry for an
            # already latched episode with the same accepted target. Its only
            # write is release_requested=False, required above. Thus these are
            # the exact original fixed-step timers, without a fabricated lane.
            base = dict(self.domain.base_preferences)[self.domain.responder_id]
            steps = max(1, math.ceil(dt / self.fixed_dt_s))
            for _ in range(steps):
                for state in self.responses.values():
                    state.step(base, dt / steps)
        self.last = observation
        self.same_body_station_interval = interval

    def _observe(self,old,new,time_s):
        previous=next(a for a in old.actors if a.id==self.domain.responder_id)
        current=next(a for a in new.actors if a.id==self.domain.responder_id)
        gap0=previous.station_m-old.own_station_m;gap1=current.station_m-new.own_station_m
        dt=new.time_s-old.time_s
        fraction=(time_s-old.time_s)/dt
        gap=gap0+fraction*(gap1-gap0)
        physical=getattr(old,'physical_lane',None)
        adjacent=None if physical is None else abs(current.lane-physical)==1
        for state in self.responses.values():
            possible_activation=self.active_target==current.lane and not state.episode and state.phase!=4
            if possible_activation and adjacent is None:
                self._reject('Observed camera geometry required for activation after continuation')
            if possible_activation and adjacent:
                try:
                    lower,upper=_relative_station_interval(gap0,gap1,
                        time_s-old.time_s,new.time_s-time_s,self.domain)
                except ValueError as error:
                    self._reject(str(error))
                outside=lower>self.domain.bounds.range_m or upper < -self.domain.bounds.range_m
                inside=(lower>0 or upper<0) and max(abs(lower),abs(upper))<=self.domain.bounds.range_m
                if not outside and (not inside or old.physical_lane!=new.physical_lane):
                    self._reject('Activation role or range is unresolved by observed history')
                # Every admissible gap has the same role/range classification.
                # DriverResponse reads only that classification on activation;
                # do not treat a quantised endpoint interpolation as truth.
                observed_gap=lower/2+upper/2
            else:
                observed_gap=gap
            if adjacent is None:
                try:state.observe_without_geometry(self.active_target>=0,self.active_target,current.lane)
                except ValueError as error:self._reject(str(error))
            else:state.observe(self.active_target>=0,self.active_target,current.lane,adjacent,observed_gap)

    def _advance(self, old,new,start,end):
        dt=end-start
        if dt <= 0:
            return
        base = dict(self.domain.base_preferences)[self.domain.responder_id]
        steps = max(1, math.ceil(dt / self.fixed_dt_s))
        for i in range(steps):
            self._observe(old,new,start+i*dt/steps)
            for state in self.responses.values():
                state.step(base, dt / steps)

    def freeze(self):
        if self.last is None or self.unavailable_reason is not None:
            raise ValueError('Complete causal response history required')
        if type(self.last) is not ResponseObservation:
            raise ValueError('A fresh qualified camera observation must precede forecasting')
        o = self.last
        return tuple(ResponseSeed(o.time_s, o.unity_frame, self.domain, mode,
                     deepcopy(self.responses[mode]), o.indication.target_lane,
                     o.indication.origin) for mode in MODES)


class ConditionalDriver:
    """One branch's privately owned preference law, with unchanged IDM motion."""
    def __init__(self, seed, *, signal_policy, signal_program=None):
        if type(seed) is not ResponseSeed or seed.mode not in MODES or seed.response.mode != seed.mode:
            raise ValueError('Source-bound conditional response seed required')
        if signal_policy not in ('probe_physical_lane', 'path_completion', 'cancel_at_source', 'keep_signal_program'):
            raise ValueError('Explicit future own-indication policy required')
        if seed.signal_origin not in ('native_probe', 'accepted_command') or (seed.signal_origin == 'native_probe') != (signal_policy == 'probe_physical_lane'):
            raise ValueError('Future indication policy differs from its actual source')
        r = seed.response
        if r.bounds != seed.domain.bounds or type(r.phase) is not int or r.phase not in range(5) or type(r.role) is not int or r.role not in (-1, 0, 1):
            raise ValueError('Invalid conditional response state')
        if not all(finite(v) for v in (r.age_s,r.offset_mps,r.offset_rate_mps2,r.from_offset,r.target_offset,r.duration_s)) or r.age_s < 0 or r.duration_s < 0:
            raise ValueError('Finite causal response state required')
        if max(abs(r.offset_mps),abs(r.from_offset),abs(r.target_offset)) > r.bounds.delta_mps or abs(r.offset_rate_mps2) > r.bounds.rate_mps2:
            raise ValueError('Conditional response exceeds its registered bounds')
        from behavior.signal_program import KeepSignalProgram,DepartureSignalProgram
        if (signal_policy=='keep_signal_program') != (type(signal_program) in (KeepSignalProgram,DepartureSignalProgram)):
            raise ValueError('Explicit own signal program required only for signal-only forecasts')
        self.seed = deepcopy(seed)
        self.policy = signal_policy
        self.program = signal_program
        self.elapsed_s = 0.

    def bind(self, observation):
        if observation.time_s != self.seed.source_time_s:
            raise ValueError('Response seed and motion body epoch differ')
        if tuple(a.id for a in observation.actors) != tuple(k for k, _ in self.seed.domain.base_preferences):
            raise ValueError('Response and motion actor registries differ')
        if self.program is not None and (observation.origin_lane!=observation.target_lane
            or observation.origin_lane!=self.program.physical_lane or observation.lane_count!=self.program.lane_count):
            raise ValueError('Signal-only forecast cannot introduce a lane change')
        return self._preferences(observation.actors)

    def for_recovery(self):
        """A private fallback cancels intent immediately at its source epoch."""
        return ConditionalDriver(self.seed, signal_policy='cancel_at_source')

    def _preferences(self, actors):
        bases = dict(self.seed.domain.base_preferences)
        return tuple(replace(a, desired_speed_mps=(self.seed.response.preference(bases[a.id])
            if a.id == self.seed.domain.responder_id else bases[a.id])) for a in actors)

    def advance(self, actors, own_station, offset, observation, dt):
        physical = max(0, min(observation.lane_count - 1,
            round(offset / observation.lane_width_m + (observation.lane_count - 1) / 2)))
        target = self.seed.target_lane
        if self.policy == 'cancel_at_source' or (self.policy == 'probe_physical_lane' and physical == target) or (
            self.policy == 'path_completion' and observation.path.finished(own_station)
        ):
            target = -1
        subject = next(a for a in actors if a.id == self.seed.domain.responder_id)
        state = self.seed.response
        start=self.seed.source_time_s+self.elapsed_s
        intervals=((target,dt),) if self.program is None else self.program.intervals(start,start+dt)
        for target,duration in intervals:
            state.observe(target >= 0, target, subject.lane, abs(subject.lane - physical) == 1,
                          subject.station_m - own_station)
            state.step(dict(self.seed.domain.base_preferences)[subject.id], duration)
        self.elapsed_s+=dt
        return self._preferences(actors)


def forecast_all_modes(observation, seeds, *, owners, signal_policy, horizon_s=None, signal_program=None):
    """Keep all hypotheses. Output is diagnostic and has no command authority."""
    from behavior.coordinated_prediction import rollout
    if type(seeds) is not tuple or any(type(s) is not ResponseSeed for s in seeds) or tuple(s.mode for s in seeds) != MODES:
        raise ValueError('Complete opening/holding/closing hypothesis set required')
    if any(s.source_time_s != seeds[0].source_time_s or s.source_unity_frame != seeds[0].source_unity_frame
           or s.domain != seeds[0].domain or s.target_lane != seeds[0].target_lane or s.signal_origin != seeds[0].signal_origin for s in seeds):
        raise ValueError('Mixed response branch source')
    forecasts = {}
    for seed in seeds:
        forecast = rollout(observation, **owners, horizon_s=horizon_s,
                           driver_response=ConditionalDriver(seed, signal_policy=signal_policy,signal_program=signal_program))
        forecasts[seed.mode.name.lower()] = forecast
    return dict(schema_version='conditional_driver_response_forecast_v1',source_time_s=observation.time_s,
        source_unity_frame=seeds[0].source_unity_frame,command_authority=False,
        qualified_for_admission=False,pruned_modes=[],forecasts=forecasts)


def assess_all_modes(forecasts, assessor):
    """An unfavorable or missing branch blocks the aggregate conditional pass."""
    expected = {m.name.lower() for m in MODES}
    if set(forecasts) != expected:
        raise ValueError('All conditional response branches must be assessed')
    results = {name: assessor(value) for name, value in forecasts.items()}
    passed = all(isinstance(v, dict) and v.get('result') == 'conditional_pass' for v in results.values())
    return dict(result='conditional_pass' if passed else 'blocked',branches=results,
                command_authority=False,qualified_for_admission=False)
