"""Current-kinematics response forecasts; unqualified traffic cannot depart."""
from dataclasses import asdict,replace
from copy import deepcopy
import math
import time

from av_stack.exit_coordination import ExitCoordinationRuntime
from av_stack.lane_change_reference import LaneChangePath,TwoPhaseReturnPath
from av_stack.lane_model import lane_center_offset
from behavior.coordinated_prediction import MotionInput,SpeedOwners,FirstControl
from behavior.exit_yield import YieldActor,YieldObservation,ExitYieldPlanner
from behavior.response_observation import decode_observation, decode_active_continuation, ScalarStationReceipt
from behavior.response_hypotheses import ResponseHistory,forecast_all_modes
from behavior.response_policy import ORIGINAL_POLICY
from behavior.lane_change import CoordinatedTiming,change_duration_s,mobil_terms,LaneTraffic
from response_prediction_contract import config,load_domain
from behavior.return_support import capture_source as capture_return_source, assess_source as assess_return_source
from behavior.route_intent import adjacent_preparation_lane


def _follower_preference(seeds, observed, actor, gap, base, idm):
    """Bound the current IDM input without selecting a future response mode.

    A low target paired with sustained fast motion can predict emergency
    braking even on an empty road. Only use the base prior when a settled
    target at or below base could not have produced the measured speed.
    """
    from av_stack.departure_experiment import idm_speed_ceiling

    lower = min(s.response.preference(base) for s in seeds)
    domain = seeds[0].domain
    dt = observed.fixed_dt_s
    # Preserve the worst case for closing, uncertain or reachable followers.
    # gap already deducts the vehicle dimensions and position uncertainty.
    if not (lower < base and 0 < dt <= domain.maximum_source_gap_s
            and actor.lane == observed.indication.target_lane
            and observed.own_speed_mps - ORIGINAL_POLICY['own_speed_mps'] >
                actor.speed_mps + ORIGINAL_POLICY['actor_speed_mps']
            and gap > domain.maximum_actor_speed_mps * ORIGINAL_POLICY['horizon_s']
            and all(s.response.episode and s.response.role == -1
                    and not s.response.release_requested and s.response.phase == 3
                    for s in seeds)):
        return lower

    # Constant-base, same-direction IDM is checked by ResponseYieldRuntime.
    # Subtract a whole observation interval at the settling boundary.
    settled = min(s.response.age_s - s.response.bounds.delay_s - s.response.duration_s
                  for s in seeds) - domain.maximum_source_gap_s
    a, b = idm.max_accel_mps2, idm.comfortable_decel_mps2
    speed = actor.speed_mps - ORIGINAL_POLICY['actor_speed_mps']
    ceiling = idm_speed_ceiling(base, domain.bounds.delta_mps, a, dt)
    if not (settled > 0 and idm_speed_ceiling(base, 0., a, dt) < speed <= ceiling):
        return lower

    # At or below base one Euler step cannot reach speed. Above base
    # acceleration is nonpositive. Thus *every* preceding settled step would
    # have to start at least this fast. Even without a leader, IDM decelerates
    # by at least a*(v/base-1), using x^4-1 >= x-1 and the native brake clamp.
    # Allow binary32 speed rounding on every step, including the last.
    rounding = math.ldexp(max(ceiling, 1.), -22) / dt
    decel = min(4*b, a*(speed/base - 1.)) - rounding
    if decel > 0 and speed + decel * settled > ceiling:
        return base
    return lower


class SelectiveSlowingStudy:
    """Optional, short, lowering-only speed experiment in a monitored development world.

    No traffic scripts, private response state or predicted clearances enter the
    speed decision. The existing native and Python departure owners stay intact.
    """
    def __init__(self, declaration, route, runtime):
        dep = runtime.departure_experiment
        if (dep is None or runtime.activation_experiment is None or runtime.return_experiment is not None
                or runtime.preparation_experiment is not None or runtime.signal_experiment is not None
                or runtime.settings['mode'] != 'shadow' or route.cfg['requested'] is not False
                or route.cfg['yield_behind'] is not False or route.cfg['coordination_mode'] != 'off'
                or dep.value['partition'] != 'development' or dep.value['horizon_s'] != 12.
                or dep.value['maximum_own_speed_mps'] != 13. or route.track['speed_limit'] != 6.5
                or route.track['segments'] != [{'type':'straight','length':8000.}]
                or len(dep.value['actor_lanes']) != 24 or (dep.value['origin_lane'],dep.value['target_lane']) != (1,2)
                or declaration != dict(policy='development_slow_opening_v1',case_id=dep.value['case_id'],
                                       track_sha256=route.track_sha256)):
            raise ValueError('Selective lowering needs the exact registered development departure')
        self.dep = dep
        self.start = None
        self.previous = None

    def clear(self):
        self.previous = self.start = None

    def proposal(self, o, normal, coverage, active, road, changing, packet):
        t = o.time_s
        def idle(reason):
            self.clear()
            return dict(state='idle', reason=reason, cap_mps=None, speed_constraint_only=True,
                        lane_change_authority=False, experiment_owner='development_slow_opening_v1')
        v = self.dep.value
        if not v['start_time_s'] <= t <= v['end_time_s']:
            return idle('outside_speed_window')
        if (not road or not active or changing or self.dep.committed or self.dep.completed
                or packet['committed'] or packet['completed'] or o.physical_lane!=1
                or o.indication.target_lane!=2 or o.indication.origin!='accepted_command'
                or not all(coverage.get(k) is True for k in ('fresh','front','rear','side'))
                or coverage.get('observed_time_s')!=t or not 6.<=o.own_speed_mps<=13.
                or not math.isfinite(normal) or normal<6.25 or normal>6.51):
            return idle('outside_speed_scope')
        if (tuple(a.lane for a in o.actors)!=tuple(v['actor_lanes'])
                or any(a.id!='traffic/'+str(i) or not 0<=a.speed_mps<=v['actor_speed_upper_mps'][i]
                       or not math.isfinite(a.station_m) for i,a in enumerate(o.actors))):
            return idle('invalid_registry')
        # This pilot deliberately excludes any rear approach, even in the origin
        # lane. Do not infer a rear gap from a forward camera or a missing row.
        if any(a.station_m-o.own_station_m<=v['own_station_error_m']+v['actor_station_error_m'] for a in o.actors):
            return idle('rear_or_alongside')
        lead=min((a for a in o.actors if a.lane==2),key=lambda a:a.station_m)
        if not 6.5 < lead.speed_mps < 8.:
            return idle('leader_no_longer_pulling_away' if lead.speed_mps<=6.5 else 'gap_opens_quickly')
        if packet['new_departure_allowed'] and self.start is None:
            return idle('already_clear')
        if self.previous is not None and not 0<=t-self.previous<=.2:
            return idle('interrupted_source')
        if self.start is None:self.start=t
        self.previous=t
        u=min(1.,(t-self.start)/5.)
        cap=6.5-.25*u**3*(10.-15.*u+6.*u**2)
        return dict(state='lowering',reason='slow_opening',cap_mps=min(normal,cap),
                    cap_accel_mps2=-.25*30*u*u*(1-u)**2/5., speed_constraint_only=True,
                    lane_change_authority=False,experiment_owner='development_slow_opening_v1',
                    lead_id=lead.id,lead_speed_mps=lead.speed_mps,
                    center_distance_m=lead.station_m-o.own_station_m,normal_target_mps=normal)


class ResponseYieldRuntime:
    """Gap search uses observed kinematics; private response traits stay excluded."""
    def __init__(self,route):
        self.route=route;settings=config(route.cfg.get('response_prediction'))
        self.domain,self.lanes=load_domain(settings)
        actors=[a for a in route.track.get('traffic_actors',[]) if a.get('enabled',True)]
        if route.track.get('lead_vehicle',{}).get('enabled',False):actors.insert(0,route.track['lead_vehicle'])
        if len(actors)!=len(self.lanes):raise ValueError('Complete registered response traffic required')
        for (identity,base),lane,actor in zip(self.domain.base_preferences,self.lanes,actors):
            profile=actor.get('speed_profile',{})
            # Domain admission only. No mode, future timing, current native
            # preference or response phase enters a forecast or a decision.
            if actor.get('reaction')!='idm' or actor.get('travel_direction','same')!='same' or actor.get('lane')!=lane or profile.get('type','constant')!='constant' or profile.get('speed_mps',20.)!=base:
                raise ValueError('Response model requires declared constant-base same-direction IDM traffic')
            expected=route.lane_cfg.idm
            for key,default,value in [('idm_time_headway_s',1.5,expected.time_headway_s),('idm_min_gap_m',2.,expected.min_gap_m),('idm_max_accel_mps2',2.,expected.max_accel_mps2),('idm_comfortable_decel_mps2',3.,expected.comfortable_decel_mps2)]:
                if actor.get(key,default)!=value:raise ValueError('Unsupported fixed IDM traits')
        lon=route.config['control']['longitudinal']
        self.planner=ExitYieldPlanner(route.lane_cfg,reference_accel_mps2=lon['speed_loop_max_mps2'],reference_jerk_mps3=lon['max_jerk'],max_epoch_gap_s=route.settings.max_unobserved_s)
        self.control_enabled=settings['mode']=='enabled' and route.cfg['yield_behind']
        self.preparation_experiment=None;self.preparation_context=None
        self.slowing_study=None
        self.current_observation=None;self.decision_observation=None;self.lane_step=None
        self.last=dict(state='idle',reason='initial',cap_mps=None);self.unsupported_model_lanes=set()

    @property
    def speed_control_active(self):
        return self.control_enabled or self.preparation_experiment is not None

    def unavailable(self,reason):
        if getattr(self,'slowing_study',None) is not None:self.slowing_study.clear()
        self.current_observation=self.decision_observation=None;self.preparation_context=None;self.lane_step=None;self.planner.reset()
        self.last=dict(state='unavailable',reason=str(reason),cap_mps=None,speed_constraint_only=True,lane_change_authority=False)
        return self.last

    def step(self,owner,raw,normal_target,free_flow):
        r=self.route
        try:
            o=decode_observation(raw,owner._camera_lane_snapshot,actor_lanes=self.lanes,lane_count=owner._lane_model.lane_count,
                allow_probe=config(r.cfg['response_prediction'])['mode']=='shadow')
            history=r.coordination_runtime.response_history
            try:history.update(o)
            except ValueError:
                # Causal history remains latched unavailable for prediction and
                # admission. The bounded development speed owner uses current
                # source kinematics, not a response hypothesis or private phase.
                if self.preparation_experiment is None:raise
            if (o.own_speed_mps>self.domain.maximum_own_speed_mps
                or any(a.speed_mps>self.domain.maximum_actor_speed_mps for a in o.actors)):
                return self.unavailable('Response source exceeds its registered speed domain')
            self.decision_observation=o
            row=r._route_row(owner,raw);r.last_intent=row
            if not row.get('source_available'):return self.unavailable('camera_or_route_unavailable')
            actors=tuple(YieldActor(a.id,a.lane,a.station_m,a.speed_mps,base,True) for a,(_,base) in zip(o.actors,self.domain.base_preferences))
            preparation=row.get('preparation') or {};distance=preparation.get('lane_sequence_distance_m')
            decision=getattr(owner,'_lane_change_decision',None);state=getattr(decision,'state','')
            path=getattr(decision,'path',None)
            if state=='changing':
                if path is None:return self.unavailable('active_preparation_path_unavailable')
                target=path.to_lane;step=(path.from_lane,path.to_lane)
            else:
                target=adjacent_preparation_lane(o.physical_lane,r.required_lane,o.lane_count)
                step=(o.physical_lane,target)
            if self.lane_step is not None and self.lane_step!=step:
                # A completed hop gets a fresh gap search in the next lane.
                # Keep the active hop's pair/cap when the body crosses its divider.
                self.planner.reset()
            self.lane_step=step
            self.current_observation=YieldObservation(o.time_s,o.own_station_m,o.own_speed_mps,float(free_flow),o.physical_lane,target,
                r.connection.decision_station_m-o.own_station_m,float(distance or 0.),actors,
                1.+3*math.sqrt(float(owner._camera_lane_snapshot['covariance'][0][0])),requested=bool(row.get('requested')),
                supported=bool(owner._lane_model.lane_change_permitted),changing=state=='changing',desired_speed_schema=0,
                finished=bool(r.committed or r.missed or r.aborted or state=='abort'
                    or o.physical_lane==r.required_lane and state!='changing'))
            if self.preparation_experiment is not None:
                experiment=self.preparation_experiment
                self.preparation_context=experiment.context(r.coordination_runtime,owner,self.current_observation)
                self.current_observation=self.preparation_context.apply(replace(self.current_observation,requested=True,
                    supported=experiment.source_valid(r.coordination_runtime,owner)))
                self.last=self.planner.step(experiment.window.apply(self.current_observation),normal_target)
                self.last.update(experiment_owner='signal_and_lowering_only_development',
                    preparation_experiment_sha256=experiment.sha256,preparation_window=asdict(experiment.window),
                    response_history_available=history.unavailable_reason is None,
                    response_history_reason=history.unavailable_reason)
            elif self.slowing_study is not None:
                runtime=r.coordination_runtime
                activation=runtime.activation_experiment
                packet=self.slowing_study.dep.packet(runtime,owner,raw)
                self.last=self.slowing_study.proposal(o,float(normal_target),row.get('traffic') or {},
                    activation.activated and not activation.ended and not activation.failed,
                    self.current_observation.supported,state not in ('keep','prepare'),packet)
            elif not self.control_enabled:
                self.last=dict(state='idle',reason='response_model_observation_only',cap_mps=None,speed_constraint_only=True,lane_change_authority=False)
            else:self.last=self.planner.step(self.current_observation,normal_target)
            self.last.update(exit_goal_lane=r.required_lane,preparation_target_lane=target)
            return self.last
        except (ValueError,KeyError,TypeError,IndexError) as error:return self.unavailable(error)


class ResponseCoordinationRuntime(ExitCoordinationRuntime):
    """The original staging/worker interface with a complete response union."""
    def __init__(self,route):
        from behavior.coordination_evidence import model_config,model_identity,digest
        self.route=route;self.settings=config(route.cfg['response_prediction'])
        self.domain=route.yield_runtime.domain;self.response_history=ResponseHistory(self.domain)
        self.history_capture=dict(receipts=0,accepted=0,unique_body_epochs=0,last_source_time_s=None,last_source_unity_frame=None,last_error=None)
        self.history=[];self.last_sample=-math.inf;self.last_state=None;self.last_signal_sequence=-1
        self.last=self.unavailable('initial_absence');self.worker=self.recovery_worker=self.ready=self.waiting=None
        self.qualification=self.qualification_packet=self.assessment=self.native_qualification=None
        self.has_unqualified_gap_responses=True
        self.model_configuration=deepcopy(model_config(route.config));self.model_identity=model_identity(self.model_configuration)
        from av_stack.signal_experiment import load_experiment
        self.signal_experiment=load_experiment(route,self.settings)
        from av_stack.preparation_experiment import load_experiment as load_preparation
        self.preparation_experiment=load_preparation(route,self.settings)
        from av_stack.departure_experiment import load_experiment as load_departure
        self.departure_experiment=load_departure(route,self.settings)
        from av_stack.activation_experiment import load_experiment as load_activation
        self.activation_experiment=load_activation(route,self.settings,self.departure_experiment)
        from av_stack.return_experiment import load_experiment as load_return
        self.return_experiment=load_return(route,self.settings,self.departure_experiment)
        if 'development_slowing' in route.config['behavior']:
            route.yield_runtime.slowing_study=SelectiveSlowingStudy(
                route.config['behavior']['development_slowing'],route,self)
        if self.preparation_experiment is not None:
            route.yield_runtime.preparation_experiment=self.preparation_experiment
            self.signal_experiment=self.preparation_experiment
        if self.settings['mode']=='enabled':
            from behavior.response_evidence import load_qualification
            self.qualification=load_qualification(self.settings['qualification_path'],route.config,self.domain)
            from pathlib import Path
            self.qualification_packet=Path(self.settings['qualification_path']).read_text()
            import hashlib
            if hashlib.sha256(self.qualification_packet.encode()).hexdigest()!=self.qualification.receipt_sha256:
                raise ValueError('Response qualification changed during initialization')
            import os
            native_path=os.getenv('AV_RESPONSE_QUALIFICATION')
            if (not native_path or Path(native_path).resolve()!=Path(self.settings['qualification_path']).resolve()
                or os.getenv('AV_RESPONSE_QUALIFICATION_SHA256')!=self.settings['qualification_sha256']):
                raise ValueError('Matching native/Python response qualification environment required')
            from behavior.response_native_qualification import NativeQualification
            self.native_qualification=NativeQualification.from_verified_receipt(
                self.qualification_packet.encode(),self.qualification,self.domain,route.yield_runtime.lanes)
            profile=self.native_qualification.operating_profile
            if profile is not None and (os.getenv('AV_RESPONSE_OPERATING_PROFILE')!=profile['name'] or
                    os.getenv('AV_RESPONSE_OPERATING_PROFILE_SHA256')!=digest(profile)):
                raise ValueError('Matching native/Python operating profile environment required')
            from av_stack.coordination_recovery_worker import InitialRecoveryWorker
            self.recovery_worker=InitialRecoveryWorker()

    def observe_active_receipt(self,raw,station_source,*,lane_count):
        """Try scalar-only timers on a sensor-only callback; grant no forecast seed.

        Initial activation, a changed indication or a releasing episode falls
        back to the existing full camera observation. The common history owner
        retains every original source, identity and continuity rejection.
        """
        history=self.response_history;old=history.last
        states=history.responses
        if (old is None or history.unavailable_reason is not None or history.active_target<0 or
                len(states)!=3 or len({s.role for s in states.values()})!=1 or
                not all(s.mode==mode and s.bounds==self.domain.bounds and s.episode and
                    not s.release_requested and s.phase in (1,2,3) and s.role in (-1,1)
                    for mode,s in states.items())):
            return False
        try:
            if (type(station_source) is not ScalarStationReceipt or
                    station_source.source_road_id!=self.route.topology.root_road_id or
                    station_source.uncertainty_model!=self.route.estimator.inner.joint_settings.station_uncertainty_model or
                    station_source.sigma_m!=self.route.estimator.localization_sigma_m):
                return False
            o=decode_active_continuation(raw,station_source,
                actor_lanes=self.route.yield_runtime.lanes,lane_count=lane_count)
            before,current=old.indication,o.indication
            if (current.target_lane!=before.target_lane or current.side!=before.side or
                    current.episode_start_s!=before.episode_start_s or current.change_time_s!=before.change_time_s or
                    current.last_event_seq!=before.last_event_seq or current.dropped_before_seq!=before.dropped_before_seq or
                    current.events!=before.events or current.origin!=before.origin or current.trace_session!=before.trace_session):
                return False
            history.continue_active(o)
        except (ValueError,KeyError,TypeError,IndexError):
            return False
        stats=self.history_capture
        stats['receipts']+=1;stats['accepted']+=1
        stats['unique_body_epochs']+=int(o.time_s>old.time_s)
        stats['active_continuations']=stats.get('active_continuations',0)+1
        stats['sensor_only_active_receipts']=stats.get('sensor_only_active_receipts',0)+1
        stats.update(last_source_time_s=o.time_s,last_source_unity_frame=o.unity_frame,last_error=None,
            last_active_continuation=dict(schema='measured_active_response_continuation_v1',
                time_s=o.time_s,unity_frame=o.unity_frame,station_source=asdict(station_source),
                observed_lateral_state=False,forecast_authority=False))
        return True

    def observe_source(self,raw,camera,*,lane_count,station_source=None):
        """Observe real buffered inputs, without stepping a speed or lane owner."""
        stats=self.history_capture;stats['receipts']+=1
        try:
            if station_source is not None and camera.get('local_candidate_eligible') is False:
                if type(station_source) is not ScalarStationReceipt:
                    raise ValueError('Explicit measured scalar station receipt required')
                now=camera.get('input_physics_time_s');capture=camera.get('observation_time_s');deadline=camera.get('feedback_deadline_physics_s')
                # A real expired joint observer has no pose or control deadline.
                # Keep that absence explicit: only measured, already-latched
                # response timers continue; no camera/forecast authority is added.
                no_pose_deadline = (deadline is None and camera.get('state') is None
                    and camera.get('pose_available') is False)
                if (not all(type(v) in (int,float) and math.isfinite(v) for v in (now,capture)) or
                        now != station_source.time_s or not 0 <= capture <= now or
                        not (no_pose_deadline or (type(deadline) in (int,float)
                            and math.isfinite(deadline) and deadline >= capture))):
                    raise ValueError('Causal same-body camera status required for passive continuation')
                source_road = self.route.topology.root_road_id
                model = self.route.estimator.inner.joint_settings.station_uncertainty_model
                if (station_source.source_road_id != source_road or station_source.uncertainty_model != model or
                        station_source.sigma_m != self.route.estimator.localization_sigma_m):
                    raise ValueError('Continuation scalar source differs from the registered root chart')
                o = decode_active_continuation(raw,station_source,actor_lanes=self.route.yield_runtime.lanes,lane_count=lane_count)
                old = self.response_history.last
                # An unavailable camera is an ordinary lifecycle condition,
                # not a malformed history update. Only attempt the new active
                # operation while its witnessed, unchanged indication exists.
                # Otherwise retain the original fresh-camera rejoin path.
                if (old is None or self.response_history.unavailable_reason is not None or
                        self.response_history.active_target < 0 or
                        not any(s.episode and not s.release_requested for s in self.response_history.responses.values())):
                    raise ValueError('A witnessed active episode is required for passive continuation')
                before, current = old.indication, o.indication
                if (current.target_lane != before.target_lane or current.side != before.side or
                        current.episode_start_s != before.episode_start_s or current.change_time_s != before.change_time_s or
                        current.last_event_seq != before.last_event_seq or current.dropped_before_seq != before.dropped_before_seq or
                        current.events != before.events or current.origin != before.origin or current.trace_session != before.trace_session):
                    raise ValueError('A fresh camera observation is required for an indication change')
                self.response_history.continue_active(o)
                stats['accepted'] += 1
                stats['unique_body_epochs'] += int(old is None or o.time_s > old.time_s)
                stats['active_continuations'] = stats.get('active_continuations',0) + 1
                stats.update(last_source_time_s=o.time_s,last_source_unity_frame=o.unity_frame,last_error=None,
                    last_active_continuation=dict(schema='measured_active_response_continuation_v1',
                        time_s=o.time_s,unity_frame=o.unity_frame,station_source=asdict(station_source),
                        observed_lateral_state=False,forecast_authority=False))
                return True
            now=camera.get('input_physics_time_s');capture=camera.get('observation_time_s');deadline=camera.get('feedback_deadline_physics_s')
            if (not all(type(v) in (int,float) and math.isfinite(v) for v in (now,capture,deadline))
                or not 0<=capture<=now<=deadline):
                raise ValueError('Causal fresh camera receipt required for response history')
            o=decode_observation(raw,camera,actor_lanes=self.route.yield_runtime.lanes,lane_count=lane_count,
                allow_probe=self.settings['mode']=='shadow')
            old=self.response_history.last
            self.response_history.update(o)
            stats['accepted']+=1
            stats['unique_body_epochs']+=int(old is None or o.time_s>old.time_s)
            stats.update(last_source_time_s=o.time_s,last_source_unity_frame=o.unity_frame,last_error=None)
            return True
        except (ValueError,KeyError,TypeError,IndexError) as error:
            stats['last_error']=str(error)
            return False

    def indication_request(self,owner,raw=None):
        model=getattr(owner,'_lane_model',None)
        snapshot=getattr(owner,'_camera_lane_snapshot',None) or {}
        count=getattr(model,'lane_count',None)
        if type(count) is not int or count<1:return None
        if self.signal_experiment is not None:
            return self.signal_experiment.request(self,owner)
        if self.departure_experiment is not None:
            if getattr(self,'activation_experiment',None) is not None:
                return self.activation_experiment.request(self,owner,raw)
            return self.departure_experiment.request(self,owner)
        target=-1;side=0;physical=snapshot.get('physical_lane_index')
        ready=self.response_history.last is not None and self.response_history.unavailable_reason is None
        current=self.route.yield_runtime.current_observation
        ready=ready and current is not None and current.time_s==self.response_history.last.time_s==snapshot.get('input_physics_time_s')
        ready=ready and self.response_history.last.own_speed_mps>=self.route.lane_cfg.min_speed_ratio*float(getattr(owner,'original_target_speed',12.))
        decision=getattr(owner,'_lane_change_decision',None);state=getattr(decision,'state','')
        r=self.route
        if ready and snapshot.get('local_candidate_eligible') and r.estimator.road_id==r.topology.root_road_id and bool(model.lane_change_permitted) and r.last_intent.get('requested') and not(r.committed or r.missed or r.aborted) and state!='abort' and type(physical) is int:
            path=getattr(decision,'path',None)
            if state=='changing' and path is not None:
                target=path.to_lane;side=1 if path.to_lane>path.from_lane else -1
            elif physical!=r.required_lane:
                target=adjacent_preparation_lane(physical,r.required_lane,count);side=1 if target>physical else -1
        return dict(schema='lane_indication_request_v1',target_lane=int(target),side=side,lane_count=count)

    def planner_traffic(self,raw):
        """Current gap confirmation must not retain a native preference proxy."""
        current=self.route.yield_runtime.current_observation
        observed=self.response_history.last
        if (current is not None and observed is not None and current.time_s==observed.time_s
            and observed.unity_frame==raw.get('unityFrameCount') and self.response_history.unavailable_reason is None):
            seeds=self.response_history.freeze();bases=dict(self.domain.base_preferences)
            traffic=LaneTraffic()
            for actor in current.actors:
                delta=actor.station_m-current.station_m
                gap=max(0.,abs(delta)-4.465-current.position_bound_m)
                preference=bases[actor.id]
                if actor.id==self.domain.responder_id:
                    if delta < 0:
                        preference=_follower_preference(seeds,observed,actor,gap,preference,self.route.lane_cfg.idm)
                    else:
                        preference=min(s.response.preference(preference) for s in seeds)
                traffic.add(actor.lane,gap if delta>=0 else -gap,actor.speed_mps,ahead=delta>=0,desired_speed_mps=preference)
            return traffic
        # Preserve the active path/abort owner's measured kinematics when the
        # response history is unavailable. New departure admission stays shut.
        allowed=('gtLaneLeaderGapM','gtLaneLeaderSpeedMps','gtLaneFollowerGapM','gtLaneFollowerSpeedMps')
        kinematics={k:raw.get(k) for k in allowed}
        return LaneTraffic.from_gt_lane_table(kinematics,range_offset_m=self.route.config['acc']['radar_range_offset_m'])

    def departure_target(self,observation):
        return adjacent_preparation_lane(observation.physical_lane,self.route.required_lane,observation.lane_count)

    def navigation_allows_staging(self):
        row=self.route.last_intent
        return (row.get('state')=='approach' or row.get('state')=='prepare_exit'
            and row.get('reason')=='within_derived_preparation_distance')

    def admission(self,owner,observation,gov,raw,reference,frame_values,road_permitted,
                  *,first_control=None,actual_command=None,current_source=None,deadline_wall_s=None):
        from types import SimpleNamespace
        from behavior.response_options import evaluate_union
        r=self.route;o=observation
        self.assessment=dict(schema_version='exit_coordination_decision_v1',time_s=o.t,
            result='unavailable',reason='driver_response_domain_not_qualified',command_authority=False,
            model_qualification_sha256=None)
        state=getattr(getattr(owner,'_lane_change_decision',None),'state','')
        if getattr(self,'return_experiment',None) is not None:
            o=self.return_experiment.admission(self,owner,o,raw,road_permitted)
            r.last_intent['return_experiment']=deepcopy(self.return_experiment.last)
        if state in ('changing','abort'):return o
        # This closes both ordinary MOBIL and mandatory new departures. Active
        # changes and reachable recovery keep their existing execution owner.
        blocked=replace(o,coordinated_departure_required=True,coordinated_timing=None)
        if getattr(self,'departure_experiment',None) is not None:
            if road_permitted is not True:
                return replace(blocked,permitted=False,mandatory_target_lane=None)
            result=self.departure_experiment.admission(self,owner,o,raw)
            if getattr(self,'activation_experiment',None) is not None and (
                    not self.activation_experiment.activated or self.activation_experiment.ended):
                result=replace(result,permitted=False,mandatory_target_lane=None,
                    coordinated_departure_required=True,coordinated_timing=None)
                self.departure_experiment.last.update(experiment_permission=False,
                    reason='actual_source_bound_initial_signal_not_available')
            r.last_intent['departure_experiment']=deepcopy(self.departure_experiment.last)
            self.assessment['reason']='independent_monitored_development_permission_not_model_qualification'
            return result
        if self.qualification is None:return blocked
        self.assessment['reason']='outside_supported_response_admission'
        try:target=self.departure_target(o)
        except ValueError:return blocked
        if (not road_permitted or not r.last_intent.get('requested') or not r.last_intent.get('source_available')
            or r.committed or r.missed or r.aborted or o.current_target!=o.physical_lane
            or abs(target-o.physical_lane)!=1 or o.speed_mps<r.lane_cfg.min_speed_ratio*o.free_flow_speed_mps
            or not mobil_terms(r.lane_cfg,o.speed_mps,o.free_flow_speed_mps,o.physical_lane,target,o.traffic).safe):return blocked
        changes=abs(r.required_lane-o.physical_lane)
        if changes>1:
            budget=r.last_intent.get('preparation') or {};distance=budget.get('lane_sequence_distance_m')
            if (not self.navigation_allows_staging()
                    or type(budget.get('required_changes')) is not int or budget['required_changes']!=changes
                    or type(distance) not in (int,float) or not math.isfinite(distance) or distance<=0
                    or r.connection.decision_station_m-o.station_m<distance):
                self.assessment['reason']='remaining_exit_sequence_not_feasible';return blocked
        if max(float(getattr(owner,'_track_ego_initial_speed_mps',0.) or 0.),float(raw.get('egoInitialSpeedMps',0.) or 0.))>0:
            self.assessment['reason']='cold_rolling_camera_initialization_not_qualified';return blocked
        try:
            started=time.monotonic()
            native=getattr(self,'native_qualification',None)
            if native is None:raise ValueError('Current matching native response qualification required')
            native.check_current(raw,frame=raw.get('unityFrameCount'),time_s=o.t)
            if first_control is None or actual_command is None or current_source is None or deadline_wall_s is None:
                raise ValueError('Published current command and original staged deadline required')
            job=self.snapshot(owner,o,SimpleNamespace(state='keep',reason='candidate'),gov,raw,first_control)
            if job is None:raise ValueError(self.last['reason'])
            design=max(o.speed_mps,o.free_flow_speed_mps,.5)
            duration,_=change_duration_s(r.lane_cfg,o.lane_width_m,design,o.kappa_horizon)
            if not math.isfinite(duration) or duration>r.lane_cfg.max_duration_s:raise ValueError('Production path budget unavailable')
            path=LaneChangePath.minimum_jerk(o.station_m,lane_center_offset(o.physical_lane,o.lane_count,o.lane_width_m),
                lane_center_offset(target,o.lane_count,o.lane_width_m),duration*design,o.physical_lane,target,
                design_speed_mps=design,t0=o.t)
            job['input']=replace(job['input'],path=path,target_lane=target)
            if not self.qualification.supports(job['input']):raise ValueError('Outside qualified speed domain')
            covariance=owner._camera_lane_snapshot['covariance']
            envelope=self.qualification.envelope(3*math.sqrt(float(covariance[0][0])))
            lateral=3*math.sqrt(float(covariance[1][1]))+r.lane_cfg.abort_tracking_margin_m
            deadline=owner._camera_lane_snapshot.get('feedback_deadline_physics_s')
            if type(deadline) not in (int,float) or not math.isfinite(deadline):raise ValueError('Current native feedback deadline required')
            limit=min(deadline_wall_s,started+max(0.,deadline-o.t))
            result=evaluate_union(job,context=dict(envelope=envelope,lateral_bound_m=lateral,
                deadline_station_m=r.connection.decision_station_m,crossing_permitted=True),deadline_wall_s=limit,
                current_source=current_source,actual_command=actual_command,recovery_worker=self.recovery_worker)
            coverage=r.last_intent.get('traffic',{})
            if not all(coverage.get(k) for k in ('fresh','front','side','rear')):raise ValueError('Current complete traffic coverage required')
            passed=result['result']=='conditional_pass'
            self.assessment.update(result='pass' if passed else 'blocked',reason='all_response_departures_and_origin_holds' if passed else 'response_union_blocked',
                model_qualification_sha256=self.qualification.receipt_sha256,branches=result['branches'],
                primary=result['primary'],recovery=result['recovery'],path=asdict(path),first_control=asdict(first_control),
                source_unity_frame_count=raw['unityFrameCount'],source_recording_frame=job['source_recording_frame'],
                lateral_bound_m=lateral,assessment_wall_ms=1000*(time.monotonic()-started),
                confirmation_basis='current_measured_gap_then_fresh_trajectory',retained_modes=['open','hold','close'])
            self.assessment.update(exit_goal_lane=r.required_lane,preparation_target_lane=target)
            prepared=replace(blocked,permitted=True,mandatory_target_lane=target)
            if not passed:return prepared
            timing=CoordinatedTiming(o.t,o.station_m,o.speed_mps,o.free_flow_speed_mps,o.physical_lane,target,
                o.lane_count,o.lane_width_m,path.length_m,result['target_lane_time_s'],self.qualification.receipt_sha256)
            r.last_intent.update(state='prepare_exit',reason='qualified_response_union_candidate')
            return replace(prepared,coordinated_timing=timing)
        except Exception as error:
            self.assessment.update(result='unavailable',reason='assessment_unavailable:'+str(error))
            return blocked

    def note_planner_decision(self,observation,decision):
        experiment=getattr(self,'return_experiment',None)
        if experiment is not None:
            experiment.note(observation,decision)
            self.route.last_intent['return_experiment']=deepcopy(experiment.last)

    def snapshot(self,owner,obs,decision,gov,raw,first):
        r=self.route;y=r.yield_runtime;current=y.current_observation
        if (current is None or current.time_s!=obs.t or not isinstance(first,FirstControl)
            or not current.supported and (y.speed_control_active or decision.state in ('changing','abort'))
            or not r.last_intent.get('source_available')):
            self.last=self.unavailable('current_kinematics_and_first_command_required',obs.t);return
        seeds=self.response_history.freeze()
        if self.signal_experiment is not None and (seeds[0].signal_origin!='accepted_command'
            or decision.state in ('changing','abort') or obs.physical_lane!=self.signal_experiment.program.physical_lane):
            self.last=self.unavailable('signal_experiment_requires_accepted_command_keep_lane',obs.t);return
        if seeds[0].target_lane<0 and all(s.response.phase==0 for s in seeds):
            # A current idle source cannot know a later own signal/probe. This
            # is a prospective current-input domain, not future-error selection.
            self.last=self.unavailable('no_current_indication_or_response_episode',obs.t);return
        if (r.missed or r.committed or r.aborted) and decision.state!='abort':return
        if r.estimator.road_id!=r.topology.root_road_id:return
        if decision.state in ('changing','abort'):
            path=decision.path
            if not isinstance(path,(LaneChangePath,TwoPhaseReturnPath)) or obs.station_m<path.u0 or path.finished(obs.station_m):return
            role='executed_recovery' if decision.state=='abort' else 'executed_commit' if decision.reason=='committed' else 'executed_continuation'
        else:
            center=lane_center_offset(obs.physical_lane,obs.lane_count,obs.lane_width_m)
            path=LaneChangePath.minimum_jerk(obs.station_m,center,center,self.domain.maximum_own_speed_mps*12.+obs.lane_width_m,
                obs.physical_lane,obs.physical_lane,design_speed_mps=max(obs.speed_mps,.5),t0=obs.t)
            role='executed_keep'
        curve=r.network.curves[r.topology.root_road_id]
        if any(s.curvature_right_per_m!=0 for s in curve.segments if s.start_m<=path.u0+path.length_m and s.end_m>=obs.station_m):return
        profile=getattr(owner,'_velocity_profile_base',None)
        if profile is None or profile.is_loop:
            self.last=self.unavailable('production_open_track_velocity_profile_required',obs.t);return
        if not (6.<=obs.speed_mps<=self.domain.maximum_own_speed_mps):return
        cap=y.planner.cap if y.speed_control_active else None;pair=y.planner.pair
        inp=MotionInput(obs.t,obs.station_m,obs.speed_mps,obs.free_flow_speed_mps,obs.lane_count,obs.lane_width_m,
            path.from_lane,path.to_lane,current.actors,path,tuple(self.history),
            tuple((float(s),float(v)) for s,v in zip(profile.stations_m,profile.speeds_mps)),cap,
            float(y.planner.cap_accel) if cap is not None else 0.,pair[0] if cap is not None and pair else None,first)
        owners=dict(longitudinal=owner.controller.longitudinal_controller,acc=owner.acc_controller,sensor=owner.acc_sensor,
            lane_cfg=r.lane_cfg,config=r.config,speed_owners=SpeedOwners(owner.speed_governor,owner._velocity_profiler,profile,
                owner._velocity_profile,owner.original_target_speed,owner._velocity_profiler_shadow_mode))
        if y.speed_control_active:owners.update(yield_policy=y.planner,yield_observation=replace(current,finished=True) if decision.state=='abort' else current)
        if self.preparation_experiment is not None:
            owners['yield_request_window']=self.preparation_experiment.window
            owners['yield_preparation_context']=y.preparation_context
        recorder=getattr(owner,'recorder',None)
        if recorder is None or not getattr(recorder,'output_file',None):return
        departure_keep = (self.departure_experiment is not None and not self.departure_experiment.committed)
        activation=getattr(self,'activation_experiment',None)
        if activation is not None and not activation.activated:
            self.last=self.unavailable('actual_initial_signal_not_available',obs.t);return
        departure_program=(activation.keep_program(self.departure_experiment) if activation is not None
            else self.departure_experiment.keep_program()) if departure_keep else None
        return dict(input=inp,owners=owners,role=role,response_seeds=seeds,
            **({"return_source_input":capture_return_source(owner._camera_lane_snapshot,raw,
                feedback_source=getattr(owner,"_lane_reference_source_used",None))}
               if decision.state in ("changing","abort") else {}),
            response_departure_experiment_sha256=self.departure_experiment.sha256 if self.departure_experiment is not None else None,
            response_departure_selected=bool(self.departure_experiment is not None and self.departure_experiment.committed),
            response_departure_completed=bool(self.departure_experiment is not None and self.departure_experiment.completed),
            response_activation_experiment_sha256=activation.sha256 if activation is not None else None,
            response_activation=deepcopy(activation.receipt) if activation is not None else None,
            response_return_experiment_sha256=self.return_experiment.sha256 if self.return_experiment is not None else None,
            response_return_decision=deepcopy(self.return_experiment.last) if self.return_experiment is not None else None,
            response_history_capture=deepcopy(self.history_capture),
            response_preparation_window=self.preparation_experiment.window if self.preparation_experiment is not None else None,
            response_signal_program=self.signal_experiment.program if self.signal_experiment is not None else departure_program,
            response_signal_experiment_sha256=self.signal_experiment.sha256 if self.signal_experiment is not None else None,
            response_signal_policy=('keep_signal_program' if self.signal_experiment is not None or departure_keep else 'cancel_at_source' if decision.state=='abort' or self.departure_experiment is not None and self.departure_experiment.completed else
                'probe_physical_lane' if seeds[0].signal_origin=='native_probe' else 'path_completion'),
            source_unity_frame_count=raw['unityFrameCount'],source_recording_frame=recorder.frame_count,
            observation_period_s=r.lane_cfg.confirm_s,model_configuration=self.model_configuration,model_identity=self.model_identity)

    def note(self,owner,obs,decision,gov,raw,first):
        if self.departure_experiment is not None:self.departure_experiment.note(decision)
        if self.response_history.last is not None:
            seq=self.response_history.last.indication.last_event_seq
            if seq!=self.last_signal_sequence:self.last_state=None;self.last_signal_sequence=seq
        return super().note(owner,obs,decision,gov,raw,first)


def calculate_response_snapshot(job):
    from dataclasses import asdict
    result=forecast_all_modes(job['input'],job['response_seeds'],owners=job['owners'],signal_policy=job['response_signal_policy'],signal_program=job.get('response_signal_program'),horizon_s=12.)
    for value in result['forecasts'].values():
        value.update(role=job['role'],path=asdict(job['input'].path))
        value['trace']=[dict(**{k:v for k,v in point.items() if k!='actors'},actors=[asdict(a) for a in point['actors']]) for point in value['trace']]
    result.update(schema_version='coupled_motion_prediction_v1',response_schema_version=result['schema_version'],
        state='shadow',role=job['role'],path=asdict(job['input'].path),source_station_m=job['input'].station_m,
        source_speed_mps=job['input'].speed_mps,source_free_flow_mps=job['input'].free_flow_mps,
        source_unity_frame_count=job['source_unity_frame_count'],source_recording_frame=job['source_recording_frame'],
        model_configuration=job['model_configuration'],model_identity=job['model_identity'],first_control=asdict(job['input'].first_control),
        response_history_capture=job.get('response_history_capture'),
        response_preparation_window=asdict(job['response_preparation_window']) if job.get('response_preparation_window') is not None else None,
        response_speed_policy='existing_exit_yield_current_kinematics_schema0' if job.get('response_preparation_window') is not None else None,
        response_signal_origin=job['response_seeds'][0].signal_origin,
        response_signal_policy=job['response_signal_policy'],
        response_departure_experiment_sha256=job.get('response_departure_experiment_sha256'),
        response_activation_experiment_sha256=job.get('response_activation_experiment_sha256'),
        response_activation=job.get('response_activation'),
        response_return_experiment_sha256=job.get('response_return_experiment_sha256'),
        response_return_decision=job.get('response_return_decision'),
        response_departure_selected=job.get('response_departure_selected',False),
        response_departure_completed=job.get('response_departure_completed',False),
        response_signal_program=asdict(job['response_signal_program']) if job.get('response_signal_program') is not None else None,
        response_signal_experiment_sha256=job.get('response_signal_experiment_sha256'),
        observation_period_s=job['observation_period_s'])
    if "return_source_input" in job:
        result["return_source_support"]=assess_return_source(
            job["return_source_input"],job["input"],job["owners"]["lane_cfg"])
    return result
