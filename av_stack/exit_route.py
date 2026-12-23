"""Opt-in exit execution using the existing lane-change and control owners."""
from copy import copy,deepcopy
from dataclasses import replace
import hashlib,json,math
from pathlib import Path
import numpy as np
import yaml
from av_stack.road_network import RoadNetwork
from av_stack.track_geometry import LaneLayout
from behavior.lane_change import LaneChangeConfig
from behavior.route_intent import PassiveRouteIntent,RouteObservation,TrafficCoverage
from perception.junction_paint import VisiblePaintMap
from perception.junction_state import JointSettings
from perception.junction_feedback import JunctionFeedback,json_value as plain
from perception.lane_estimator import ImageNoise
from perception.lane_geometry import LaneEvidence,Calibration
from perception.lane_inputs import selected_image_clock
from perception.lane_state import ObserverSettings
from physics_clock_contract import parse_physics_clock



class ExitRouteRuntime:
    def __init__(self,config,track_path):
        from route_execution_contract import resolved_exit_config
        self.cfg=resolved_exit_config(config['behavior']['route_intent']);self.config=config;self.track_path=Path(track_path).resolve()
        allowed={'enabled','mode','connection_id','requested','request_station_m','surface_path','surface_sha256','specification_sha256','joint','localization_sigma_m','track_path','track_sha256','yield_behind','coordination_mode','coordination_qualification','response_prediction'}
        if set(self.cfg)-allowed or self.cfg.get('enabled') is not True or self.cfg.get('mode')!='exit':raise ValueError('Explicit exit configuration required')
        if type(self.cfg.get('requested',True)) is not bool:raise ValueError('Explicit route request flag required')
        raw=self.track_path.read_bytes();self.track_yaml_source=raw.decode('utf-8');self.track_sha256=hashlib.sha256(raw).hexdigest();self.track=yaml.safe_load(raw)
        if Path(self.cfg['track_path']).resolve()!=self.track_path or self.cfg['track_sha256']!=self.track_sha256:raise ValueError('Route assets and loaded track differ')
        self.network=RoadNetwork.from_track(self.track);self.topology=self.network.topology
        self.connection=self.topology.connections[self.cfg['connection_id']]
        if self.connection.kind!='exit' or self.connection.from_road!=self.topology.root_road_id:raise ValueError('Only declared root-to-exit execution is supported')
        self.request_station=float(self.cfg.get('request_station_m',0.))
        if not math.isfinite(self.request_station) or self.request_station<0:raise ValueError('Invalid route activation station')
        self.paint=VisiblePaintMap.load_file(self.network,Path(self.cfg['surface_path']),expected_artifact_sha256=self.cfg['surface_sha256'],expected_track_sha256=self.track_sha256,expected_specification_sha256=self.cfg['specification_sha256'])
        self.settings=ObserverSettings(**config['perception']['lane_feedback']['observer']);self.lane_cfg=LaneChangeConfig.from_config(config)
        if not self.lane_cfg.enabled:raise ValueError('Exit preparation requires the existing lane-change planner')
        if self.lane_cfg.traffic_source!='gt_lane_table':raise ValueError('Declared complete traffic coverage required for exits')
        self.initial_spawn=int(self.track.get('ego_lane',0));self.reset()

    def reset(self):
        self.close()
        cfg=self.config['perception']['lane_feedback'];horizon=float(cfg.get('delivery_horizon_s',.2))
        reserve=.5*float(self.config['trajectory']['lateral_accel_budget_g'])*9.80665*(1+self.lane_cfg.tracking_overhead_ratio)*horizon**2
        self.estimator=JunctionFeedback(self.paint,self.topology.root_road_id,self.initial_spawn,JointSettings(**self.cfg['joint']),self.settings,ImageNoise(**cfg.get('image_noise',{})),localization_sigma_m=float(self.cfg['localization_sigma_m']),delivery_horizon_s=horizon,delivery_uncertainty_m=reserve)
        self.monitor=PassiveRouteIntent(self.topology,self.connection.id,self.lane_cfg,max_input_age_s=self.settings.max_unobserved_s)
        self.missed=False;self.aborted=False;self.committed=False;self.handoff=None;self.preparing=False
        self.last_intent=self.unavailable('initial_absence')
        self._monitor_epoch=None;self._monitor_row=None;self._traffic_ready=False;self._pending_images=[]
        self._decision_diagnostics=None
        self._prediction_context=None
        if (self.cfg.get('response_prediction') or {}).get('mode','off')!='off':
            from av_stack.response_prediction import ResponseYieldRuntime,ResponseCoordinationRuntime
            self.yield_runtime=ResponseYieldRuntime(self)
            self.coordination_runtime=ResponseCoordinationRuntime(self)
        else:
            from av_stack.exit_yield import ExitYieldRuntime
            self.yield_runtime=ExitYieldRuntime(self) if self.cfg['yield_behind'] else None
            from av_stack.exit_coordination import ExitCoordinationRuntime
            self.coordination_runtime=ExitCoordinationRuntime(self) if self.cfg['coordination_mode']!='off' else None

    def close(self):
        runtime=getattr(self,'coordination_runtime',None)
        if runtime is not None:runtime.close()

    def snapshot(self):return self.topology.snapshot()
    def layout(self):return LaneLayout(self.estimator.map.lanes,self.estimator.map.lane_width_m,self.estimator.spawn_lane,self.estimator.road_id==self.topology.root_road_id and bool(self.track.get('lane_change_permitted',False)))
    def unavailable(self,reason):
        return dict(schema_version='exit_route_execution_v1',mode='exit',command_authority=True,maneuver_authorized=False,connection_id=self.connection.id,state='unavailable',reason=str(reason),source_available=False,physical_exit_qualified=False,road_frame_verified=False)

    def coverage(self,raw,now,lane_count):
        # The root-road table is qualified for preparation. Side/rear coverage
        # across the connected branch is unknown until separately qualified.
        if self.committed:return TrafficCoverage()
        keys=('gtLaneLeaderGapM','gtLaneLeaderSpeedMps','gtLaneFollowerGapM','gtLaneFollowerSpeedMps')
        valid=all(isinstance(raw.get(k),list) and len(raw[k])==lane_count and all(type(v) in (float,int) and math.isfinite(v) for v in raw[k]) for k in keys)
        clock=parse_physics_clock(raw.get('physicsClockJson'),expected_kind='vehicle',expected_unity_frame_count=raw.get('unityFrameCount'))
        if not valid or clock.clock is None or not clock.clock.pose_clock_supported:return TrafficCoverage()
        return TrafficCoverage('gt_lane_table',clock.clock.physics_time_s,True,True,True,'unknown')

    def _route_row(self,owner,raw):
        snap=owner._camera_lane_snapshot;state=snap.get('state')
        if not snap.get('local_candidate_eligible') or not state:return self.unavailable('camera_lane_feedback_unavailable')
        now=state['time_s'];station=float(snap['mean'][0]);model=owner._lane_model;section=self.topology.roads[self.estimator.road_id].section(station)
        lane=section.lanes[model.physical_lane_index].id
        traffic=self.coverage(raw,now,model.lane_count)
        horizon=tuple(zip(getattr(owner,'_map_curvature_preview_horizon_distances',()) or (),getattr(owner,'_map_curvature_preview_horizon_signed',()) or ()))
        requested=self.cfg.get('requested',True) and (self.committed or station>=self.request_station)
        if self.committed:
            row=dict(state='exit_following',reason='continuous_camera_pose_on_requested_chart',source_available=True)
        elif not requested:
            row=dict(state='approach',reason='no_active_exit_request',source_available=True)
        elif self.missed or self.aborted:
            row=dict(state='missed_exit',reason='preparation_aborted' if self.aborted else 'missed_exit_latched',source_available=True)
        elif station>=self.connection.from_station_m and model.physical_lane_index==self.required_lane:
            # The bounded initial straight is a common physical path. It permits
            # a fresh image transaction, never a forced crossing after divergence.
            prefix=self.network.curves[self.connection.to_road].segments[0]
            if prefix.curvature_right_per_m==0 and station<self.connection.from_station_m+prefix.end_m:
                row=dict(state='exit_selected',reason='awaiting_fresh_destination_image_on_common_path',source_available=True)
            else:
                self.missed=True;row=dict(state='missed_exit',reason='continuous_handoff_window_exhausted',source_available=True)
        else:
            # More than one image can refine one native body epoch. Route
            # timers/decisions consume that epoch once; perception keeps every
            # new capture and the next physics epoch reassesses the route.
            if self._monitor_epoch==now:
                row=deepcopy(self._monitor_row)
            else:
                row=self.monitor.step(RouteObservation(time_s=now,road_id=self.estimator.road_id,lane_id=lane,station_m=station,speed_mps=float(raw.get('speed',0)),design_speed_mps=max(float(raw.get('speed',0)),float(owner.original_target_speed)),lane_feedback_source='camera_lane_map_context',position_source='assisted_gnss_map_station',kappa_horizon=horizon or None,traffic=traffic,execution_state='committed' if self.preparing else None,execution_connection_id=self.connection.id if self.preparing else None))
                self._monitor_epoch=now;self._monitor_row=deepcopy(row)
            if self.preparing and row['state']=='exit_selected' and lane!=self.connection.from_lane:
                row.update(state='prepare_exit',reason='approved_adjacent_preparation_in_progress')
            if row['state']=='missed_exit':self.missed=True
        row.update(schema_version='exit_route_execution_v1',mode='exit',command_authority=True,maneuver_authorized=bool(self.committed or getattr(getattr(owner,'_lane_change_decision',None),'state','') in ('changing','abort')),
            connection_id=self.connection.id,kind='exit',time_s=now,road_id=self.estimator.road_id,lane_id=lane,station_m=station,
            lane_feedback_source='camera_lane_map_context',position_source='assisted_gnss_map_station',road_frame_verified=False,physical_exit_qualified=False,
            traffic=traffic.snapshot(now,self.settings.max_unobserved_s),assistance=['assisted_gnss_map_station']+(['gt_lane_table'] if traffic.source=='gt_lane_table' else []),
            target_road_id=self.connection.to_road,target_lane_id=self.connection.to_lane,required_from_lane_id=self.connection.from_lane,requested=bool(requested),
            estimated_completion=bool(self.committed and station>=150),track_sha256=self.track_sha256)
        return row

    @property
    def required_lane(self):return list(self.topology.roads[self.connection.from_road].sections[0].layout(0.)).index(self.connection.from_lane)

    def speed_constraint(self,owner,raw,normal_target,free_flow):
        if self.yield_runtime is None:return None
        result=self.yield_runtime.step(owner,raw,normal_target,free_flow)
        return result

    def prepare_lane(self,owner,raw):
        row=self._route_row(owner,raw);self.last_intent=row
        model=owner._lane_model;current=int(owner._lane_target_index if owner._lane_target_index is not None else model.ego_lane_index)
        active=row.get('requested',False) and not self.committed and not self.missed and not self.aborted and row.get('state') in ('prepare_exit','exit_selected')
        coverage=row.get('traffic',{});covered=coverage.get('fresh') and coverage.get('front') and coverage.get('side') and coverage.get('rear')
        return (self.required_lane if active else current),bool(active and covered and model.lane_change_permitted)

    def after_decision(self,decision):
        if decision.reason=='committed':
            self.preparing=bool(self.last_intent.get('requested') and self.last_intent.get('state')=='prepare_exit')
        elif decision.state!='changing':
            self.preparing=False
        if decision.reason.startswith('aborted_'):self.aborted=True
        self.last_intent['maneuver_authorized']=bool(self.committed or decision.state in ('changing','abort'))
        self.last_intent['lane_change_reason']=decision.reason
        self.last_intent['lane_change_safety_margin_mps2']=float(decision.safety_margin_mps2) if math.isfinite(decision.safety_margin_mps2) else None
        if self.aborted:self.last_intent.update(state='abort',reason=decision.reason,execution_state='abort',execution_connection_id=self.connection.id)

    def note_decision(self,planner,observation,decision,road_permitted,speed_context):
        self._prediction_context=(observation,decision)
        note=getattr(self.coordination_runtime,'note_planner_decision',None)
        if note is not None:note(observation,decision)
        # Optional telemetry only. Never call a planner/monitor update here.
        try:
            from av_stack.exit_diagnostics import describe
            self._decision_diagnostics=describe(row=self.last_intent,decision=decision,
                observation=observation,cfg=self.lane_cfg,goal_lane=self.required_lane,
                road_permitted=road_permitted,speed_context=speed_context,
                yield_plan=self.yield_runtime.last if self.yield_runtime is not None else None,
                prepare_since=planner.prepare_since,cooldown_until=planner.cooldown_until)
            from route_execution_contract import validate_decision_diagnostics
            validate_decision_diagnostics(self._decision_diagnostics)
        except Exception as error:
            self._decision_diagnostics=dict(schema_version='exit_decision_diagnostics_v1',
                command_authority=False,read_only=True,whole_maneuver_feasibility='not_evaluated',
                time_s=observation.t if type(observation.t) in (int,float) and math.isfinite(observation.t) else None,outcome='unavailable',reason='diagnostic_error:'+type(error).__name__,
                checks={},blockers=[],future_profile_alignment=dict(status='not_evaluated'))

    def note_prediction(self,owner,speed_context,raw,first):
        runtime=getattr(self,'coordination_runtime',None)
        if runtime is None:return
        pending=getattr(owner,'_pending_exit_admission',None)
        if pending is not None:
            pending.capture(owner, speed_context, raw, first)
            return
        context=getattr(self,'_prediction_context',None)
        if context is None:
            runtime.last=runtime.unavailable('current_decision_snapshot_required')
            return
        observation,decision=context
        try:runtime.note(owner,observation,decision,speed_context,raw,first)
        except Exception as error:
            runtime.last=runtime.unavailable('prediction_error:'+type(error).__name__+':'+str(error),observation.t)

    def _may_handoff(self,owner,epoch):
        if self.committed or self.missed or self.aborted or not self.cfg.get('requested',True):return False
        if self.estimator.inner.observer is None or self.estimator.inner.observer.mean[0]<self.connection.from_station_m:return False
        if self.last_intent.get('state')!='exit_selected' or not self.last_intent.get('requested'):return False
        snap=self.estimator.inner.snapshot(epoch)
        if not snap.get('pose_available'):return False
        s,d=snap['mean'][:2];p=snap['covariance'];section=self.topology.roads[self.connection.from_road].section(s)
        center,width=section.layout(s)[self.connection.from_lane]
        prefix=self.network.curves[self.connection.to_road].segments[0]
        current=self.estimator.inner.snapshot(owner._camera_latest_sensor.time_s)
        if not current.get('pose_available'):return False
        own_s,own_d=current['mean'][:2];own_p=current['covariance']
        return bool(s-3*math.sqrt(p[0,0])>self.connection.from_station_m and prefix.curvature_right_per_m==0 and
            s<self.connection.from_station_m+prefix.end_m and abs(d-center)+self.lane_cfg.car_width_m/2+3*math.sqrt(p[1,1])<width/2 and
            own_s+3*math.sqrt(own_p[0,0])+4.43/2<self.connection.from_station_m+prefix.end_m and
            abs(own_d-center)+self.lane_cfg.car_width_m/2+3*math.sqrt(own_p[1,1])<width/2)

    def _activate(self,owner,candidate,raw):
        before=self.estimator.inner.snapshot(candidate.inner.observer.motion.time_s);after=candidate.inner.snapshot(candidate.inner.observer.motion.time_s)
        target=self.topology.roads[candidate.road_id]
        cfg=deepcopy(self.track);cfg.update(segments=deepcopy(self.track['route_topology']['roads'][candidate.road_id]['segments']),lanes=candidate.map.lanes,lane_width_m=candidate.map.lane_width_m,road_width=candidate.map.lanes*candidate.map.lane_width_m,ego_lane=candidate.spawn_lane,lane_change_permitted=False,loop=False,start_distance=float(after['mean'][0]))
        # The regular profile owner rebuilds the same speed/preview products.
        prepared=copy(owner)
        prepared._load_reference_entry_track_profile(owner._reference_entry_track_name,str(self.track_path),geometry_override=cfg)
        if not prepared._track_profile_loaded:raise ValueError('Destination map profile failed to load')
        self.handoff=candidate.handoff_receipt;self.estimator=candidate;self.committed=True
        for name in ('_reference_entry_track_total_length_m','_reference_entry_track_curves','_track_grade_table','_track_loop','_track_path_closed','_track_sample_spacing_m','_velocity_profiler','_velocity_profile','_velocity_profile_base','_lookahead_profiler','_lookahead_profile','_track_profile_loaded'):
            setattr(owner,name,getattr(prepared,name))
        owner._camera_lane_estimator_instance=candidate;owner._camera_lane_layout=self.layout();owner._lane_target_index=candidate.spawn_lane
        owner._lane_change_planner.reset();owner._lane_change_path=None;owner._lane_change_decision=None
        owner._track_odometer_m=float(after['mean'][0]);owner._track_odometer_unwrapped_m=owner._track_odometer_m;owner._track_odometer_raw_m=owner._track_odometer_m
        owner._track_odometer_last_pos=owner._extract_position(raw);owner._track_odometer_last_time=float(raw.get('unityTime',0))
        owner._track_lane_change_permitted=False

    def _consume_image(self,owner,evidence,calibration,source,raw,traffic_covered):
        accepted=False
        if traffic_covered and self._may_handoff(owner,evidence.capture_time_s):
            try:
                candidate=self.estimator.prepare_destination(self.connection.id,evidence,calibration)
                self._activate(owner,candidate,raw);accepted=True
            except ValueError:pass
        if not accepted:accepted=self.estimator.observe(evidence,calibration)
        if accepted:owner._camera_accepted_camera=source
        return accepted

    def ingest(self,owner,raw,*,image=None,pr=None,frame_id=None,metadata=None,reset=False,sensor_only=False):
        if reset:
            if float(raw.get('speed',0))>self.settings.standstill_velocity_bound_mps:raise ValueError('Moving reset cannot fabricate a spawn prior')
            self.reset();owner._camera_lane_estimator_instance=self.estimator;owner._camera_lane_layout=self.layout();owner._camera_accepted_camera=None
        _,sample=self.estimator.add_raw(raw);owner._camera_latest_sensor=sample
        if sensor_only:
            from av_stack.response_capture import observe
            observe(self,raw,self.estimator,sample.time_s,sensor_only=True)
            # The early call only supplies causal history before inference.
            # No controller reads a prediction from this discarded return.
            return None
        coverage=self.coverage(raw,sample.time_s,self.estimator.map.lanes).snapshot(sample.time_s,self.settings.max_unobserved_s)
        traffic_covered=bool(coverage['fresh'] and coverage['front'] and coverage['side'] and coverage['rear'])
        observations=self._pending_images;self._pending_images=[]
        if image is not None:
            clock=selected_image_clock(frame_id,metadata);points=[]
            for side in ('left','right'):
                value=np.asarray((pr or {}).get('fit_points_'+side,[]),float).reshape(-1,2)
                points.append(value[(value[:,1]>=.60*image.shape[0])&(value[:,1]<=.75*image.shape[0])])
            evidence=LaneEvidence(points[0][:,1],points[0][:,0],points[1][:,0],clock.physics_time_s,int(frame_id),points[1][:,1])
            calibration=Calibration(image.shape[1],image.shape[0],float(raw['cameraHorizontalFOV']),float(raw['cameraFieldOfView']))
            from control_trace import camera_source
            observations.append((evidence,calibration,camera_source(frame_id,metadata)))
        expired=[];accepted_any=False
        for evidence,calibration,source in sorted(observations,key=lambda x:(x[0].capture_time_s,x[0].frame_id)):
            if evidence.capture_time_s>sample.time_s:
                # Keep the real capture identity until a measured own epoch
                # reaches it. Never fuse a future image into an earlier command.
                if not any(x[0].frame_id==evidence.frame_id for x in self._pending_images):
                    self._pending_images.append((evidence,calibration,source))
            elif sample.time_s-evidence.capture_time_s>self.settings.max_unobserved_s:
                expired.append(evidence.frame_id)
            else:
                accepted_any=self._consume_image(owner,evidence,calibration,source,raw,traffic_covered) or accepted_any
        if len(self._pending_images)>4:
            expired.extend(x[0].frame_id for x in self._pending_images[:-4]);self._pending_images=self._pending_images[-4:]
        snapshot=plain(self.estimator.snapshot(sample.time_s))
        snapshot['pending_selected_image_frame_ids']=[x[0].frame_id for x in self._pending_images]
        snapshot['expired_pending_image_frame_ids']=expired
        if self._pending_images and not accepted_any:snapshot['image_reason']='selected_image_pending_native_own_epoch'
        running=getattr(getattr(owner,'_lane_change_decision',None),'state','') in ('changing','abort')
        needed=bool(not self.committed and (running or not self.missed and not self.aborted) and self.cfg.get('requested',True) and
            snapshot.get('mean',[0.])[0]>=self.request_station)
        coverage=self.coverage(raw,sample.time_s,self.estimator.map.lanes).snapshot(sample.time_s,self.settings.max_unobserved_s)
        self._traffic_ready=bool(not needed or (coverage['fresh'] and coverage['front'] and coverage['side'] and coverage['rear']))
        if not self._traffic_ready:
            snapshot['execution_blocked_reason']='route_traffic_coverage_unavailable'
            self.last_intent=self.unavailable('route_traffic_coverage_unavailable')
            planner=getattr(owner,'_lane_change_planner',None)
            if planner is not None and planner.state=='prepare':
                planner.prepare_lane=-1;planner.prepare_since=float('nan')
        from av_stack.response_capture import observe
        observe(self,raw,self.estimator,sample.time_s,snapshot=snapshot)
        owner._camera_lane_snapshot=snapshot;return snapshot

    def ready(self,owner):
        snap=owner._camera_lane_snapshot
        if not snap.get('local_candidate_eligible') or not self._traffic_ready:return False
        if getattr(owner,'_camera_rolling_start_done',False):return True
        speed=max(owner._camera_latest_sensor.speed_3d_mps,float(getattr(owner,'_track_ego_initial_speed_mps',0) or 0))
        bound=self.estimator.launch_heading_bound(speed);snap['rolling_start_heading_bound_3sigma_m']=bound
        return bound<=.10

    def command_context(self):
        context=dict(road_id=self.estimator.road_id,connection_id=self.connection.id,track_sha256=self.track_sha256,
            command_road_id=self.estimator.road_id,handoff=self.handoff,road_membership_verified=False,physical_exit_qualified=False)
        if (self.cfg.get('requested',True) is False and self.yield_runtime is None and self.coordination_runtime is None
                and self.estimator.road_id==self.topology.root_road_id and self.handoff is None
                and not self.preparing and not self.committed):
            # Keep the authored connection in diagnostic provenance, but an
            # ordinary no-request root command must not request that connection.
            context['command_connection_id']=''
        return context

    def observe_json(self,owner,command,raw):
        if self.yield_runtime is not None:self.last_intent['yield_plan']=self.yield_runtime.last
        row=plain(self.last_intent) if owner._camera_lane_snapshot.get('local_candidate_eligible') and getattr(owner,'_lane_model',None) is not None else self.unavailable('camera_lane_feedback_unavailable')
        from av_stack.exit_diagnostics import unavailable
        clock=parse_physics_clock(raw.get('physicsClockJson'),expected_kind='vehicle',expected_unity_frame_count=raw.get('unityFrameCount'))
        now=clock.clock.physics_time_s if clock.clock is not None and clock.clock.pose_clock_supported else None
        diag=self._decision_diagnostics
        if row['state']=='unavailable' or now is None or diag is None or diag.get('time_s') is None or abs(diag['time_s']-now)>1e-6:
            diag=unavailable(row.get('reason','decision_snapshot_unavailable') if row['state']=='unavailable' else 'decision_snapshot_unavailable_or_epoch_mismatch',now)
        row['decision_diagnostics']=plain(diag)
        runtime=getattr(self,'coordination_runtime',None)
        if runtime is not None:
            if runtime.assessment is not None and runtime.assessment['time_s']==now:
                row['coordination_decision']=plain(runtime.assessment)
            try:prediction=runtime.recording_result(now)
            except Exception as error:prediction=runtime.unavailable('prediction_error:'+type(error).__name__+':'+str(error),now)
            row['coordination_prediction']=plain(prediction)
            try:runtime.note_command(now,command)
            except Exception as error:row['coordination_prediction']=runtime.unavailable('command_history_error:'+type(error).__name__,now)
        return json.dumps(row,allow_nan=False,separators=(',',':'))
