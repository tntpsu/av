"""Runtime projection of the validated joint observer; no second lateral filter."""
from copy import copy, deepcopy
from collections import deque
from dataclasses import asdict,replace,is_dataclass
import math
import numpy as np
from control.sideslip_plant import SideslipLead
from perception.junction_estimator import JunctionLaneEstimator
from perception.junction_association import JunctionBoundaryAssociator
from perception.junction_localization import assisted_station
from perception.lane_inputs import sensor_from_bridge
from perception.road_handoff import NetworkLaneMap


def json_value(value):
    if is_dataclass(value):return json_value(asdict(value))
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:json_value(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [json_value(v) for v in value]
    return value


class JunctionFeedback:
    def __init__(self,paint,root_id,spawn_lane,joint,settings,noise,*,localization_sigma_m,delivery_horizon_s,delivery_uncertainty_m):
        if not 0<delivery_horizon_s<=.2 or not 0<=delivery_uncertainty_m<=.05:
            raise ValueError('Existing delivery allocations required')
        self.root_id=root_id;self.settings=settings;self.localization_sigma_m=localization_sigma_m
        self.delivery_horizon_s=delivery_horizon_s;self.delivery_uncertainty_m=delivery_uncertainty_m
        self.inner=JunctionLaneEstimator(paint,root_id,spawn_lane,joint,settings,noise)
        self._maps={rid:NetworkLaneMap(paint.network,rid) for rid in paint.network.curves}
        self.last_snapshot=None;self._lead=SideslipLead()

    @property
    def map(self):return self._maps[self.inner.road_id]
    @property
    def road_id(self):return self.inner.road_id
    @property
    def spawn_lane(self):return self.inner.spawn_lane
    @property
    def sensors(self):return [x[0] for x in self.inner.sensors]
    @property
    def observer(self):
        if self.inner.observer is None:
            from perception.lane_state import LaneStateObserver
            return LaneStateObserver(self.settings)
        return self.inner.observer._lane_projection(self.inner.observer.effective_covariance())

    def add_raw(self,raw):
        sample=sensor_from_bridge(raw,0.,self.root_id)
        p=raw.get('position')
        if not isinstance(p,dict):raise ValueError('Explicit assisted localization unavailable')
        station=assisted_station(self.inner.map.network.curves[self.root_id],np.array([p['x'],p['z']],float),sample.time_s,sample.unity_frame_count,
            sigma_m=self.localization_sigma_m,uncertainty_model=self.inner.joint_settings.station_uncertainty_model)
        sample=replace(sample,station_plan_m=station.station_m,road_id=self.root_id)
        return self.inner.add_sensor(sample,station),sample

    def add_sensor(self,sample):return self.inner.add_sensor(sample)
    def observe(self,evidence,calibration):return self.inner.observe(evidence,calibration)

    def prepare_destination(self,connection_id,evidence,calibration):
        # All shared geometry is immutable; clone only the mutable filter/history.
        candidate=copy(self);candidate.inner=copy(self.inner)
        candidate.inner.sensors=deque(self.inner.sensors,maxlen=512)
        candidate.inner._prediction_cache={}
        candidate.inner.observer=deepcopy(self.inner.observer)
        candidate.inner.associator=JunctionBoundaryAssociator(self.inner.map)
        connection=self.inner.map.network.topology.connections[connection_id]
        source=self.inner.map.network.curves[connection.from_road]
        target=self.inner.map.network.curves[connection.to_road]
        at_epoch,_=self.inner._at(evidence.capture_time_s)
        before=at_epoch.snapshot()
        jacobian=candidate.inner.reframe(connection_id,evidence.capture_time_s,source_window=(0.,source.road.length_m),destination_window=(0.,target.road.length_m))
        transformed=candidate.inner.observer.snapshot()
        candidate.handoff_receipt=json_value(dict(before=before,after_coordinate_transform=transformed,jacobian=jacobian,new_image_frame_id=evidence.frame_id,new_image_time_s=evidence.capture_time_s))
        candidate.inner.spawn_lane=list(target.road.sections[0].layout(0.)).index(connection.to_lane)
        if not candidate.observe(evidence,calibration):raise ValueError('No genuinely new accepted destination image')
        snapshot=candidate.snapshot(evidence.capture_time_s)
        if not snapshot['local_candidate_eligible']:raise ValueError('Destination image exceeds existing physical allocations')
        if snapshot['state']['observation_frame_id']!=evidence.frame_id or snapshot['observation_chart_road_id']!=connection.to_road:
            raise ValueError('Destination capture identity not preserved')
        return candidate

    def snapshot(self,time_s=None):
        if time_s is None:time_s=self.sensors[-1].time_s if self.sensors else 0.
        raw=self.inner.snapshot(time_s);state=raw.get('state');d=dict(raw)
        if state is not None:
            state=asdict(state);state['assistance']=['ideal scalar simulator-GNSS/map station; simulated speed/gyro/wheel/gravity','joint image-supported state; external runtime eligibility; road membership unverified']
        d['state']=state;causal=[s for s in self.sensors if s.time_s<=time_s];speed=causal[-1].speed_3d_mps if causal else 0.
        # At standstill/creep course is explicitly unobservable. The same
        # position/heading/delivery gates and prospective launch check still
        # apply; this is not healthy moving-course qualification.
        eligible=bool(state is not None and state['capture_alignment_verified'] and state['clearance_budget_met'] and
            raw.get('localization_age_s') is not None and 0<=raw['localization_age_s']<=self.settings.max_unobserved_s and
            raw['position_bound_3sigma_m']<=.10 and raw['heading_displacement_bound_3sigma_m']<=.10 and
            state['clearance_uncertainty_3sigma_m']+self.delivery_uncertainty_m<=.30)
        hypotheses=raw.get('paint_hypotheses',[]);ids=hypotheses[0]['observed_boundary_ids'] if hypotheses else None
        d.update(schema_version='camera_lane_estimate_v1',requested_source='camera_lane_map_context',effective_source='camera_lane_map_context' if eligible else 'camera_lane_unavailable',
            input_physics_time_s=time_s,own_horizontal_speed_mps=float(speed),local_candidate_eligible=eligible,
            delivery_horizon_s=self.delivery_horizon_s,delivery_uncertainty_m=self.delivery_uncertainty_m,
            clearance_with_delivery_3sigma_m=None if state is None else state['clearance_uncertainty_3sigma_m']+self.delivery_uncertainty_m,
            feedback_deadline_physics_s=None if state is None else min(time_s+self.delivery_horizon_s,state['observation_time_s']+self.settings.max_unobserved_s),
            observed_boundary_ids=ids,inferred_boundary_sides=[],physical_lane_index=None if state is None else self.map.containing_lane(state['road_offset_right_m']),
            association_method='joint_visible_paint_hypotheses',assistance=[] if state is None else state['assistance'],uncertainty_model=self.settings.uncertainty_model,
            qualified_for_control=False,road_membership_verified=False)
        d=json_value(d);self.last_snapshot=d;return d

    def launch_heading_bound(self,speed):
        if self.inner.observer is None:return math.inf
        observer,_=self.inner._at(self.sensors[-1].time_s);p=observer.effective_covariance();speed=max(float(speed),.5)
        gradient=np.array([0.,0.,1.,-1/speed]);sigma=max(math.sqrt(max(0.,gradient@p@gradient)),self.settings.course_uncertainty_floor_rad,self.settings.course_lateral_velocity_uncertainty_floor_mps/speed)
        age=0. if observer.last_image is None else observer.motion.time_s-observer.last_image.time_s
        return float(3*speed*(max(.25,self._lead.T(speed))+age)*sigma)
