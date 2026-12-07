"""Transactional, unqualified road-chart handoff; never a route completion claim.

The full joint covariance orders [station, right offset, world body yaw,
body-left lateral velocity]. Explicit station uncertainty/cross terms are
required. The candidate keeps the active observer untouched and remains blocked
from controller use until branch/station propagation has its own qualification.
"""
from copy import copy, deepcopy
from dataclasses import dataclass, replace
import math

import numpy as np

from av_stack.road_network import EPS, RoadNetwork, wrap
from av_stack.road_topology import number
from perception.lane_association import LaneMap


class NetworkLaneMap(LaneMap):
    """Existing paint fitter input with the connected map's exact chart frames."""
    def __init__(self, network, road_id, *, spacing_m=1., line_width_m=.2):
        model = network.road_model(road_id,spacing_m,line_width_m)
        super().__init__(model)
        self.network, self.road_id, self.curve = network, road_id, model.curve
        self.plan = model.plan_stations.copy()
        self.closed = False  # This API has explicit bounded road-local stations.

    def frame(self, station_plan_m):
        frame = self.curve.frame(self.station(station_plan_m))
        return np.array(frame.point),frame.right,0.

    def heading_curvature(self, station_plan_m):
        frame = self.curve.frame(self.station(station_plan_m))
        return frame.heading_right_rad,frame.curvature_left_per_m


@dataclass(frozen=True)
class StationUncertainty:
    time_s: float
    road_id: str
    station_m: float
    source: str
    uncertainty_model: str
    joint_covariance: object


@dataclass(frozen=True)
class PreparedHandoff:
    observer: object
    mean: np.ndarray
    joint_covariance: np.ndarray
    jacobian: np.ndarray
    _receipt: dict

    def receipt(self):
        return deepcopy(self._receipt)


def prepare_handoff(observer, network: RoadNetwork, connection_id, station: StationUncertainty,
                    *, source_window, destination_window):
    """Prepare a candidate at the observer's existing native epoch, without reset.

    No new localization reading, pixel, clock or source is fabricated. Current
    three-state propagation does not qualify longitudinal uncertainty on branch
    charts: the candidate explicitly carries that remaining release gate.
    """
    if observer._x is None or observer._motion is None or observer._observation is None:
        raise ValueError('Road handoff requires an initialized camera observer')
    if observer._handoff_pending_image:
        raise ValueError('A second handoff cannot bypass the pending destination image')
    motion, image = observer._motion, observer._observation
    now = number(station.time_s,'localization native epoch',minimum=0)
    s = number(station.station_m,'localization station',minimum=0)
    if now!=motion.time_s or station.road_id!=motion.road_id:
        raise ValueError('Localization and observer must share the exact native epoch and road')
    if station.source not in ('assisted_gnss_map_station','estimated_localization'):
        raise ValueError('Unknown station source')
    if not isinstance(station.uncertainty_model,str) or not station.uncertainty_model.strip():
        raise ValueError('Declared station uncertainty model required')
    source_state = observer._state(observer._x,observer._p,motion)
    if source_state is None or not image.capture_alignment_verified:
        raise ValueError('Expired or unaligned image state cannot be reframed into freshness')
    connection = network.topology.connections.get(connection_id)
    if connection is None or connection.from_road!=motion.road_id or connection.to_road==motion.road_id:
        raise ValueError('Handoff requires a matching cross-road connection')
    source,target = network.curves[connection.from_road],network.curves[connection.to_road]
    slo,shi = source.validate_window(source_window)
    tlo,thi = target.validate_window(destination_window)
    if not slo<=connection.from_station_m<=shi or not tlo<=connection.to_station_m<=thi:
        raise ValueError('Chart windows must contain the declared connection anchors')
    if not slo<=s<=shi:
        raise ValueError('Source station is outside the declared handoff window')
    old_frame = source.frame(s)
    if (abs(wrap(motion.map_heading_right_rad-old_frame.heading_right_rad))>EPS or
            abs(motion.map_curvature_left_per_m-old_frame.curvature_left_per_m)>EPS):
        raise ValueError('Observer map frame disagrees with the connected map')
    covariance = np.array(station.joint_covariance,dtype=float,copy=True)
    if (covariance.shape!=(4,4) or not np.isfinite(covariance).all() or
            not np.allclose(covariance,covariance.T,rtol=0,atol=1e-12) or
            covariance[0,0]<=0 or np.linalg.eigvalsh(covariance).min() < -1e-12):
        raise ValueError('Explicit positive station variance and positive-semidefinite joint covariance required')
    if not np.allclose(covariance[1:,1:],observer._p,rtol=1e-10,atol=1e-12):
        raise ValueError('Joint covariance must preserve the existing observer marginal')
    # The filter stores statistical P separately from calibrated persistent
    # floors. Include those existing reported moments BEFORE rotating the chart;
    # applying max(floor, transformed statistical sigma) afterward can lose their
    # combined contribution with station uncertainty. Positive diagonal additions
    # preserve the original covariance and all its cross terms.
    effective = covariance.copy()
    effective[1,1] += max(0.,source_state.position_sigma_m**2-effective[1,1])
    effective[2,2] += max(0.,source_state.body_heading_sigma_rad**2-effective[2,2])
    vx = math.sqrt(max(motion.speed_horizontal_mps**2-observer._x[2]**2,.25))
    gradient = np.array([0.,1.,-1/vx if motion.speed_horizontal_mps>=.5 else 0.])
    extra = max(0.,source_state.course_heading_sigma_rad**2-float(gradient@effective[1:,1:]@gradient))
    index = 3 if gradient[2] else 2
    effective[index,index] += extra/(gradient[2]**2 if gradient[2] else 1.)
    radius_s = 3*math.sqrt(covariance[0,0])
    if s-radius_s<slo or s+radius_s>shi or not source.smooth_support(s,radius_s):
        raise ValueError('Source uncertainty extends beyond its smooth declared chart support')
    ts,td,jacobian = network.reframe(connection_id,s,float(observer._x[0]),destination_window)
    transformed = jacobian@effective@jacobian.T
    transformed = .5*(transformed+transformed.T)
    radius_t = 3*math.sqrt(max(0.,transformed[0,0]))
    if ts-radius_t<tlo or ts+radius_t>thi or not target.smooth_support(ts,radius_t):
        raise ValueError('Destination uncertainty extends beyond its smooth declared chart support')
    for curve,point_s,point_d,variance in ((source,s,float(observer._x[0]),effective[1,1]),(target,ts,td,transformed[1,1])):
        kappa = curve.frame(point_s).curvature_left_per_m
        radius_d = 3*math.sqrt(max(0.,variance))
        if min(1+kappa*(point_d-radius_d),1+kappa*(point_d+radius_d))<=EPS:
            raise ValueError('Position uncertainty includes a folded Frenet chart')
    mean = np.r_[ts,td,observer._x[1:]]
    # A rigid coordinate change must reconstruct the same estimated world point.
    before = source.world_point(s,float(observer._x[0]))
    after = target.world_point(ts,td)
    if not np.allclose(before,after,rtol=0,atol=EPS):
        raise ValueError('Road handoff would jump the estimated world position')
    candidate = deepcopy(observer)
    candidate._x = mean[1:].copy()
    candidate._p = transformed[1:,1:].copy()
    new_frame = target.frame(ts)
    candidate._motion = replace(motion,road_id=connection.to_road,
        map_heading_right_rad=new_frame.heading_right_rad,map_curvature_left_per_m=new_frame.curvature_left_per_m)
    candidate._active_association_id = 'road-frame:'+connection.to_road
    candidate._handoff_pending_image = True
    candidate._controller_feedback_blocked_reason = 'branch_handoff_station_propagation_not_qualified'
    candidate._reason = 'destination_image_required_after_road_handoff'
    candidate._assistance = tuple(sorted(set(observer._assistance+(station.source,
        'explicit station uncertainty:'+station.uncertainty_model,'connected map coordinate transform'))))
    receipt = dict(schema_version='road_chart_handoff_v1',connection_id=connection_id,
        from_road=connection.from_road,to_road=connection.to_road,time_s=now,
        source_station_m=s,destination_station_m=ts,source_offset_m=float(observer._x[0]),destination_offset_m=td,
        original_image_road_id=image.road_id,original_image_association_id=image.association_id,
        observation_time_s=image.time_s,observation_frame_id=image.frame_id,measurement_age_s=now-image.time_s,
        coordinate_transform_verified=True,road_membership_verified=False,road_frame_verified=False,
        command_authority=False,maneuver_authorized=False,requires_destination_image=True,
        requires_branch_qualification=True,station_source=station.source,station_uncertainty_model=station.uncertainty_model,
        source_covariance=covariance.tolist(),source_effective_covariance=effective.tolist(),
        systematic_floor_variance_added=(np.diag(effective)-np.diag(covariance)).tolist(),
        destination_covariance=transformed.tolist(),jacobian=jacobian.tolist(),
        source_window=list(source_window),destination_window=list(destination_window),map_source_sha256=network.source_sha256)
    candidate._frame_handoff_history = observer._frame_handoff_history+(deepcopy(receipt),)
    mean.setflags(write=False);transformed.setflags(write=False);jacobian.setflags(write=False)
    return PreparedHandoff(candidate,mean,transformed,jacobian,receipt)


def prepare_camera_handoff(estimator, network, connection_id, station, *, source_window, destination_window):
    """Create a complete, controller-blocked camera candidate with causal history."""
    prepared = prepare_handoff(estimator.observer,network,connection_id,station,
        source_window=source_window,destination_window=destination_window)
    anchors = [s for s in estimator.sensors if s.time_s==station.time_s and s.road_id==station.road_id]
    if len(anchors)!=1 or abs(anchors[0].station_plan_m-station.station_m)>EPS:
        raise ValueError('Camera handoff requires the actual causal own-sensor anchor at that epoch')
    from collections import deque
    from perception.lane_association import BoundaryAssociator, TemporalBoundaryAssociator
    candidate = copy(estimator)
    target_id = prepared.observer._motion.road_id
    candidate.map = NetworkLaneMap(network,target_id)
    candidate.road_id = target_id
    # This index is derived from the retained uncertain estimate, and never used
    # to initialize the transferred observer. A later explicit reset stays blocked.
    candidate.spawn_lane = candidate.map.containing_lane(prepared.mean[1])
    candidate.observer = prepared.observer
    if isinstance(estimator.associator,TemporalBoundaryAssociator):
        candidate.associator = TemporalBoundaryAssociator(candidate.map,max_hold_s=estimator.associator.max_hold_s,
            pixel_residual_limit_px=estimator.associator.global_associator.pixel_residual_limit_px)
    else:
        candidate.associator = BoundaryAssociator(candidate.map,pixel_residual_limit_px=estimator.associator.pixel_residual_limit_px)
    anchor = replace(anchors[0],road_id=target_id,station_plan_m=float(prepared.mean[0]))
    # Older original-road own readings retain their real epochs and provenance;
    # they support only the recent gyro envelope, never target-road localization.
    candidate.sensors = deque([s for s in estimator.sensors if s.time_s<station.time_s]+[anchor],maxlen=512)
    candidate.last_observed_ids = candidate.last_fit = candidate.last_sensor_hold_age_s = None
    candidate.last_inferred_sides = []
    candidate.last_image_reason = 'destination_image_required_after_road_handoff'
    return candidate,prepared
