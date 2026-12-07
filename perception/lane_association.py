"""Image paint identity in a persistent static road frame, independent of physical-lane truth."""
from dataclasses import dataclass
from itertools import combinations
import math
import numpy as np
from perception.capture_context import StationMap
from perception.lane_geometry import MapContext, fit_lane


def wrap(value):
    return (float(value)+math.pi)%(2*math.pi)-math.pi


class LaneMap(StationMap):
    def __init__(self, road, *, continuous_tangent=True):
        super().__init__(road.points,road.distances)
        self.road=road;self.lanes=int(road.lanes);self.lane_width_m=float(road.lane_width)
        self.continuous_tangent=bool(continuous_tangent)
        self.closed=bool(np.linalg.norm(self.points[-1]-self.points[0])<1e-3)
        tangents=np.gradient(self.points,self.plan,axis=0)
        if self.closed:
            first=(self.points[1]-self.points[0])/(self.plan[1]-self.plan[0])
            last=(self.points[-1]-self.points[-2])/(self.plan[-1]-self.plan[-2])
            tangents[0]=tangents[-1]=(first+last)/2
        horizontal=np.linalg.norm(tangents[:,[0,2]],axis=1)
        self._tangent=tangents/np.maximum(horizontal[:,None],1e-9)
        self._paint={i:(np.asarray(road.boundaries[i][2]),np.asarray(road.boundaries[i][3]).mean(axis=1))
                     for i in range(self.lanes+1)}

    def station(self, value):
        if not np.isfinite(value):raise ValueError('Invalid map station')
        if self.closed:return float(value%self.plan[-1])
        if not 0<=value<=self.plan[-1]:raise ValueError('Map station outside open road')
        return float(value)

    def frame(self, station_plan_m):
        s=self.station(station_plan_m);center,right,grade=super().frame(s)
        if self.continuous_tangent:
            tangent=np.array([np.interp(s,self.plan,self._tangent[:,i]) for i in range(3)])
            length=float(np.hypot(tangent[0],tangent[2]));tangent/=max(length,1e-9)
            right=np.array([tangent[2],0.,-tangent[0]]);grade=float(tangent[1])
        return center,right,grade

    def heading_curvature(self, station_plan_m):
        s=self.station(station_plan_m);_,right,_=self.frame(s)
        heading=float(np.arctan2(-right[2],right[0]))
        a,b=(s-.5,s+.5) if self.closed else (max(0.,s-.5),min(self.plan[-1],s+.5))
        ra,rb=self.frame(a)[1],self.frame(b)[1]
        ha,hb=np.arctan2(-ra[2],ra[0]),np.arctan2(-rb[2],rb[0])
        return heading,-wrap(hb-ha)/max(b-a,1e-9)

    def lane_center(self, lane):
        if not 0<=lane<self.lanes:raise ValueError('Lane outside static topology')
        return (lane-(self.lanes-1)/2)*self.lane_width_m

    def containing_lane(self, offset_right_m):
        return int(np.clip(np.floor(offset_right_m/self.lane_width_m+self.lanes/2),0,self.lanes-1))

    def boundary_local(self, boundary_id, station_plan_m):
        s=self.station(station_plan_m);surface=float(self.to_surface(s))
        if self.closed:
            samples=np.mod(np.arange(surface-2,surface+40,.25),self.surface[-1])
        else:
            samples=np.arange(max(0.,surface-2),min(self.surface[-1],surface+40),.25)
        distances,paint=self._paint[boundary_id]
        xyz=np.column_stack([np.interp(samples,distances,paint[:,i]) for i in range(3)])
        center,right,_=self.frame(s)
        basis=np.column_stack([right,[0.,1.,0.],[-right[2],0.,right[0]]])
        return (xyz-center)@basis


@dataclass(frozen=True)
class AssociationPrior:
    road_offset_right_m: float
    body_heading_world_right_rad: float
    position_sigma_m: float
    heading_sigma_rad: float

    def validate(self):
        if not np.isfinite(list(vars(self).values())).all() or min(self.position_sigma_m,self.heading_sigma_rad)<=0:
            raise ValueError('Association requires a finite, uncertain road-frame prior')


class BoundaryAssociator:
    def __init__(self, lane_map: LaneMap, *, pixel_residual_limit_px=6.):
        if not np.isfinite(pixel_residual_limit_px) or pixel_residual_limit_px <= 0:
            raise ValueError("Invalid image-model residual limit")
        self.pixel_residual_limit_px=float(pixel_residual_limit_px)
        self.map=lane_map
        self.last_observed_ids=None

    def fit(self,evidence,calibration,station_plan_m,gravity_up_body,prior: AssociationPrior, *, candidate_pairs=None):
        prior.validate()
        left=np.asarray(evidence.left_x_px);right=np.asarray(evidence.right_x_px)
        lrows=np.asarray(evidence.rows_px);rrows=lrows if evidence.right_rows_px is None else np.asarray(evidence.right_rows_px)
        left_ok=left.ndim==1 and lrows.ndim==1 and len(left)==len(lrows) and len(left)>=6 and np.ptp(lrows)>=20
        right_ok=right.ndim==1 and rrows.ndim==1 and len(right)==len(rrows) and len(right)>=6 and np.ptp(rrows)>=20
        if not left_ok and not right_ok:return dict(available=False,reason='no_supported_observed_boundary',candidates=[])
        if left_ok and right_ok:
            hypotheses=list(combinations(range(self.map.lanes+1),2))
        elif left_ok:
            hypotheses=[(i,None) for i in range(self.map.lanes+1)]
        else:
            hypotheses=[(None,i) for i in range(self.map.lanes+1)]
        if candidate_pairs is not None:
            allowed=set(hypotheses)
            if not candidate_pairs or any(tuple(pair) not in allowed for pair in candidate_pairs):
                raise ValueError('Requested paint hypotheses must match observed sides and static topology')
            hypotheses=list(dict.fromkeys(tuple(pair) for pair in candidate_pairs))
        local={i:self.map.boundary_local(i,station_plan_m) for i in range(self.map.lanes+1)}
        phi,_=self.map.heading_curvature(station_plan_m)
        bound=self.map.lanes*self.map.lane_width_m/2+self.map.lane_width_m
        candidates=[];rejections=[]
        for left_id,right_id in hypotheses:
            context=MapContext(local[left_id] if left_id is not None else None,
                               local[right_id] if right_id is not None else None,0.,self.map.lane_width_m,
                               ('static stored-map paint geometry/topology/width','GT-assisted map localization/station',
                                'simulated yaw-free gravity; no lane offset or road-heading truth',
                                'temporal road-frame prior; visible span is distinct from physical and target lanes'))
            try:
                fit=fit_lane(evidence,calibration,context,gravity_up_body,allow_single_boundary=True,
                             offset_bounds=(-bound,bound),initial_offset_right_m=prior.road_offset_right_m,
                             initial_heading_right_rad=wrap(prior.body_heading_world_right_rad-phi),
                             include_uncertainty=True,clip_to_image=True,max_evaluations=20)
                if not fit['optimizer_success'] or fit['at_bound']:raise ValueError('Unsuccessful or bounded pose hypothesis')
                body=wrap(phi+fit['body_heading_right_rad'])
                pos_error=fit['offset_right_m']-prior.road_offset_right_m
                yaw_error=wrap(body-prior.body_heading_world_right_rad)
                cost=(fit['image_residual_p95_px']/2)**2+(pos_error/max(.05,prior.position_sigma_m))**2+(yaw_error/max(.005,prior.heading_sigma_rad))**2
                fit.update(observed_boundary_ids=dict(left=left_id,right=right_id),body_heading_world_right_rad=body,
                           map_heading_right_rad=phi,association_cost=float(cost),station_plan_m=float(station_plan_m))
                candidates.append(fit)
            except ValueError as error:rejections.append(dict(left=left_id,right=right_id,reason=str(error)))
        candidates.sort(key=lambda c:c['association_cost'])
        if not candidates:return dict(available=False,reason='no_supported_map_hypothesis',candidates=[],rejections=rejections)
        margin=float(candidates[1]['association_cost']-candidates[0]['association_cost']) if len(candidates)>1 else None
        if margin is not None and margin<9.:
            return dict(available=False,reason='ambiguous_boundary_identity',candidates=candidates,rejections=rejections,margin=margin)
        best=candidates[0]
        if best['image_residual_p95_px']>self.pixel_residual_limit_px:
            return dict(available=False,reason='image_model_residual_exceeded',candidates=candidates,rejections=rejections,margin=margin)
        self.last_observed_ids=best['observed_boundary_ids']
        return dict(available=True,reason='observed_paint_identity_with_temporal_prior',pose=best,margin=margin,
                    candidates=candidates,rejections=rejections,qualified_for_control=False)


class TemporalBoundaryAssociator:
    """Retain an established paint identity under a bounded motion prior.

    A retained fit must agree within three-sigma in both pose coordinates and
    have a joint pixel/prior cost<=9. Otherwise perform the full ambiguous-pair
    search. This changes hypothesis evaluation cost, never image observations.
    """
    def __init__(self,lane_map,*,max_hold_s=.2,pixel_residual_limit_px=6.):
        self.map=lane_map
        self.global_associator=BoundaryAssociator(lane_map,pixel_residual_limit_px=pixel_residual_limit_px)
        if not math.isfinite(max_hold_s) or not 0<max_hold_s<=.2:
            raise ValueError('Temporal association hold must remain within control age')
        self.max_hold_s=max_hold_s
        self.last_observed_ids=self.last_capture_time=None

    def fit(self,evidence,calibration,station_plan_m,gravity_up_body,prior):
        prior.validate()
        previous=self.last_observed_ids
        age=evidence.capture_time_s-self.last_capture_time if self.last_capture_time is not None else None
        candidates=None
        if (previous is not None and age is not None and 0<age<=self.max_hold_s and
                6*prior.position_sigma_m<self.map.lane_width_m and 6*prior.heading_sigma_rad<.35):
            left=len(evidence.left_x_px)>=6 and len(evidence.rows_px)>=6 and np.ptp(evidence.rows_px)>=20
            rrows=evidence.rows_px if evidence.right_rows_px is None else evidence.right_rows_px
            right=len(evidence.right_x_px)>=6 and len(rrows)>=6 and np.ptp(rrows)>=20
            pair=(previous['left'] if left else None,previous['right'] if right else None)
            if (left or right) and (not left or pair[0] is not None) and (not right or pair[1] is not None):
                candidates=[pair]
        result=None
        if candidates is not None:
            trial=self.global_associator.fit(evidence,calibration,station_plan_m,gravity_up_body,prior,candidate_pairs=candidates)
            if trial['available']:
                pose=trial['pose']
                if (pose['association_cost']<=9 and
                        abs(pose['offset_right_m']-prior.road_offset_right_m)<=3*prior.position_sigma_m and
                        abs(wrap(pose['body_heading_world_right_rad']-prior.body_heading_world_right_rad))<=3*prior.heading_sigma_rad):
                    result=trial
                    result['reason']='retained_observed_paint_identity_with_bounded_motion_prior'
                    result['association_method']='temporal_retention'
        if result is None:
            result=self.global_associator.fit(evidence,calibration,station_plan_m,gravity_up_body,prior)
            result['association_method']='full_static_map_hypothesis_search'
        if result['available']:
            self.last_observed_ids=result['pose']['observed_boundary_ids']
            self.last_capture_time=evidence.capture_time_s
            result['pose']['association_method']=result['association_method']
        return result
