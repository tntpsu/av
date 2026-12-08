"""Multi-road image/paint hypotheses; no controller or moving-state authority.

A coordinate chart and route intent are distinct from observed paint identity.
The original observation epoch is preserved across all hypotheses. Station
covariance and physical controller qualification remain external, open gates.
"""
from itertools import permutations
from dataclasses import replace
import math
import numpy as np
from perception.lane_association import AssociationPrior,wrap
from perception.lane_geometry import MapContext,fit_lane,project
from perception.junction_paint import readonly
from perception.junction_bounds import PixelSupportBound,hypothesis_possible

COST_LIMIT=9.
PAINT_LIMIT_PX=6.


def visible_segment_distance(points,pixel_paths):
    """Distances to actual connected paint pieces, never to a gap chord."""
    points=np.asarray(points,float)
    if points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all():raise ValueError('Invalid observed image points')
    minimum=np.full(len(points),np.inf)
    starts=[];ends=[]
    for path in pixel_paths:
        path=np.asarray(path,float)
        if len(path)<2:continue
        a,b=path[:-1],path[1:]
        valid=np.isfinite(a).all(axis=1)&np.isfinite(b).all(axis=1)
        starts.append(a[valid]);ends.append(b[valid])
    if not starts:return minimum
    a,b=np.concatenate(starts),np.concatenate(ends);delta=b-a
    length=np.sum(delta*delta,axis=1);valid=length>1e-12
    a,delta,length=a[valid],delta[valid],length[valid]
    # Bound temporary storage while computing the same independent segments.
    # Concatenation never joins one visible piece to the next across a gap.
    for point_start in range(0,len(points),1024):
        selected=points[point_start:point_start+1024];best=np.full(len(selected),np.inf)
        for start in range(0,len(a),128):
            origin=a[start:start+128];direction=delta[start:start+128];denom=length[start:start+128]
            relative=selected[:,None,:]-origin[None,:,:]
            fraction=np.clip(np.sum(relative*direction[None,:,:],axis=2)/denom,0.,1.)
            error=relative-fraction[:,:,None]*direction[None,:,:]
            best=np.minimum(best,np.min(np.sqrt(np.sum(error*error,axis=2)),axis=1))
        minimum[point_start:point_start+len(selected)]=best
    return minimum



class JunctionBoundaryAssociator:
    """Image hypothesis generator using the existing camera geometry fitter.

    No temporal state, route request, traffic table or steering writer is read.
    Identity ambiguity keeps the result unavailable and all candidates visible.
    Even a unique fit is never marked qualified for controller feedback.
    """
    def __init__(self,visible_map):
        self.map=visible_map

    def fit(self,evidence,calibration,chart_road_id,station_plan_m,gravity_up_body,prior:AssociationPrior,*,retain_partial_identity_pose=False):
        return self._fit(evidence,calibration,chart_road_id,station_plan_m,gravity_up_body,prior,
                         retain_partial_identity_pose=retain_partial_identity_pose,_support=None,_prediction_cache={})

    def _fit(self,evidence,calibration,chart_road_id,station_plan_m,gravity_up_body,prior,*,retain_partial_identity_pose=False,_support,_prediction_cache):
        prior.validate();calibration.validate()
        curve=self.map.network.curves[chart_road_id];frame=curve.frame(station_plan_m)
        left=np.asarray(evidence.left_x_px,float);right=np.asarray(evidence.right_x_px,float)
        ly=np.asarray(evidence.rows_px,float);ry=ly if evidence.right_rows_px is None else np.asarray(evidence.right_rows_px,float)
        supported=lambda x,y:x.ndim==y.ndim==1 and len(x)==len(y) and len(x)>=6 and np.isfinite(x).all() and np.isfinite(y).all() and np.ptp(y)>=20
        left_ok,right_ok=supported(left,ly),supported(right,ry)
        base=dict(qualified_for_control=False,road_membership_verified=False,station_covariance_qualified=False,
            observation_frame_id=evidence.frame_id,observation_capture_time_s=evidence.capture_time_s,chart_road_id=chart_road_id,
            station_plan_m=float(station_plan_m),candidates=[],rejections=[],partial_pose_candidates=[])
        if not left_ok and not right_ok:return dict(base,available=False,reason='no_supported_observed_boundary')
        if _support is None:
            local={bid:self.map.local_paths(bid,chart_road_id,station_plan_m) for bid in self.map.boundaries}
            local={bid:paths for bid,paths in local.items() if paths}
            concatenated={bid:readonly(np.concatenate(paths)) for bid,paths in local.items()}
            _support=(local,concatenated)
        else:
            local,concatenated=_support
        if len(local)>16:raise ValueError('Too many visible boundaries for the bounded research matcher')
        hypotheses=list(permutations(local,2)) if left_ok and right_ok else [(bid,None) if left_ok else (None,bid) for bid in local]
        layout=list(curve.road.section(station_plan_m).layout(station_plan_m).values());nominal=min(width for _,width in layout if width>0)
        edge_left=layout[0][0]-layout[0][1]/2;edge_right=layout[-1][0]+layout[-1][1]/2
        bounds=(min(edge_left,prior.road_offset_right_m-3*prior.position_sigma_m),max(edge_right,prior.road_offset_right_m+3*prior.position_sigma_m))
        candidates=[];rejections=[]
        try:
            bound=PixelSupportBound(calibration,gravity_up_body,prior,frame.heading_right_rad,bounds,cost_limit=COST_LIMIT,pixel_limit=PAINT_LIMIT_PX)
        except ValueError:
            # Preserve the fitter's existing invalid-sensor rejection path.
            # A failed bound never supplies permission to skip a hypothesis.
            bound=None
        possible={bid:{'left':(bound.possible(points,np.column_stack([left,ly])) if bound is not None else np.ones(len(left),bool)) if left_ok else np.array([],bool),
                       'right':(bound.possible(points,np.column_stack([right,ry])) if bound is not None else np.ones(len(right),bool)) if right_ok else np.array([],bool)} for bid,points in concatenated.items()}
        for left_id,right_id in hypotheses:
            if not hypothesis_possible(possible[left_id]['left'] if left_id else [],possible[right_id]['right'] if right_id else [],pixel_limit=PAINT_LIMIT_PX):
                rejections.append(dict(left=left_id,right=right_id,reason='Outside certified prior/pixel support bound'))
                continue
            points=lambda bid:concatenated[bid] if bid is not None else None
            context=MapContext(points(left_id),points(right_id),0.,nominal,
                ('source-bound visible network paint','declared assisted chart/station','uncertain temporal pose prior','simulated yaw-free gravity','no road membership or station-covariance qualification'))
            try:
                fit=fit_lane(evidence,calibration,context,gravity_up_body,allow_single_boundary=True,offset_bounds=bounds,
                    initial_offset_right_m=prior.road_offset_right_m,initial_heading_right_rad=wrap(prior.body_heading_world_right_rad-frame.heading_right_rad),
                    include_uncertainty=True,clip_to_image=True,max_evaluations=20,prediction_cache=_prediction_cache,centered_pose=True,analytic_pose_jacobian=True)
                if not fit['optimizer_success'] or fit['at_bound']:raise ValueError('Unsuccessful or bounded pose hypothesis')
                # The shared fitter may interpolate its provisional model. A
                # candidate cannot be accepted using that interpolation across
                # an actual paint opening: verify disconnected support here.
                residual=[]
                for bid,x,y in ((left_id,left,ly),(right_id,right,ry)):
                    if bid is None:continue
                    pixels=[project(p,calibration,gravity_up_body,fit['offset_right_m'],fit['body_heading_right_rad']) for p in local[bid]]
                    residual.extend(visible_segment_distance(np.column_stack([x,y]),pixels))
                p95=float(np.percentile(residual,95))
                if not math.isfinite(p95) or p95>PAINT_LIMIT_PX:raise ValueError('Observed pixels lack visible paint support')
                body=wrap(frame.heading_right_rad+fit['body_heading_right_rad'])
                cost=(p95/2)**2+((fit['offset_right_m']-prior.road_offset_right_m)/max(.05,prior.position_sigma_m))**2+(wrap(body-prior.body_heading_world_right_rad)/max(.005,prior.heading_sigma_rad))**2
                if cost>COST_LIMIT:raise ValueError('Joint prior/image support cost exceeded')
                fit.update(observed_boundary_ids=dict(left=left_id,right=right_id),body_heading_world_right_rad=body,
                    visible_paint_residual_p95_px=p95,association_cost=float(cost),qualified_for_control=False,
                    road_membership_verified=False,observation_frame_id=evidence.frame_id,observation_capture_time_s=evidence.capture_time_s)
                candidates.append(fit)
            except ValueError as error:rejections.append(dict(left=left_id,right=right_id,reason=str(error)))
        candidates.sort(key=lambda fit:fit['association_cost']);base.update(candidates=candidates,rejections=rejections)
        if not candidates:
            if retain_partial_identity_pose and left_ok and right_ok:
                partial=[]
                for anchored in ('left','right'):
                    if anchored=='left':single=replace(evidence,right_x_px=np.array([]),right_rows_px=np.array([]));other='right';observed=np.column_stack([right,ry])
                    else:single=replace(evidence,rows_px=np.array([]),left_x_px=np.array([]),right_rows_px=ry);other='left';observed=np.column_stack([left,ly])
                    # Reuse exactly the same single-boundary fit and limits.
                    # It cannot recurse into this branch with only one side.
                    single_result=self._fit(single,calibration,chart_road_id,station_plan_m,gravity_up_body,prior,_support=_support,_prediction_cache=_prediction_cache)
                    for candidate in single_result['candidates']:
                        distances={}
                        for bid,paths in local.items():
                            pixels=[project(path,calibration,gravity_up_body,candidate['offset_right_m'],candidate['body_heading_right_rad']) for path in paths]
                            distances[bid]=visible_segment_distance(observed,pixels)
                        # Diagonal gore paint can explain an unresolved observed
                        # side, but can never anchor a lane/pose hypothesis.
                        # Apply the same measured-pixel support and joint cost.
                        nonboundary={}
                        for identity in self.map.nonboundary_paint:
                            paths=self.map.local_paths(identity,chart_road_id,station_plan_m)
                            if not paths:continue
                            pixels=[project(path,calibration,gravity_up_body,candidate['offset_right_m'],candidate['body_heading_right_rad']) for path in paths]
                            nonboundary[identity]=visible_segment_distance(observed,pixels)
                        residual=np.min(np.array(list(distances.values())+list(nonboundary.values())),axis=0)
                        p95=float(np.percentile(residual,95));cost=candidate['association_cost']+(p95/2)**2
                        if not math.isfinite(p95) or p95>PAINT_LIMIT_PX or cost>COST_LIMIT:continue
                        retained=dict(candidate)
                        retained.update(observed_boundary_sides=[anchored],inferred_boundary_sides=[],
                            input_observed_boundary_sides=['left','right'],input_observed_support_points=len(left)+len(right),
                            observation_contract='partial_identity_pose_v1',
                            unresolved_boundary_sides=[other],covariance_measurement_sides=[anchored],
                            unresolved_side_residual_p95_px=p95,association_cost=float(cost),
                            possible_unresolved_boundary_ids={bid:int(np.count_nonzero(d<=6)) for bid,d in distances.items() if np.any(d<=6)},
                            possible_unresolved_nonboundary_paint_ids={bid:int(np.count_nonzero(d<=6)) for bid,d in nonboundary.items() if np.any(d<=6)},
                            qualified_for_control=False,road_membership_verified=False)
                        partial.append(retained)
                partial.sort(key=lambda fit:fit['association_cost']);base['partial_pose_candidates']=partial
                if partial:return dict(base,available=False,reason='visible_pose_candidates_identity_unresolved')
            return dict(base,available=False,reason='no_supported_visible_paint_hypothesis')
        margin=candidates[1]['association_cost']-candidates[0]['association_cost'] if len(candidates)>1 else None
        if margin is not None and margin<9:return dict(base,available=False,reason='ambiguous_visible_boundary_identity',margin=float(margin))
        return dict(base,available=True,reason='unique_visible_paint_hypothesis',pose=candidates[0],margin=margin)
