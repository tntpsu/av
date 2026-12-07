"""Explicit camera/map projection into the legacy controller's signal slots.

Raw bridge state is retained separately for scoring and localization. Values in
this view are estimates/map context even where a historical API calls them GT.
No lateral truth sibling is forwarded to a controller or planning guard.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation
from perception.lane_geometry import body_rotation
from perception.lane_state import wrap_angle
from av_stack.lane_model import LaneModel

SOURCE='camera_lane_map_context'


def _forbidden(key):
    normalized=''.join(c for c in key.lower() if c.isalnum())
    if normalized.startswith('groundtruth'):
        return True
    if normalized in {'headingdeltadeg','coursedeltadeg','bodyslipdeg','roadframelateraloffset',
                      'vehicleframelookaheadoffset','position','rotation','worldposition','vehicleposition',
                      'globalposition','eulerangles','worldyaw','yaw','heading'}:
        return True
    if ('velocity' in normalized and normalized != 'angularvelocity') or 'oracle' in normalized or 'fiducial' in normalized:
        return True
    if normalized.startswith('camera') and normalized not in {'camerahorizontalfov','camerafieldofview',
            'cameraaspect','cameraposy','cameraimagewidth','cameraimageheight'}:
        return True
    return False


def model_from_snapshot(snapshot,lane_map,spawn_lane,target_lane=None,permitted=False):
    if not snapshot.get('local_candidate_eligible') or snapshot.get('state') is None:
        raise ValueError('Camera lane state unavailable; truth fallback is forbidden')
    state=snapshot['state']
    target=spawn_lane if target_lane is None else int(target_lane)
    if not 0<=target<lane_map.lanes:
        raise ValueError('Target outside static lane topology')
    return LaneModel(lane_map.lanes,lane_map.lane_width_m,spawn_lane,target,
                     float(state['road_offset_right_m']),SOURCE,bool(permitted))


def path_point(lane_map,station,distance,target_offset,body_yaw,road_offset,path=None,path_station=None):
    """Mapped target path point and tangent in the estimated planar body frame."""
    origin,right,_=lane_map.frame(station)
    origin=origin+right*road_offset
    future=station+distance
    if not lane_map.closed:future=float(np.clip(future,0,lane_map.plan[-1]))
    center,right,_=lane_map.frame(future)
    offset=target_offset;path_heading=0.;path_curvature=0.
    if path is not None and path_station is not None:
        offset=path.offset(path_station+distance)
        if path.active(path_station+distance):
            path_heading=path.heading_rad(path_station+distance)
            path_curvature=path.curvature(path_station+distance)
    delta=center+right*offset-origin
    right_body=np.array([math.cos(body_yaw),0.,-math.sin(body_yaw)])
    forward_body=np.array([math.sin(body_yaw),0.,math.cos(body_yaw)])
    heading,curvature=lane_map.heading_curvature(future)
    return dict(x=float(np.dot(delta,right_body)),y=float(np.dot(delta,forward_body)),
                heading=wrap_angle(heading+path_heading-body_yaw),curvature=curvature+path_curvature)


def control_view(raw,snapshot,lane_map,station,gravity,spawn_lane,target_lane=None,permitted=False,preview_m=6.,forward_sign=1.):
    model=model_from_snapshot(snapshot,lane_map,spawn_lane,target_lane,permitted)
    state=snapshot['state'];body=state['body_heading_world_right_rad']
    center,right,grade=lane_map.frame(station)
    position=center+right*model.road_frame_lateral_offset_m+np.array([0.,.797,0.])
    quaternion=Rotation.from_matrix(body_rotation(gravity,body)).as_quat()
    if forward_sign not in (-1., 0., 1.):
        raise ValueError('Explicit own forward/reverse sign required')
    view={k:v for k,v in raw.items() if not _forbidden(k)}
    speed=float(raw.get('speed', 0.)) / math.sqrt(1 + grade * grade)
    course=state['course_heading_world_right_rad']
    velocity=forward_sign*speed*np.array([math.sin(course),grade,math.cos(course)])
    view['velocity']=dict(zip('xyz',map(float,velocity)))
    view['angularVelocity']={'y':raw.get('angularVelocity',{}).get('y')}

    point=path_point(lane_map,station,preview_m,model.center_offset(model.target_lane_index),body,
                     model.road_frame_lateral_offset_m)
    heading,curvature=lane_map.heading_curvature(station)
    e=model.target_cross_track_m
    view.update(position=dict(zip('xyz',map(float,position))),rotation=dict(zip('xyzw',map(float,quaternion))),
        roadFrameLateralOffset=model.road_frame_lateral_offset_m,
        headingDeltaDeg=math.degrees(wrap_angle(body-heading)),
        courseDeltaDeg=math.degrees(wrap_angle(state['course_heading_world_right_rad']-heading)),
        bodySlipDeg=math.degrees(wrap_angle(body-state['course_heading_world_right_rad'])),
        groundTruthLaneCount=model.lane_count,groundTruthLaneWidthM=model.lane_width_m,
        groundTruthEgoLaneIndex=model.ego_lane_index,groundTruthSelectedLaneIndex=model.target_lane_index,
        groundTruthLaneChangePermitted=model.lane_change_permitted,
        groundTruthSelectedLaneCenterOffsetRoadFrame=model.center_offset(model.target_lane_index),
        groundTruthEgoLaneCenterOffsetRoadFrame=model.center_offset(model.ego_lane_index),
        groundTruthSelectedLaneCrossTrackRoadFrameAtCar=e,
        groundTruthEgoLaneCrossTrackRoadFrameAtCar=model.cross_track_to(model.ego_lane_index),
        groundTruthLaneCenterXAtCar=-e/max(.2,math.cos(body-heading)),
        groundTruthEgoLaneCenterXAtCar=-model.cross_track_to(model.ego_lane_index)/max(.2,math.cos(body-heading)),
        groundTruthLaneCenterXLookahead=point['x'],groundTruthLaneCenterX=point['x'],
        groundTruthLookaheadDistance=float(preview_m),vehicleFrameLookaheadOffset=point['x'],
        groundTruthPathCurvature=curvature,groundTruthDesiredHeading=math.degrees(heading),
        groundTruthLeftLaneLineX=point['x']-model.lane_width_m/2,
        groundTruthRightLaneLineX=point['x']+model.lane_width_m/2,
        roadGrade=math.atan(grade),road_grade=math.atan(grade),
        _lane_feedback_source=SOURCE,_lane_feedback_physics_time_s=state['time_s'],
        _lane_feedback_body_yaw_rad=body,
        _lane_feedback_slot_contract='legacy names; every lateral/heading/pose slot estimated from camera and static map')
    return view,model


def recording_view(raw, control):
    """Raw independent sensor truth plus actual longitudinal-controller outputs.

    This copy is for the recorder only and never returns to a controller. Every
    pose/heading/lateral field stays raw for independent physical grading.
    """
    recorded = dict(raw)
    recorded.update((key, value) for key, value in control.items() if key.startswith('acc_'))
    return recorded
