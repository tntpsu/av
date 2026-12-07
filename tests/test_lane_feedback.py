from copy import deepcopy
import math
import numpy as np
import pytest
from perception.lane_association import LaneMap
from av_stack.lane_feedback import control_view,model_from_snapshot,path_point,SOURCE
from tests.test_lane_association import road


def snapshot(d=3.6,body=0.,course=0.):
    return dict(local_candidate_eligible=True,state=dict(time_s=10.,road_offset_right_m=d,
        body_heading_world_right_rad=body,course_heading_world_right_rad=course))


@pytest.mark.parametrize('d,body,course',[(3.6,0.,0.),(2.8,-.12,-.11),(1.,-.15,-.14),(0.,0.,0.),(1.,.15,.14)])
def test_raw_lane_heading_pose_siblings_cannot_affect_control_projection(d,body,course):
    lane_map=LaneMap(road());snap=snapshot(d,body,course)
    raw=dict(speed=10.,angularVelocity=dict(y=.01),groundTruthLaneCount=99,
        groundTruthLaneWidthM=7.,groundTruthSelectedLaneIndex=0,headingDeltaDeg=180.,
        courseDeltaDeg=-180.,bodySlipDeg=90.,roadFrameLateralOffset=1000.,
        ground_truth_lane_center_x_at_car=-200.,groundTruthLaneCenterXLookahead=300.,
        vehicleFrameLookaheadOffset=400.,rotation=dict(x=1.,y=0.,z=0.,w=0.),
        position=dict(x=1000.,y=1000.,z=1000.),cameraForwardX=-9.,cameraPositionY=88.,
        oraclePoints=[[500,500]],rightLaneFiducialsWorldXYZ=[99],
        gtLaneLeaderGapM=[30.,40.,50.],gtLaneFollowerGapM=[60.,70.,80.])
    a,model=control_view(raw,snap,lane_map,20.,[0.,1.,0.],2,1,True)
    poisoned={k:(deepcopy(v) if k in ['speed','angularVelocity','gtLaneLeaderGapM','gtLaneFollowerGapM'] else None) for k,v in raw.items()}
    b,_=control_view(poisoned,snap,lane_map,20.,[0.,1.,0.],2,1,True)
    assert a==b
    assert model.source==SOURCE and model.road_frame_lateral_offset_m==d
    assert model.target_lane_index==1 and model.ego_lane_index==2
    assert a['_lane_feedback_source']==SOURCE
    assert a['gtLaneFollowerGapM']==[60.,70.,80.]
    assert 'cameraForwardX' not in a and 'oraclePoints' not in a
    assert a['headingDeltaDeg']==pytest.approx(math.degrees(body))
    assert a['courseDeltaDeg']==pytest.approx(math.degrees(course))


def test_estimated_position_and_heading_positive_controls_reach_pose_and_reference():
    lane_map=LaneMap(road())
    a,_=control_view({},snapshot(),lane_map,20.,[0.,1.,0.],2)
    b,_=control_view({},snapshot(3.7,.02,.01),lane_map,20.,[0.,1.,0.],2)
    assert b['position']['x']-a['position']['x']==pytest.approx(.1)
    assert b['headingDeltaDeg']!=a['headingDeltaDeg']
    assert b['vehicleFrameLookaheadOffset']<a['vehicleFrameLookaheadOffset']
    p=path_point(lane_map,20.,6.,3.6,.02,3.7)
    assert p['x']==b['vehicleFrameLookaheadOffset']
    assert p['heading']==pytest.approx(-.02)


def test_unavailable_camera_never_constructs_a_truth_backed_view():
    with pytest.raises(ValueError,match='truth fallback is forbidden'):
        control_view(dict(roadFrameLateralOffset=3.6),dict(local_candidate_eligible=False,state=None),LaneMap(road()),20.,[0.,1.,0.],2)


def test_static_topology_and_planner_intent_are_separate_from_observed_body_lane():
    lane_map=LaneMap(road());model=model_from_snapshot(snapshot(2.8,-.12,-.11),lane_map,2,1,True)
    assert model.physical_lane_index==2 and model.target_lane_index==1
    assert model.target_cross_track_m==pytest.approx(2.8)
    assert model.lane_change_permitted
