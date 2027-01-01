from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest,yaml
from scipy.spatial.transform import Rotation
import causal_grader_ground as grader
from av_stack.road_network import RoadNetwork

def scene(height=.8,lateral=0.,station=400.):
    C=Path(__file__).resolve().parent/'repo'
    network=RoadNetwork.from_track(yaml.safe_load((C/'tracks/exits/o4_follower_abort.yml').read_text()))
    root=network.curves[network.topology.root_road_id];frame=root.frame(min(station,root.road.length_m))
    point=np.asarray(frame.point)+lateral*np.asarray(frame.right)+np.array([0.,height,0.])
    if station>root.road.length_m:point+=(station-root.road.length_m)*np.asarray(frame.tangent)
    heading=np.arctan2(frame.tangent[0],frame.tangent[2])
    rotation=Rotation.from_euler('y',heading).as_quat()
    recording={'vehicle/position':np.asarray([point]),'vehicle/rotation':np.asarray([rotation])}
    return recording,network,1,{'safety':{'car_width':1.9}}

@pytest.mark.parametrize('height,station',[(.1,400.),(.8,400.),(.8,1204.)])
def test_actual_body_height_does_not_erase_a_contained_ground_footprint(height,station):
    assert grader.origin_contains_body(*scene(height=height,station=station))

@pytest.mark.parametrize('lateral',[1.,2.5,3.6])
def test_any_corner_outside_origin_lane_still_fails(lateral):
    assert grader.origin_contains_body(*scene(lateral=lateral)) is False

def test_longitudinally_outside_the_original_chart_still_fails():
    assert grader.origin_contains_body(*scene(station=1300.)) is False

def test_unknown_pose_cannot_be_made_valid_by_height_projection():
    recording,network,lane,cfg=scene();recording['vehicle/position'][0,1]=np.nan
    assert grader.origin_contains_body(recording,network,lane,cfg) is False

def test_unsupported_chart_is_not_a_completed_return():
    def outside(*a):raise ValueError('No perpendicular foot')
    root=SimpleNamespace(project=outside,road=SimpleNamespace(length_m=1000.))
    network=SimpleNamespace(topology=SimpleNamespace(root_road_id='main'),curves={'main':root})
    recording={'vehicle/position':np.array([[0.,0.,0.]]),'vehicle/rotation':np.array([[0.,0.,0.,1.]])}
    assert grader.origin_contains_body(recording,network,1,{'safety':{'car_width':1.9}}) is False
