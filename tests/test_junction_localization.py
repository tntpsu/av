from pathlib import Path
import numpy as np
import pytest
import yaml
from av_stack.road_network import RoadNetwork
from perception.junction_localization import assisted_station

@pytest.fixture
def curve():
    return RoadNetwork.from_track(yaml.safe_load((Path(__file__).parent/'fixtures/o4_road_network_geometry.yml').read_text())).curves['main']

def observe(curve,point):
    return assisted_station(curve,point[[0,2]],1.,7,sigma_m=.001,uncertainty_model='native_float_projection_bound')

@pytest.mark.parametrize('station,offset',[(850.,3.6),(1050.,3.62),(1080.,-3.6)])
def test_gnss_adapter_returns_only_analytic_station_without_lateral_pose(curve,station,offset):
    p=curve.world_point(station,offset);o=observe(curve,p)
    o.validate()
    assert o.station_m==pytest.approx(station,abs=1e-9)
    assert set(vars(o))=={'time_s','frame_id','source_road_id','station_m','sigma_m','source','uncertainty_model'}
    p2=curve.world_point(station,offset+.4)
    assert observe(curve,p2).station_m==pytest.approx(station,abs=1e-9)

def test_localization_cannot_claim_precision_beyond_native_float_input(curve):
    with pytest.raises(ValueError,match='precision'):observe(curve,np.array([1e8,3,1e8]))

def test_localization_rejects_missing_and_outside_chart_samples(curve):
    with pytest.raises(ValueError):observe(curve,np.array([np.nan,3,0]))
    p=curve.world_point(0,0)-10*curve.frame(0).tangent
    with pytest.raises(ValueError):observe(curve,p)
