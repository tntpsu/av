"""Controlled full departure; current inputs retained, mutable owners freshly warmed."""
from dataclasses import replace
from pathlib import Path
import json,sys
sys.path.insert(0,str(Path.cwd()))
from tests.test_coordinated_prediction import scene
from behavior.coordinated_prediction import FirstControl
from behavior.coordinated_assessment import ErrorEnvelope
from behavior.coordinated_options import evaluate
from behavior.exit_yield import YieldActor
from av_stack.lane_change_reference import LaneChangePath
D=Path(__file__).resolve().parent;x=json.loads((D/'lead_current_state.json').read_text())
obs,owners=scene();v=x['speed_mps'];t=x['time_s'];s=x['station_m']
for _ in range(100):
    owners['longitudinal'].compute_control(current_speed=v,reference_velocity=v,dt=.05,current_curvature=0.)
    reading=owners['sensor'].read_frame(x['radar'])
    owners['acc'].compute_target_speed(ego_speed=v,free_flow_target=12.,reading=reading,dt=1/30)
obs=replace(obs,time_s=t,station_m=s,speed_mps=v,actors=tuple(YieldActor(**a) for a in x['actors']),
    path=LaneChangePath.minimum_jerk(s,0.,3.6,61.76562657973865,1,2,design_speed_mps=12.,t0=t),
    cap_mps=None,cap_accel_mps2=0.,selected_lead_id=None,
    first_control=FirstControl(**x['first_control']),
    command_history=tuple(replace(c,time_s=t-.25+i*.05) for i,c in enumerate(obs.command_history)))
r=evaluate(dict(input=obs,owners=owners),
    envelope=ErrorEnvelope(12,.1,.4,0,1.2,0,1,.05,0,.15,.01),
    lateral_bound_m=.293,deadline_station_m=700.,crossing_permitted=True)
print(json.dumps(dict(scope=x['scope'],primary=r['primary'],recovery=r['recovery']),indent=2))
