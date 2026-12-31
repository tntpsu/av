"""Bounded keep-lane development request, shared by live and private owners."""
from dataclasses import dataclass, replace
from behavior.signal_program import finite

POLICY = 'existing_exit_yield_current_kinematics_schema0'

@dataclass(frozen=True)
class PreparationWindow:
    physical_lane: int
    target_lane: int
    start_time_s: float
    end_time_s: float

    def __post_init__(self):
        if (type(self.physical_lane) is not int or self.physical_lane < 0
            or type(self.target_lane) is not int or self.target_lane < 0
            or abs(self.target_lane-self.physical_lane) != 1
            or not finite(self.start_time_s) or not finite(self.end_time_s)
            or not 0 <= self.start_time_s < self.end_time_s):
            raise ValueError('Bounded adjacent keep-lane preparation required')

    def active(self,time_s):
        if not finite(time_s) or time_s < 0:
            raise ValueError('Finite native preparation time required')
        return self.start_time_s <= time_s < self.end_time_s

    def apply(self,observation):
        if (observation.current_lane != self.physical_lane
            or observation.target_lane != self.target_lane or observation.changing
            or observation.desired_speed_schema != 0):
            raise ValueError('Preparation experiment cannot depart or consume private preferences')
        return replace(observation,requested=bool(observation.requested and self.active(observation.time_s)))

    def actors(self,observation,predicted):
        # The physical conditional driver owns its evolving preference. The
        # ego gap-search owner sees only current kinematics and declared bases,
        # exactly as it does in the live ResponseYieldRuntime.
        bases={a.id:a.desired_speed_mps for a in observation.actors}
        if len(bases) != len(predicted) or set(bases) != {a.id for a in predicted}:
            raise ValueError('Complete preparation actor identity required')
        return tuple(replace(a,desired_speed_mps=bases[a.id]) for a in predicted)

@dataclass(frozen=True)
class PreparationContext:
    road_id: str
    section: object
    sequence: tuple
    lane_cfg: object
    kappa_horizon: tuple | None

    def apply(self,observation):
        from behavior.route_intent import RouteObservation,preparation_budget
        o=observation
        source=RouteObservation(o.time_s,self.road_id,self.sequence[0],o.station_m,o.speed_mps,
            max(o.speed_mps,o.free_flow_mps),'camera_lane_map_context','assisted_gnss_map_station',kappa_horizon=self.kappa_horizon)
        budget=preparation_budget(source,self.section,self.sequence,self.lane_cfg)
        return replace(o,supported=bool(o.supported and budget is not None),
            required_lane_distance_m=budget['lane_sequence_distance_m'] if budget is not None else 0.)
