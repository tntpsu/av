"""Opt-in adapter from admitted lane state to record-only route observations."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

import yaml

from av_stack.road_topology import RoadTopology
from behavior.lane_change import LaneChangeConfig
from behavior.route_intent import PassiveRouteIntent, RouteObservation, TrafficCoverage
from physics_clock_contract import parse_physics_clock


def resolved_route_config(config):
    raw = deepcopy(((config.get('behavior') or {}).get('route_intent') or {}))
    if isinstance(raw,dict) and raw.get('mode')=='exit':
        from route_execution_contract import resolved_exit_config
        return resolved_exit_config(raw)
    if not isinstance(raw, dict) or set(raw) - {'enabled', 'mode', 'connection_id'}:
        raise ValueError('Unknown route-intent configuration')
    raw.setdefault('enabled', False)
    raw.setdefault('mode', 'passive')
    if type(raw['enabled']) is not bool or raw['mode'] != 'passive':
        raise ValueError('Route intent supports only explicit passive mode')
    if raw['enabled'] and not isinstance(raw.get('connection_id'), str):
        raise ValueError('Enabled route intent requires a connection ID')
    return raw


class RouteIntentRecorder:
    def __init__(self, config, track_yaml_path):
        self.config = resolved_route_config(config)
        if not self.config['enabled']:
            raise ValueError('Disabled route intent must not construct a recorder')
        if not track_yaml_path:
            raise ValueError('Passive route intent requires the explicit loaded track YAML')
        with Path(track_yaml_path).open() as handle:
            track = yaml.safe_load(handle)
        if not isinstance(track, dict) or not track.get('route_topology'):
            raise ValueError('Passive route intent requires declared track topology')
        self.topology = RoadTopology.from_track(track)
        if not self.topology.supports_uniform_root(track):
            raise ValueError('Live topology transitions await renderer/observer frame support')
        observer = ((config.get('perception') or {}).get('lane_feedback') or {}).get('observer') or {}
        # Reuse the existing freshness owner; this is not a new sensor timeout.
        from perception.lane_state import ObserverSettings
        settings = ObserverSettings(**observer)
        self.monitor = PassiveRouteIntent(self.topology, self.config['connection_id'],
                                         LaneChangeConfig.from_config(config),
                                         max_input_age_s=settings.max_unobserved_s)
        if self.monitor.connection.from_road != self.topology.root_road_id:
            raise ValueError('Live passive observation is limited to the current root road')

    def snapshot(self):
        return self.topology.snapshot()

    def observe(self, owner, command, raw):
        """Read after command send; never modify owner/controller/command/raw state."""
        feedback = (command.get('_command_trace_context') or {}).get('feedback') or {}
        if (feedback.get('effective_source') != 'camera_lane_map_context' or
                not feedback.get('local_candidate_eligible') or not feedback.get('controller_ready')):
            return self.monitor.unavailable('camera_lane_feedback_unavailable')
        state = feedback.get('state') or {}
        try:
            now = float(state['time_s'])
            station = float(owner._track_odometer_m)
            road = self.topology.roads[self.topology.root_road_id]
            section = road.section(station)
            model = owner._lane_model
            if (type(model.physical_lane_index) is not int or not 0 <= model.physical_lane_index < len(section.lanes)
                    or model.lane_count != len(section.lanes)):
                return self.monitor.unavailable('camera_lane_identity_unavailable')
            lane = section.lanes[model.physical_lane_index].id
            if model.source != 'camera_lane_map_context':
                return self.monitor.unavailable('camera_lane_model_unavailable')
            traffic_source = (((owner.config.get('behavior') or {}).get('lane_change') or {}).get('traffic_source'))
            coverage = TrafficCoverage()
            if traffic_source == 'gt_lane_table':
                keys = ('gtLaneLeaderGapM', 'gtLaneLeaderSpeedMps', 'gtLaneFollowerGapM', 'gtLaneFollowerSpeedMps')
                complete = all(isinstance(raw.get(k), list) and len(raw[k]) == model.lane_count
                               and all(math.isfinite(float(v)) for v in raw[k]) for k in keys)
                clock = parse_physics_clock(raw.get('physicsClockJson'), expected_kind='vehicle',
                                            expected_unity_frame_count=raw.get('unityFrameCount'))
                if complete and clock.clock is not None and clock.clock.pose_clock_supported:
                    # Coverage is assisted, while a route-specific clear gap has
                    # not been assessed by an executor. Empty tables are not a
                    # declaration of sensor-based rear coverage.
                    coverage = TrafficCoverage('gt_lane_table', clock.clock.physics_time_s, True, True, True, 'unknown')
            speed = float(raw.get('speed', 0.0))
            configured = float((owner.config.get('trajectory') or {}).get('target_speed', speed))
            distances = getattr(owner, '_map_curvature_preview_horizon_distances', None)
            curvature = getattr(owner, '_map_curvature_preview_horizon_signed', None)
            horizon = None
            if distances is not None and curvature is not None and len(distances) == len(curvature) and len(distances):
                horizon = tuple((float(d), float(k)) for d, k in zip(distances, curvature))
            if horizon is None:
                return self.monitor.unavailable('mapped_curve_budget_unavailable')
            return self.monitor.step(RouteObservation(
                time_s=now, road_id=self.topology.root_road_id, lane_id=lane,
                station_m=station, speed_mps=speed, design_speed_mps=max(speed, configured),
                lane_feedback_source='camera_lane_map_context', position_source='assisted_gnss_map_station',
                road_frame_verified=False, traffic=coverage, kappa_horizon=horizon))
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            return self.monitor.unavailable(f'invalid_route_observation:{exc}')

    def observe_json(self, owner, command, raw):
        return json.dumps(self.observe(owner, command, raw), separators=(',', ':'), allow_nan=False)
