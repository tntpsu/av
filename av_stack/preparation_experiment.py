"""Explicit source-bound lowering-only development authority; never departure."""
from dataclasses import dataclass
import hashlib,json
from pathlib import Path

from av_stack.signal_experiment import SignalExperiment,base_identity
from behavior.preparation_window import PreparationWindow,POLICY
from behavior.signal_program import KeepSignalProgram

@dataclass(frozen=True)
class PreparationExperiment(SignalExperiment):
    window: PreparationWindow

    def request(self,runtime,owner):
        result=super().request(runtime,owner)
        result['experiment_owner']='signal_and_lowering_only_development'
        return result

    def context(self,runtime,owner,observation):
        from behavior.preparation_window import PreparationContext
        r=runtime.route;o=observation
        section=r.topology.roads[r.estimator.road_id].section(o.station_m)
        origin=section.lanes[self.program.physical_lane].id
        target=section.lanes[self.program.target_lane].id
        horizon=tuple(zip(getattr(owner,'_map_curvature_preview_horizon_distances',()) or (),
                          getattr(owner,'_map_curvature_preview_horizon_signed',()) or ()))
        return PreparationContext(r.estimator.road_id,section,(origin,target),r.lane_cfg,horizon or None)

def load_experiment(route,settings):
    if 'preparation_experiment_path' not in settings:return None
    if (settings['mode']!='shadow' or route.cfg['requested'] is not False or route.cfg['yield_behind'] is not False
        or route.cfg['coordination_mode']!='off' or route.track.get('lane_change_permitted') is not False
        or route.track.get('driver_signal_probe_lane',-1)!=-1):
        raise ValueError('Preparation experiment requires unrequested shadow keep-lane world without native probe')
    raw=Path(settings['preparation_experiment_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=settings['preparation_experiment_sha256']:
        raise ValueError('Preparation experiment manifest changed')
    value=json.loads(raw)
    keys={'schema','partition','scope','case_id','track_sha256','surface_sha256','domain_sha256','model_identity','program','speed_window','speed_policy'}
    if (type(value) is not dict or set(value)!=keys or value['schema']!='response_keep_preparation_experiment_v1'
        or value['partition']!='development' or value['scope']!='signal_and_lowering_only_speed_no_departure'
        or value['speed_policy']!=POLICY or not isinstance(value['case_id'],str) or not value['case_id']):
        raise ValueError('Explicit lowering-only development preparation experiment required')
    if (value['track_sha256']!=route.track_sha256 or value['surface_sha256']!=route.cfg['surface_sha256']
        or value['domain_sha256']!=settings['domain_sha256'] or value['model_identity']!=base_identity(route.config)):
        raise ValueError('Preparation experiment source/model/world identity differs')
    program=KeepSignalProgram.parse(value['program'])
    if (program.physical_lane!=route.initial_spawn or program.lane_count!=route.track.get('lanes')
        or route.initial_spawn!=route.track.get('ego_lane') or program.target_lane!=route.required_lane):
        raise ValueError('Preparation experiment lane geometry differs')
    speed=value['speed_window']
    if type(speed) is not dict or set(speed)!={'start_time_s','end_time_s'}:
        raise ValueError('Explicit speed experiment interval required')
    window=PreparationWindow(program.physical_lane,program.target_lane,**speed)
    if window.end_time_s>program.end_time_s:
        raise ValueError('Speed experiment exceeds bounded program')
    return PreparationExperiment(value['case_id'],settings['preparation_experiment_sha256'],program,window)
