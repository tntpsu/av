"""Source-bound signal-only experiment; no lateral or speed authority."""
from copy import deepcopy
from dataclasses import dataclass
import hashlib,json,math
from pathlib import Path

from behavior.signal_program import KeepSignalProgram

def base_identity(config):
    from behavior.coordination_evidence import model_identity
    cfg=deepcopy(config)
    response=cfg['behavior']['route_intent']['response_prediction']
    response.pop('signal_experiment_path',None)
    response.pop('signal_experiment_sha256',None)
    response.pop('preparation_experiment_path',None)
    response.pop('preparation_experiment_sha256',None)
    response.pop('departure_experiment_path',None)
    response.pop('departure_experiment_sha256',None)
    response.pop('return_experiment_path',None)
    response.pop('return_experiment_sha256',None)
    return model_identity(cfg)

@dataclass(frozen=True)
class SignalExperiment:
    case_id: str
    sha256: str
    program: KeepSignalProgram

    def source_valid(self,runtime,owner):
        p=self.program
        snap=getattr(owner,'_camera_lane_snapshot',None) or {}
        model=getattr(owner,'_lane_model',None)
        decision=getattr(owner,'_lane_change_decision',None)
        now=snap.get('input_physics_time_s');deadline=snap.get('feedback_deadline_physics_s')
        # The current camera/control source owns our planned intention. A
        # background response observation may lag; it cannot turn that valid
        # intention into an explicit fresh cancellation. Prediction remains
        # independently source-bound and never gains departure authority.
        return (type(now) in (int,float) and math.isfinite(now) and now>=0
            and snap.get('local_candidate_eligible') is True
            and snap.get('physical_lane_index')==p.physical_lane
            and getattr(model,'physical_lane_index',None)==p.physical_lane
            and getattr(model,'target_lane_index',None)==p.physical_lane
            and getattr(model,'lane_count',None)==p.lane_count
            and getattr(model,'lane_change_permitted',None) is False
            and getattr(decision,'state','keep') in ('keep','keeping')
            and getattr(owner,'_lane_change_path',None) is None
            and runtime.route.estimator.road_id==runtime.route.topology.root_road_id
            and not any((runtime.route.committed,runtime.route.missed,runtime.route.aborted))
            and type(deadline) in (int,float) and math.isfinite(deadline) and now<=deadline)

    def request(self,runtime,owner):
        p=self.program;target=-1
        if self.source_valid(runtime,owner):
            target=p.target_at(owner._camera_lane_snapshot['input_physics_time_s'])
        return dict(schema='lane_indication_request_v1',target_lane=target,
            side=(1 if p.target_lane>p.physical_lane else -1) if target>=0 else 0,lane_count=p.lane_count,
            experiment_case_id=self.case_id,experiment_sha256=self.sha256,experiment_owner='signal_only_development')

def load_experiment(route,settings):
    if 'signal_experiment_path' not in settings:return None
    if (settings['mode']!='shadow' or route.cfg['requested'] is not False or route.cfg['yield_behind'] is not False
        or route.cfg['coordination_mode']!='off' or route.track.get('lane_change_permitted') is not False
        or route.track.get('driver_signal_probe_lane',-1)!=-1):
        raise ValueError('Signal-only experiment requires unrequested shadow keep-lane world without native probe')
    raw=Path(settings['signal_experiment_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=settings['signal_experiment_sha256']:
        raise ValueError('Signal experiment manifest changed')
    value=json.loads(raw)
    keys={'schema','partition','scope','case_id','track_sha256','surface_sha256','domain_sha256','model_identity','program'}
    if (type(value) is not dict or set(value)!=keys or value['schema']!='response_keep_signal_experiment_v1'
        or value['partition']!='development' or value['scope']!='signal_only_no_departure_no_speed_authority'
        or not isinstance(value['case_id'],str) or not value['case_id']):
        raise ValueError('Explicit bounded signal-only development experiment required')
    if (value['track_sha256']!=route.track_sha256 or value['surface_sha256']!=route.cfg['surface_sha256']
        or value['domain_sha256']!=settings['domain_sha256'] or value['model_identity']!=base_identity(route.config)):
        raise ValueError('Signal experiment source/model/world identity differs')
    program=KeepSignalProgram.parse(value['program'])
    if (program.physical_lane!=route.initial_spawn or program.lane_count!=route.track.get('lanes')
        or route.initial_spawn!=route.track.get('ego_lane')):
        raise ValueError('Signal experiment initial lane geometry differs')
    return SignalExperiment(value['case_id'],settings['signal_experiment_sha256'],program)
