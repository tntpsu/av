"""Quantify original clearance and source-identity blockers; never grant permission."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import re
import sys

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--departure-manifest',type=Path,required=True)
    p.add_argument('--response-domain',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.repo))
    from behavior.characterization_clearance import BoundedBody,BodyBox,SpeedBox,assess_separation
    manifest=json.loads(a.departure_manifest.read_text());domain=json.loads(a.response_domain.read_text())
    prefab=a.repo/'unity/AVSimulation/Assets/Prefabs/CarPrefab.prefab'
    car=a.repo/'unity/AVSimulation/Assets/Scripts/CarController.cs'
    values=re.findall(r'^  maxSpeed: ([0-9.]+)$',prefab.read_text(),re.M)
    defaults=re.findall(r'public float maxSpeed = ([0-9.]+)f;',car.read_text())
    assert len(values)==len(defaults)==1,'Unambiguous serialized/native source required'
    current=float(values[0]);target=domain['maximum_own_speed_mps'];assert target==13.
    rows=[]
    for upper in sorted({manifest['maximum_own_speed_mps'],target}):
        for role in [-1,1]:
            own=BoundedBody('ego',1000.,9.,SpeedBox(0.,upper),BodyBox(manifest['own_body_length_m'],manifest['body_width_m'],manifest['own_station_error_m']))
            actor=BoundedBody('traffic/1',1000.+role*domain['bounds']['range_m'],9.,SpeedBox(0.,manifest['actor_speed_upper_mps'][1]),BodyBox(manifest['actor_body_length_m'],manifest['body_width_m'],manifest['actor_station_error_m']))
            result=assess_separation(own,(actor,),actor_ids=('traffic/1',),horizon_s=manifest['horizon_s'])['actors'][0]
            rows.append(dict(own_upper_mps=upper,initial_episode_role=role,
                activation_range_m=domain['bounds']['range_m'],
                required_initial_center_gap_upper_m=result['required_initial_center_gap_upper_m'],
                certifiable_at_activation_range=result['separated']))
    assert len(rows)==4 and all(not r['certifiable_at_activation_range'] for r in rows)
    cases=[]
    for regime,mode,role,family in itertools.product(['awake','asleep'],['open','hold','close'],[-1,1],['keep','departure','recovery']):
        cases.append(dict(id=f'c31_core_{regime}_{mode}_{"behind" if role<0 else "ahead"}_{family}',
            regime=regime,truth_branch=mode,initial_relative_role=role,family=family,
            variant='core',proposed_nominal_own_speed_mps=12. if role<0 else 6.5,
            role_binding='first actually accepted indication episode',status='DRAFT_NO_ACQUISITION_CREDIT'))
    for regime,mode,role in itertools.product(['awake','asleep'],['open','hold','close'],[-1,1]):
        cases.append(dict(id=f'c31_coupled_{regime}_{mode}_{"behind" if role<0 else "ahead"}_keep',
            regime=regime,truth_branch=mode,initial_relative_role=role,family='keep',variant='close_coupled_keep',
            proposed_nominal_own_speed_mps=12.,expected_ego_following_transient=True,
            role_binding='first actually accepted indication episode',status='DRAFT_NO_ACQUISITION_CREDIT'))
    assert len(cases)==48 and len({c['id'] for c in cases})==48
    actual={(c['regime'],c['truth_branch'],c['initial_relative_role'],c['family']) for c in cases}
    required=set(itertools.product(['awake','asleep'],['open','hold','close'],[-1,1],['keep','departure','recovery']))
    assert actual==required and len(required)==36
    inputs=[prefab,car,a.departure_manifest,a.response_domain,a.repo/'behavior/characterization_clearance.py',
        a.repo/'behavior/coordination_evidence.py',a.repo/'av_stack/signal_experiment.py',
        a.repo/'behavior/response_evidence.py',a.repo/'tools/response_prediction_validation.py']
    result=dict(status='C31_READINESS_ANALYSIS_NOT_QUALIFICATION',source_sha256={str(p):sha(p) for p in inputs},
        serialized_fallback_mps=current,source_default_mps=float(defaults[0]),intended_own_domain_upper_mps=target,
        serialized_fallback_matches_domain=current==target,actual_new_native_binary_or_probe_verified=False,
        current_clearance_geometry=rows,current_full_horizon_s=manifest['horizon_s'],
        required_coverage_cells=36,proposed_qualification_cases=cases,proposed_total_cases=48,
        original_error_policy_changed=False,clearance_gate_changed=False,model_command_authority=False,
        native_acquisition_ready=False,independent_qualification=False,full_B05_complete=False,
        identity_blocker='Per-case experiment hashes enter model_config; compare common production identity via the existing explicit base_identity normalization while retaining case/source bindings.',
        input_bound_note='Positive road limits replace the fallback maxSpeed in CarController. Experiment loading separately checks road limits against the serialized fallback. A native build/probe and source-bound enabled gate remain required.',
        planning_note='Core activation and later execution are distinct. Actor/actor following and additional close coupled keep cases are proposed; no clearance waiver, hidden-mode input or case count alone grants permission.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(dict(status=result['status'],serialized_fallback_mps=current,source_default_mps=float(defaults[0]),
        domain_max_mps=target,core_cells=36,proposed_total_cases=48,native_ready=False)))

if __name__=='__main__':main()
