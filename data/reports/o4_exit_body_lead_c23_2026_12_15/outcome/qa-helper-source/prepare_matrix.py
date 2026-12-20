"""Build a source-audited draft inventory, never a launchable release plan."""
from pathlib import Path
import copy
import hashlib
import json
import sys
import yaml

D = Path(__file__).resolve().parent
W = D.parent
C = W/'exit-traffic-coordination-c8-20261213/repo'


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def load(p):return json.loads(Path(p).read_text())


def build(output):
    output=Path(output);output.mkdir(exist_ok=False,parents=True)
    source=W/'exit-coordination-admission-20261210/artifacts/release-matrix-inventory-draft.json'
    old=load(source)
    for item in old['historical_sources']:
        assert sha(item['path'])==item['sha256'], item['path']
    cells=copy.deepcopy(old['existing_required_cells'])
    assert len(cells)==118 and len({c['id'] for c in cells})==118
    assert sum(c['duration_s'] for c in cells)==12440
    for cell in cells:
        current=C/cell['track'];assert current.is_file(),current
        cell.update(current_track_path=str(current.resolve()),current_track_sha256=sha(current),
                    execution_allowed=False,asset_export='REQUIRED_FRESH_CURRENT_SOURCE',
                    role='comparison' if cell['kind']=='pair' and cell['arm']=='A' else 'qualification')
    registry=load(C/'tracks/exits/yield_cases.json')
    risk=copy.deepcopy(registry['levels']['risk'])
    registry['levels']['risk3']=dict(risk,actor_count=3)
    drafts=W/'exit-traffic-coordination-c6-20261213/artifacts/targeted-controls-draft/tracks'
    for name in ['fast_rear_future_unsafe','follower_limited_yield']:
        src=drafts/(name+'.yml');dst=output/'tracks'/src.name;dst.parent.mkdir(exist_ok=True);dst.write_bytes(src.read_bytes())
    base={c['id']:c for c in registry['cases']}
    exits=load(W/'o4-exit-driving-20261208/qualification-exits-round2/plan.json')
    late_original=next(c for c in exits['cells'] if c['case']=='late_missed_exit')
    late_overlay=Path(late_original['config'])
    late_flags=yaml.safe_load(late_overlay.read_text())['behavior']['route_intent']
    cases=[dict(base['yield_behind'],id='coordinated_yield',coordination_mode='enabled',families=['blocked_useful_pre_window']),
           dict(base['yield_behind'],id='coordination_off',coordination_mode='off',families=['identical_world_feature_off'])]
    for name,level,roles,families in [
        ('fast_rear_future_unsafe','risk',dict(origin_lane=1,target_lane=2,target_rear_actor_index=1,leader_actor_index=0),['current_safe_future_unsafe','fast_target_rear']),
        ('follower_limited_yield','risk3',dict(origin_lane=1,target_lane=2,current_lane_follower_actor_index=2,blocker_actor_index=0,target_rear_actor_index=1),['own_follower_limits_slowdown'])]:
        cases.append(dict(id=name,track=str(output/'tracks'/(name+'.yml')),duration_s=120,expected='exit',physical_case='traffic_exit',
            requested=True,yield_behind=True,request_station_m=400.,require_ego_response=name=='follower_limited_yield',
            level=level,coordination_mode='enabled',roles=roles,families=families))
    cases.extend([
        dict(base['rear_risk'],id='post_commit_recovery',coordination_mode='enabled',families=['genuine_post_commit_recovery'],
             roles=dict(origin_lane=1,target_lane=2,target_rear_actor_index=1),evidence_scope='old_owner_recovery_parity; scripted desired-speed change outside qualified future model'),
        dict(base['no_gap'],id='blocked_platoon',coordination_mode='enabled',families=['blocked_platoon']),
        dict(id='late_request',track='tracks/exits/o4_late_missed_exit.yml',duration_s=40,expected='mainline',physical_case='late_missed_exit',
             requested=late_flags['requested'],request_station_m=late_flags['request_station_m'],yield_behind=True,
             coordination_mode='enabled',families=['late_request'],
             definition_provenance=dict(path=str(late_overlay),sha256=sha(late_overlay)),
             grading_adapter='existing exit whole-drive grader, late_missed_exit case'),
        dict(base['available_gap'],id='available_gap_control',coordination_mode='enabled',families=['available_gap']),
        dict(base['no_request'],id='no_request_control',coordination_mode='enabled',families=['no_request'])])
    additional=[]
    for regime in ['awake','asleep']:
        for case in cases:
            track=C/case['track']
            assert track.is_file(),track
            additional.append(dict(id=regime+'_b05_'+case['id'],kind='coordination_design_family',regime=regime,
                duration_s=case['duration_s'],case=case,current_track_path=str(track.resolve()),current_track_sha256=sha(track),
                role='comparison' if case['coordination_mode']=='off' else 'qualification',
                execution_allowed=False,asset_export='REQUIRED_AFTER_FINAL_MODEL_AND_POSITIVE_GATES'))
    budget=load(W/'exit-traffic-coordination-c8-20261213/artifacts/ssd-capture-budget-20261213.json')
    rate=budget['reserved_allocation_rate_bytes_per_sim_second'];assert rate==5600000
    total=sum(c['duration_s'] for c in cells+additional)
    result=dict(schema_version='exit_release_preparation_v2',status='DRAFT_NOT_EXECUTABLE',
        frozen_runtime_head=load(W/'exit-traffic-coordination-c8-20261213/artifacts/holdout-traffic-exit-c8/plan.json')['baseline_head'],
        inventory_source=dict(path=str(source),sha256=sha(source)),historical_sources=old['historical_sources'],
        existing_count=len(cells),existing_drive_seconds=12440,additional_bound_count=len(additional),
        bound_case_count=len(cells+additional),bound_drive_seconds=total,minimum_driving_hours=total/3600,
        reserved_allocation_rate_bytes_per_sim_second=rate,bound_output_reservation_bytes=total*rate,
        bound_output_reservation_gib=total*rate/2**30,required_floor_each_volume_gib=15,
        previous_inventory_rate_bytes_per_second=old['conservative_native_bytes_per_second'],
        estimate_scope='Bound cases only, before launch/grading time and unbound families; not a completion-time promise',
        cells=cells+additional,
        coverage_gaps=[dict(family='multi_lane_exit_preparation',status='UNBOUND',
            reason='A pass-and-return lane-change case does not establish two-step exit preparation; register exact supported or parity inputs and expectations.'),
            dict(family='curved_exit_preparation',status='UNBOUND',
            reason='Existing curved_exit starts in the exit lane and validates curved branch following, not curved lane preparation. Register exact affected or unsupported-parity coverage.')],
        launch_blockers=['Three current-source asleep model cells remain unrun; independent six-cell qualification pending',
            'Enabled positive and matched comparisons are unrun','Causal fixtures have no native evidence',
            'Two preparation families still need exact bindings','Fresh assets, all helper/player/environment pins and final release evaluator must be sealed',
            'Separate unattended schedule must respect 01:30-05:30 America/New_York and existing jobs'],
        source_policy='No archived player/assets or historical recording can be used as fresh evidence; every existing comparison arm remains retained.',
        full_qualification_credit=False,scheduled=False)
    (output/'matrix.json').write_text(json.dumps(result,indent=2)+'\n')
    registry['cases']=[c for c in cases if 'roles' in c]
    registry['purpose']='Three supplemental causal cases only; other controls retain their original graders. No current model qualification or acquisition assets bound.'
    (output/'causal-cases.json').write_text(json.dumps(registry,indent=2)+'\n')
    return result


if __name__=='__main__':
    r=build(Path(sys.argv[1]).resolve())
    print(json.dumps({k:v for k,v in r.items() if k not in ('cells','historical_sources')},indent=2))
