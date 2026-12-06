"""Preregistered phases; every first attempt retained, no verdict-driven retries."""
from datetime import datetime
import argparse, importlib.util, json, hashlib, os, re, socket, subprocess, sys, time
from pathlib import Path
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
sys.path[:0]=[str(R),str(R/'tools')]
import h5py,numpy as np
from tools.drive_summary_core import analyze_recording_summary
from tools.debug_visualizer.backend.invariant_lint import lint_path,track_end_reach
from tools.cadence_pattern import recording_cadence
from tools.lane_compliance import compute_lane_compliance
from tools.scoring_registry import LAYER_SCORE_MIN_PASS,ACC_TTC_MIN_GATE_S,ACC_DETECTION_RATE_GATE
from o5_coverage_helpers import run
spec=importlib.util.spec_from_file_location('o5_acc_cli',R/'tools/analyze/acc_pipeline_analysis.py')
acc=importlib.util.module_from_spec(spec);sys.modules[spec.name]=acc;spec.loader.exec_module(acc)
REG=json.loads((W/'o5-registry-cases.json').read_text())
PHASE1=['i79_nb_km53_c2_stop_go_blocked','i79_nb_km3_c3_hard_brake','i79_nb_km3_c5_brake_to_stop','i79_nb_km37_c6_steady_follow_blocked','i79_nb_km53_c7_stop_go_free_lane','highway_h8_curve_catchup','hill_g1_grade_following','hill_g2_stop_on_grade','s_loop','highway_65','hairpin_15','sweeping_highway','mixed_radius','hill_highway','highway_3lane_l2_pass_slow_lead','i79_nb_km37_c1_pass_and_return']
DONE=['highway_3lane_l3_abort_accelerating_follower','highway_3lane_l3b_late_follower_commit_past','highway_3lane_l3c_reactive_aggressive_follower','highway_3lane_l3d_two_reactive_followers','highway_3lane_l4_stay_when_unsafe','highway_3lane_l5_pass_and_return','i79_nb_km37_c4_abort_accelerating_follower']
def phase_cells(phase):
    if phase=='1': return [next(r for r in REG if r[0]==name) for name in PHASE1]
    if phase=='2': return [r for r in REG if r[0] not in DONE+PHASE1 and '/scenarios/' in r[1]]
    return [r for r in REG if '/corridors/' in r[1]]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def finite(v):return np.asarray(v)[np.isfinite(v)]
def assess(rec,cell,regime,target,tid,yml):
    summary=analyze_recording_summary(rec);lint=lint_path(rec,summary=summary)
    for name,obj in [('summary',summary),('lint',lint)]: (cell/f'{name}.json').write_text(json.dumps(obj,indent=2,default=str))
    cadence=recording_cadence(rec);lc=compute_lane_compliance(rec)
    with h5py.File(rec,'r') as f:
        cfg=json.loads(f['meta/runtime_config_json'][0]);n=len(f['control/steering']);t=f['vehicle/unity_time'][:]
        metadata=json.loads(f.attrs.get('metadata','{}'))
        model_proof={k:metadata.get(k) for k in ['segmentation_checkpoint_loaded','segmentation_checkpoint_sha256','segmentation_checkpoint_resolved_path']}
        track_proof=(metadata.get('recording_provenance') or {}).get('track_id')
        duration=float(t[-1]-t[0]);end=track_end_reach(f)
        switches={k:cfg.get('perception',{}).get(k) for k in ['lane_assignment','single_line_completion']}
        collisions=int(np.count_nonzero(f['vehicle/lead_collision_detected'][:]>0.5))
        reject={}
        if 'vehicle/radar_fwd_candidate_present' in f:
            cand=f['vehicle/radar_fwd_candidate_present'][:]>0.5
            active=f['vehicle/acc_active'][:]>0.5
            reasons=np.array([s.decode() if isinstance(s,bytes) else str(s) for s in f['vehicle/radar_fwd_reject_reason'][:]])
            reject={'candidate_pct':float(np.mean(cand)*100),'active_frames':int(active.sum()),'engage_edges':int(np.count_nonzero(np.diff(active.astype(int)))),
                    'reason_pct':{str(reason):float(np.mean(reasons[cand]==reason)*100) for reason in np.unique(reasons[cand])}}
        steer=f['control/steering'][:]
    cadence_ok=(cadence['pattern']=='asleep' and cadence['render_state']=='free-running') if regime=='asleep' else (cadence['pattern'] in ['awake-mixed','awake-regular'] and cadence['render_state']=='vsync-locked')
    end_lint=next((x for x in lint['findings'] if x['id']=='track_end_reach'),{})
    natural=end.get('available') and not end.get('closed') and end.get('run_end_reason')=='track_end_open_path' and end.get('station_max_m',0)>=.9*end.get('path_length_plan_m',float('inf')) and end_lint.get('severity')=='PASS'
    length_ok=duration>=target*.95 or ('/corridors/' in yml and natural)
    valid=n>=500 and cadence_ok and length_ok and switches=={'lane_assignment':'nearest_pair','single_line_completion':'lane_model_width'}
    valid=valid and track_proof==tid and model_proof['segmentation_checkpoint_loaded'] is True and model_proof['segmentation_checkpoint_sha256']==digest(R/'data/segmentation_dataset/checkpoints/segnet_best.pt')
    p=summary['perception_quality'];layers=summary['layer_scores'];fail=[]
    if not valid:fail.append('snapshot/cadence/length invalid')
    if collisions or summary['executive_summary']['emergency_stops'] or lint['summary']['FAIL']:fail.append('safety/recording-contract gate')
    if any(v<LAYER_SCORE_MIN_PASS for v in layers.values()):fail.append('layer below 95')
    if p['lane_pair_delivery_rate']<99 or p['lane_accuracy']['status']!='measured' or (p['lane_accuracy']['coverage_pct'] or 0)<95:fail.append('perception delivery/measurement coverage')
    details={};scenario_exit=None
    if '/scenarios/' in yml:
        lane=tid.startswith('highway_3lane_l') or tid=='i79_nb_km37_c1_pass_and_return'
        if lane:
            scenario_exit=run([sys.executable,'tools/analyze/lane_change_scenario_gate.py',str(rec),'--json'],cell/'scenario_gate.log',90)
            if scenario_exit>=2:fail.append('lane-change scenario gate FAIL')
        else:
            run([sys.executable,'tools/analyze/acc_pipeline_analysis.py','--file',str(rec)],cell/'acc_cards.txt',90)
            d=acc._load_acc_arrays(rec)
            if tid in ['highway_h9_adjacent_lane_parallel_reject','highway_h10_oncoming_straight_reject','highway_h11_freeflow_mild_curve']:
                details['reject']=reject
                if reject.get('active_frames',1) or reject.get('engage_edges',1):fail.append('reject/free-flow ACC engagement')
                if tid.endswith('mild_curve'):
                    if reject.get('candidate_pct',1)>0:fail.append('free-flow candidate present')
                else:
                    if reject.get('candidate_pct',0)<90:fail.append('reject candidate evidence <90%')
                    reasons=reject.get('reason_pct',{})
                    if 'h9_' in tid and reasons.get('wrong_lane',0)<95:fail.append('wrong-lane rejection <95%')
                    if 'h10_' in tid and reasons.get('opposite_direction',0)<30:fail.append('oncoming rejection <30%')
                    if any(reasons.get(k,0)>0 for k in ['same_lane','accepted']):fail.append('wrong target accepted')
            elif d is None:
                fail.append('expected ACC activity missing')
            else:
                active=d['acc_active']>.5;ttc=d.get('acc_ttc_s');v=finite(ttc[active]) if ttc is not None else np.array([])
                det=float(np.mean(d['detected'][active]>.5)*100)
                post=acc.compute_post_convergence_gap(d);score=acc._compute_acc_score(d)
                details.update(active_frames=int(active.sum()),ttc_min=float(v.min()) if len(v) else None,detection_active_pct=det,post_convergence_gap=post,score=score)
                if not len(v) or v.min()<ACC_TTC_MIN_GATE_S:fail.append('ACC TTC universal gate')
                expected=(R/yml).read_text().split('name:')[0]
                if 'detection ≥ 95' in expected and det<ACC_DETECTION_RATE_GATE*100:fail.append('header detection <95%')
                if 'post-convergence gap RMSE' in expected and (not post or not post.get('converged') or post['rmse_vs_eq_m']>10):fail.append('header post-convergence RMSE >10m or unmeasured')
                if tid in ['highway_h2_steady','highway_h4_accel_away']:
                    err=finite(d['acc_gap_error'][active]);rmse=float(np.sqrt(np.mean(err**2))) if len(err) else None;details['startup_gap_rmse']=rmse
                    if rmse is None or rmse>35:fail.append('header startup gap RMSE >35m')
                if tid=='autobahn_a2_hard_brake':
                    details['steer_step_max']=float(np.max(np.abs(np.diff(steer))))
                    if details['steer_step_max']>.10:fail.append('A2 steering step >0.10')
                if tid=='highway_h8_curve_catchup':
                    details['engage_edges']=int(np.count_nonzero(np.diff(active.astype(int))))
                    if not active[0] or details['engage_edges']:fail.append('H8 engagement edges')
                    deductions=(score or {}).get('deductions',{});behavior=deductions.get('behavior',[])+deductions.get('tracking',[])
                    details['hunting_deductions']=[x for x in behavior if 'hunt' in x[0].lower()]
                    if details['hunting_deductions']:fail.append('H8 hunting')
                    details['comfort_contract']=summary.get('acc_comfort_contract')
                    jerk=(summary.get('acc_comfort_contract') or {}).get('jerk_gate_value_mps3')
                    if jerk is None or jerk>15:fail.append('H8 real-clock jerk gate >15 or unmeasured')
            if tid.startswith('i79_') and lc.get('n_changes',0):fail.append('following corridor changed lanes')
    row=dict(valid=bool(valid),duration=duration,frames=n,cadence=cadence,switches=switches,track_end=end,layers=layers,model_proof=model_proof,recorded_track_id=track_proof,
             overall=summary['executive_summary']['overall_score'],perception=p,collisions=collisions,emergency_stops=summary['executive_summary']['emergency_stops'],
             lint=lint['summary'],lc=lc,scenario_gate_exit=scenario_exit,acc=details,failures=fail,quality_pass=not fail)
    return row

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['1','2','3'],required=True);ap.add_argument('--regime',choices=['awake','asleep'],required=True);ap.add_argument('--only',nargs='*');ap.add_argument('--attempt-tag',default='continuation');args=ap.parse_args()
    if not re.fullmatch(r'[a-z0-9-]+',args.attempt_tag):raise SystemExit('Invalid attempt tag')
    cells=phase_cells(args.phase);cells=[r for r in cells if not args.only or r[0] in args.only];out=W/f'o5-broader-20261205-phase{args.phase}-{args.regime}-{args.attempt_tag}';out.mkdir(exist_ok=True)
    if (out/'results.json').exists():raise SystemExit('Existing first attempts must not be overwritten')
    (out/'runner.py').write_bytes(Path(__file__).read_bytes())
    assert (R/'docs/plans/o5-broader-coverage-training-2026-12-05.md').exists()
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',8000))==0:raise SystemExit('Bridge busy; no displacement')
    config_hash=digest(R/'config/av_stack_config.yaml');model_hash=digest(R/'data/segmentation_dataset/checkpoints/segnet_best.pt')
    rows=[];failure=None
    try:
        for regime in [args.regime]:
            for tid,yml,duration in cells:
                now=datetime.now()
                if (out/'stop_after_cell').exists():raise RuntimeError('Stopped at cell boundary')
                if (now.hour==1 and now.minute>=30) or 2<=now.hour<6:raise RuntimeError('Nightly window approaching')
                assert config_hash==digest(R/'config/av_stack_config.yaml') and model_hash==digest(R/'data/segmentation_dataset/checkpoints/segnet_best.pt'),'Config/model changed mid-phase'
                label=f'{tid}_{regime}';cell=out/label;cell.mkdir();before=set((R/'data/recordings').glob('*.h5'))
                stride=1 if regime=='awake' and (tid in ['highway_3lane_l2_pass_slow_lead','i79_nb_km37_c1_pass_and_return'] or '/corridors/' in yml) else 22
                cmd=[str(R/'start_av_stack.sh'),'--build-unity-player','--run-unity-player','--track-yaml',yml,'--duration',str(duration),'--camera-stride',str(stride)]
                if len(rows)>0 and (len(rows)+1)%6:cmd+=['--skip-unity-build-if-clean']
                if regime=='asleep':subprocess.run(['pmset','displaysleepnow'],check=True);cmd=['caffeinate','-i',*cmd]
                else:cmd=['caffeinate','-d','-u','-i',*cmd]
                (cell/'command.json').write_text(json.dumps(cmd));print(f'{now.isoformat()} START {label}',flush=True)
                rc=run(cmd,cell/'launch.log',duration+300);recs=list(set((R/'data/recordings').glob('*.h5'))-before)
                row=dict(label=label,track=tid,regime=regime,yaml=yml,launch_exit=rc,started_at=now.isoformat(),camera_stride=stride,valid=False)
                if rc or len(recs)!=1 or recs[0].stat().st_size<500_000:
                    rows.append(row);raise RuntimeError('Launch/recording failed; first attempt retained')
                row['recording']=str(recs[0]);row.update(assess(recs[0],cell,regime,duration,tid,yml));rows.append(row)
                (out/'results.json').write_text(json.dumps(rows,indent=2,default=str)+'\n')
                print(f"DONE {label}: P={row['layers']['Perception']:.2f} quality={row['quality_pass']} fail={row['failures']} lint={row['lint']}",flush=True)
                if not row['quality_pass']:raise RuntimeError(f'{label} missed a preregistered gate')
                time.sleep(3)
    except Exception as exc:failure=str(exc);print('STOP:',failure,flush=True)
    finally:
        subprocess.run(['caffeinate','-u','-t','2'])
        (out/'results.json').write_text(json.dumps(rows,indent=2,default=str)+'\n')
        verdict=dict(verdict='PASS' if len(rows)==len(cells) and not failure else 'NOT_MET',completed=len(rows),planned=len(cells),failure=failure,base_config_sha256=config_hash,checkpoint_sha256=model_hash)
        (out/'verdict.json').write_text(json.dumps(verdict,indent=2)+'\n');print(verdict,flush=True)
    if failure:raise SystemExit(1)
if __name__=='__main__':main()
