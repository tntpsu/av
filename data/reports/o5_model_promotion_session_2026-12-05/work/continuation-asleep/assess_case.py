"""Preregistered phases; every first attempt retained, no verdict-driven retries."""
from datetime import datetime
import argparse, importlib.util, json, hashlib, os, re, socket, subprocess, sys, time
from pathlib import Path
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
sys.path[:0]=[str(R),str(R/'tools'),str(W.parent)]
import h5py,numpy as np
from tools.drive_summary_core import analyze_recording_summary
from tools.debug_visualizer.backend.invariant_lint import lint_path,track_end_reach
from tools.cadence_pattern import recording_cadence
from tools.lane_compliance import compute_lane_compliance
from tools.scoring_registry import LAYER_SCORE_MIN_PASS,ACC_TTC_MIN_GATE_S,ACC_DETECTION_RATE_GATE
from o5_coverage_helpers import run
spec=importlib.util.spec_from_file_location('o5_acc_cli',R/'tools/analyze/acc_pipeline_analysis.py')
acc=importlib.util.module_from_spec(spec);sys.modules[spec.name]=acc;spec.loader.exec_module(acc)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def finite(v):return np.asarray(v)[np.isfinite(v)]
def assess(rec,cell,regime,target,tid,yml,expected_sha,expected_arch):
    summary=analyze_recording_summary(rec);lint=lint_path(rec,summary=summary)
    for name,obj in [('summary',summary),('lint',lint)]: (cell/f'{name}.json').write_text(json.dumps(obj,indent=2,default=str))
    cadence=recording_cadence(rec);lc=compute_lane_compliance(rec)
    with h5py.File(rec,'r') as f:
        cfg=json.loads(f['meta/runtime_config_json'][0]);n=len(f['control/steering']);t=f['vehicle/unity_time'][:]
        metadata=json.loads(f.attrs.get('metadata','{}'))
        model_proof={k:metadata.get(k) for k in ['segmentation_checkpoint_loaded','segmentation_checkpoint_sha256','segmentation_checkpoint_resolved_path','segmentation_checkpoint_architecture']}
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
    valid=valid and track_proof==tid and model_proof['segmentation_checkpoint_loaded'] is True and model_proof['segmentation_checkpoint_sha256']==expected_sha
    valid=valid and (model_proof.get('segmentation_checkpoint_architecture') or 'simple_segnet_v1')==expected_arch
    p=summary['perception_quality'];layers=summary['layer_scores'];fail=[]
    if not valid:fail.append('snapshot/cadence/length invalid')
    if collisions or summary['executive_summary']['emergency_stops'] or lint['summary']['FAIL']:fail.append('safety/recording-contract gate')
    if any(not np.isfinite(v) or v<LAYER_SCORE_MIN_PASS for v in layers.values()):fail.append('layer below 95')
    if not np.isfinite(p['lane_pair_delivery_rate']) or p['lane_pair_delivery_rate']<99 or p['lane_accuracy']['status']!='measured' or not np.isfinite(p['lane_accuracy'].get('coverage_pct') or 0) or (p['lane_accuracy'].get('coverage_pct') or 0)<95:fail.append('perception delivery/measurement coverage')
    details={};scenario_exit=None
    if '/scenarios/' in yml:
        lane=tid.startswith('highway_3lane_l') or tid in ['i79_nb_km37_c1_pass_and_return','i79_nb_km37_c4_abort_accelerating_follower']
        if lane:
            scenario_exit=run([sys.executable,'tools/analyze/lane_change_scenario_gate.py',str(rec),'--json'],cell/'scenario_gate.log',90)
            if scenario_exit not in [0,1]:fail.append('lane-change scenario gate FAIL')
        else:
            cards_exit=run([sys.executable,'tools/analyze/acc_pipeline_analysis.py','--file',str(rec)],cell/'acc_cards.txt',90)
            if cards_exit!=0:fail.append('ACC diagnostic execution failed')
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
