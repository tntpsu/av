"""Grade acquired independent holdouts after native acquisition has stopped."""
from pathlib import Path
import json,socket,sys
import h5py
import numpy as np
D=Path(__file__).resolve().parent;C=D/'repo'
sys.path.insert(0,str(C))
import tools.exit_yield as yield_tools
from tools.exit_yield import analyze as yield_grade
from tools.exit_traffic import analyze as traffic_grade
from tools.coordinated_prediction_validation import analyze as model_grade
base=Path(sys.argv[1]).resolve();selected=sys.argv[2:]
yield_tools.REGISTRY=base/'registry.json'  # Explicit prospective registry binding; original grading functions and bars.
with socket.socket() as s:assert s.connect_ex(('127.0.0.1',8000))!=0,'No analysis during acquisition'
failures=[]
for name in selected:
 out=base/name;receipt=json.loads((out/'receipt.json').read_text());assert receipt['acquisition_valid']
 cell=receipt['cell'];recording=receipt['recordings'][0]['path'];surface=Path(cell['assets']['native_manifest']).parent/'surface.json'
 kwargs=dict(case_id=cell['case']['id'],surface_path=surface,regime=cell['regime'],output=out/'assessment')
 if cell['case']['id'] in ('yield_behind','available_gap'):report=yield_grade(recording,**kwargs)
 else:report=traffic_grade(recording,**kwargs,registry_path=base/'registry.json')
 model=model_grade(recording,out/'model-observation')
 with h5py.File(recording,'r') as f:
  rows=[json.loads(x) for x in f['control/route_intent_json'][:]]
  errors=[r['coordination_prediction']['reason'] for r in rows if r.get('coordination_prediction',{}).get('reason','').startswith(('prediction_error:','command_history_error:'))]
  speed=np.asarray(f['vehicle/speed'][:],float)
  owners=[v.decode() if isinstance(v,bytes) else str(v) for v in f['control/final_longitudinal_owner_code'][:]]
  from tools.camera_clock import direct_physics_clock
  time=direct_physics_clock(f,'vehicle')['timestamps'];dt=np.r_[np.maximum(0,np.diff(time)),0.]
  active=np.array([v=='acc' for v in owners]);sampled=np.zeros(len(rows),bool)
  for p in model['forecasts']:
   if p['scored_points']>0:sampled[p['frame']]=True
  causal=dict(acc_ownership_s=float(dt[active].sum()),acc_owned_model_source_frames=int(np.count_nonzero(sampled&active)))
  if cell['case']['id']=='braking_follow':
   candidates=np.flatnonzero(sampled&active&(speed>=6.))
   fall=max((float(speed[i]-speed[i:max(i+1,int(np.searchsorted(time,time[i]+10.)))].min()) for i in candidates),default=0.)
   causal['moving_acc_owned_drawdown_mps']=fall
   if fall<.5:errors.append('moving_acc_braking_not_exercised')
   if causal['acc_ownership_s']<1.5 or causal['acc_owned_model_source_frames']<2:errors.append('stronger_acc_model_not_exercised')
 if errors:
  report['failures'].extend(sorted(set(errors)));report['status']='NOT_MET'
  (out/'assessment/report.json').write_text(json.dumps(report,indent=2)+'\n')
 (out/'model-causality.json').write_text(json.dumps(causal,indent=2)+'\n')
 print('GRADE',name,report['status'],report['failures'],'model_points',model['scored_future_points'],causal,flush=True)
 if report['status']!='PASS':failures.append(name)
print('HOLDOUT_PHYSICAL',not failures,failures,flush=True)
raise SystemExit(3 if failures else 0)
