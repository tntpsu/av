"""One frozen native design cell, followed by complete offline grading."""
from pathlib import Path
import json,os,subprocess,sys
import ssd_native_capture_lensfix as capture
from run_window import fits
D=Path(__file__).resolve().parent;C=(D/'repo').resolve();B=D/'artifacts/signal-design';name=sys.argv[1]
plan=json.loads((B/'plan.json').read_text());freeze=json.loads((B/'freeze-receipt.json').read_text())
assert capture.sha(B/'plan.json')==freeze['plan_sha256'] and plan['status']=='FROZEN_SELECTIVE_DESIGN'
registration=json.loads((D/'evaluator-v3-registration.json').read_text())
assert capture.sha(B/'plan.json')==registration['original_plan_sha256']
for p,h in registration['supplemental_sha256'].items():assert capture.sha(p)==h
cell=next(c for c in plan['cells'] if c['id']==name)
assert fits(capture.now(),cell['duration_s']+900),'Protected jobs would overlap'
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg',AV_REQUIRE_ACTOR_KERNEL='1')
for suffix,args,timeout in [('capture',[D/'ssd_native_capture_lensfix.py',B,name],cell['duration_s']+600),('grade',[D/'grade_design_v3.py',B,name],900)]:
 with (D/(name+'-v3-'+suffix+'.log')).open('x') as log:
  p=subprocess.run([sys.executable,'-B',*map(str,args)],cwd=C,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
 print(suffix,name,p.returncode,flush=True)
 if p.returncode:raise SystemExit(p.returncode)
