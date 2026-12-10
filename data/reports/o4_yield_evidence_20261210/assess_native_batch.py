"""Run registered graders only after native acquisition is stopped."""
from pathlib import Path
import json,socket,subprocess,sys
D=Path(__file__).resolve().parent;C=D/'repo'
base=Path(sys.argv[1]).resolve();selected=sys.argv[2:]
with socket.socket() as s:assert s.connect_ex(('127.0.0.1',8000))!=0,'Wait for acquisition to stop'
for name in selected:
    out=base/name;receipt=json.loads((out/'receipt.json').read_text());assert receipt['acquisition_valid']
    cell=receipt['cell'];surface=Path(cell['assets']['native_manifest']).parent/'surface.json'
    cmd=[sys.executable,str(C/'tools/analyze/analyze_exit_yield.py'),receipt['recordings'][0]['path'],
         '--case',cell['case']['id'],'--surface',str(surface),'--regime',cell['regime'],
         '--out-dir',str(out/'assessment')]
    with (out/'assessment-console.log').open('w') as log:
        r=subprocess.run(cmd,cwd=C,stdout=log,stderr=subprocess.STDOUT)
    p=out/'assessment/report.json'
    report=json.loads(p.read_text()) if p.exists() else {'status':'SOURCE_ERROR','failures':[(out/'assessment-console.log').read_text()[-2000:]]}
    print('ASSESS',name,r.returncode,report['status'],report['failures'],flush=True)
