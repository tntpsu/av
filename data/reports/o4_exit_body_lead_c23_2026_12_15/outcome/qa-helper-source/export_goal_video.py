from pathlib import Path
import sys,json,socket
D=Path(__file__).resolve().parent;C=(D/'repo').resolve();sys.path.insert(0,str(C))
import h5py,numpy as np
from tools.drive_video import Clip,export_video
with socket.socket() as s:assert s.connect_ex(('127.0.0.1',8000))!=0,'No encoding during native acquisition'
assert json.loads((D/'outcome-summary.json').read_text())['status']=='TARGETED_PASS'
from campaign import next_allowed_start
from ssd_native_capture import now
t=now()
if next_allowed_start(t,240)>t:raise SystemExit('Video deferred to protect existing overnight jobs')
B=D/'artifacts/matched-exit-c23/awake_enabled'
r=json.loads((B/'receipt.json').read_text());recording=Path(r['recordings'][0]['path'])
assert json.loads((B/'assessment/report.json').read_text())['status']=='PASS'
with h5py.File(recording,'r') as f:assert np.all(f['vehicle/traffic_actor_count'][:]==24)
out=Path('/Volumes/KINGSTON/AV/exports/exit-body-lead-c23-20261216/traffic-exit-continuous.mp4')
last=-1
def progress(v):
    global last
    n=int(v*10)
    if n>last:last=n;print('VIDEO',min(100,n*10),'percent',flush=True)
result=export_video([Clip(recording,start=8.,end=None,label='Traffic exit - continuous drive, same 24 cars')],
    out,view='split',labels=True,fps=30,playback_rate=1.,progress=progress)
alias=D/'exports';alias.symlink_to(out.parent,target_is_directory=True)
print(json.dumps(dict(status='EXPORTED',video=str(alias/out.name),source_recording=str(recording),
    source_start_s=8,source_end_s=None,continuous_single_clip=True,labels='recorded speed and maneuver',export=result)),flush=True)
