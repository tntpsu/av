from pathlib import Path
import hashlib,json,shutil
W=Path(__file__).resolve().parent;S=W.parent/'av-video-work';R=Path('/Users/philtullai/av')
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=json.loads((W/'before-joint-source.json').read_text())
assert not (W/'installed-joint-source.json').exists()
for row in rows:assert digest(R/row['path'])==row['before'],row['path']
for row in rows:
 shutil.copyfile(S/row['path'],R/row['path']);row['after']=digest(R/row['path'])
(W/'installed-joint-source.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))
