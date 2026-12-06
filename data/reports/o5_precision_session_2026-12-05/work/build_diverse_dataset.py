"""Append preregistered train/val coverage; exclude all consumed final drives."""
from pathlib import Path
from collections import Counter
import hashlib,json,shutil
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
base=R/'data/segmentation_geometry_dataset_20261205_round7/manifest.json'
extra=R/'data/segmentation_geometry_additions_20261205_round8/manifest.json'
out=R/'data/segmentation_geometry_dataset_20261205_round8'
assert not out.exists()
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=json.loads(base.read_text());b=json.loads(extra.read_text())
assert set(b['by_split'])=={'train','val','test'} and len(b['sources'])==11
assert Counter(s['split'] for s in b['sources'])=={'train':4,'val':3,'test':4}
consumed_paths=[R/f'data/segmentation_geometry_dataset_20261205_round{n}/manifest.json' for n in [1,2,5,7]]
consumed={s['source_sha256'] for p in consumed_paths for s in json.loads(p.read_text())['samples'] if s['split']=='test'}
for name in ['training/utils/geometry_labels.py','tools/analyze/analyze_fiducial_reprojection_static.py']:
 assert a['code_sha256'][name]==b['code_sha256'][name]==digest(R/name)
selected=[(base.parent,s) for s in a['samples'] if s['split']!='test']+[(extra.parent,s) for s in b['samples']]
assert not consumed&{s['source_sha256'] for _,s in selected}
assert not {s['source_sha256'] for s in a['samples']}&{s['source_sha256'] for s in b['samples']}
out.mkdir()
for root,s in selected:
 for key in ['image','mask','boundaries','overlay']:
  src=root/s[key];assert digest(src)==s['sha256'][key]
  dst=out/s[key];dst.parent.mkdir(parents=True,exist_ok=True);assert not dst.exists();shutil.copyfile(src,dst)
report=dict(a,samples=[s for _,s in selected],sources=[s for s in a['sources'] if s['split']!='test']+b['sources'],frames=len(selected),
 by_split=dict(Counter(s['split'] for _,s in selected)),
 parent_manifests={str(p):digest(p) for p in [base,extra]},
 consumed_test_sources_excluded=sorted(consumed),combiner_sha256=digest(Path(__file__)))
for split in ['train','val']:
 original=[s for s in a['samples'] if s['split']==split]
 assert [s for s in report['samples'] if s['split']==split][:len(original)]==original
(out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['frames','by_split','consumed_test_sources_excluded']},indent=2))
