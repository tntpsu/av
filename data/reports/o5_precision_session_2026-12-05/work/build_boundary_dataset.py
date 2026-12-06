"""Add right-lane training; replace consumed tests, retain exact validation."""
from pathlib import Path
from collections import Counter
import hashlib,json,shutil
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
base=R/'data/segmentation_geometry_dataset_20261205_round4/manifest.json'
extra=R/'data/segmentation_geometry_additions_20261205_round5/manifest.json'
out=R/'data/segmentation_geometry_dataset_20261205_round5'
assert not out.exists()
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=json.loads(base.read_text());b=json.loads(extra.read_text())
assert set(b['by_split'])=={'train','test'} and len(b['sources'])==5
consumed_paths=[R/'data/segmentation_geometry_dataset_20261205_round1/manifest.json',R/'data/segmentation_geometry_test_20261205_round2/manifest.json']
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
assert [s for s in report['samples'] if s['split']=='val']==[s for s in a['samples'] if s['split']=='val']
(out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['frames','by_split','consumed_test_sources_excluded']},indent=2))
