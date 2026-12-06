"""Add dedicated training only; validation and final-test bytes stay immutable."""
from pathlib import Path
import hashlib,json,shutil
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
base=R/'data/segmentation_geometry_dataset_20261205_round2/manifest.json';extra=R/'data/segmentation_geometry_training_20261205_round4/manifest.json';out=R/'data/segmentation_geometry_dataset_20261205_round4';assert not out.exists()
a=json.loads(base.read_text());b=json.loads(extra.read_text());assert b['by_split'].keys()=={'train'} and len(b['sources'])==2
for name in ['training/utils/geometry_labels.py','tools/analyze/analyze_fiducial_reprojection_static.py']:
 assert a['code_sha256'][name]==b['code_sha256'][name]==hashlib.sha256((R/name).read_bytes()).hexdigest()
old_sources={s['source_sha256'] for s in a['samples']};assert not old_sources&{s['source_sha256'] for s in b['samples']}
selected=[(base.parent,s) for s in a['samples']]+[(extra.parent,s) for s in b['samples']];out.mkdir()
for root,s in selected:
 for key in ['image','mask','boundaries','overlay']:
  src=root/s[key];assert hashlib.sha256(src.read_bytes()).hexdigest()==s['sha256'][key]
  dst=out/s[key];dst.parent.mkdir(parents=True,exist_ok=True);assert not dst.exists();shutil.copyfile(src,dst)
report=dict(a,samples=[s for _,s in selected],sources=a['sources']+b['sources'],frames=len(selected),
 by_split={split:sum(s['split']==split for _,s in selected) for split in ['train','val','test']},
 parent_manifests={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [base,extra]},combiner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
for split in ['val','test']:assert [s for s in report['samples'] if s['split']==split]==[s for s in a['samples'] if s['split']==split]
(out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['frames','by_split']},indent=2))
