"""Keep original train/val intact; substitute only newly collected final tests."""
from pathlib import Path
import hashlib,json,shutil
R=Path('/Users/philtullai/av');W=Path(__file__).resolve().parent
old=R/'data/segmentation_geometry_dataset_20261205_round1/manifest.json'
fresh=R/'data/segmentation_geometry_test_20261205_round2/manifest.json'
out=R/'data/segmentation_geometry_dataset_20261205_round2';assert not out.exists()
a=json.loads(old.read_text());b=json.loads(fresh.read_text())
assert a['schema']==b['schema']=='geometry_visible_paint_v1' and b['by_split'].get('test',0)>=20
assert len(b['sources'])==4 and all(x['split']=='test' for x in b['sources'])
for name in ['training/utils/geometry_labels.py','tools/analyze/analyze_fiducial_reprojection_static.py']:
 assert a['code_sha256'][name]==b['code_sha256'][name]==hashlib.sha256((R/name).read_bytes()).hexdigest(),'Teacher changed'
selected=[(old.parent,s) for s in a['samples'] if s['split'] in ['train','val']]+[(fresh.parent,s) for s in b['samples']]
excluded={x['source_sha256'] for x in a['samples'] if x['split']=='test'};assert not excluded&{s['source_sha256'] for _,s in selected}
assert len({(s['source_sha256'],s['frame']) for _,s in selected})==len(selected)
out.mkdir()
for root,s in selected:
 for name in ['image','mask','boundaries','overlay']:
  src=root/s[name];assert hashlib.sha256(src.read_bytes()).hexdigest()==s['sha256'][name]
  dst=out/s[name];dst.parent.mkdir(parents=True,exist_ok=True);assert not dst.exists();shutil.copyfile(src,dst)
report={k:v for k,v in a.items() if k not in ['samples','sources','frames','by_split','source_manifest','source_manifest_sha256']}
report.update(samples=[s for _,s in selected],sources=[x for x in a['sources'] if x['split']!='test']+b['sources'],frames=len(selected),
 by_split={s:sum(x['split']==s for _,x in selected) for s in ['train','val','test']},
 parent_manifests={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [old,fresh]},excluded_consumed_test_source_sha256=sorted(excluded),
 split_policy='Original train/val unchanged; fresh explicit-offset scratch drives are final test, consumed round-one tests excluded')
(out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['frames','by_split']},indent=2))
