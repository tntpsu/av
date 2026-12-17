"""Freeze enabled/off comparisons only after this source's fresh model PASS."""
from pathlib import Path
import json
import subprocess
import sys
import yaml

D=Path(__file__).resolve().parent
C=D/'repo'
sys.path.insert(0,str(C))
from av_stack.config import load_config
from behavior.coordination_evidence import load_qualification
from tools.export_connected_drive import export
from ssd_native_capture import sha,write,now,check_source,storage_snapshot,require_space

qpath=Path(sys.argv[1]).resolve()
qualification=json.loads(qpath.read_text())
assert qualification['status']=='PASS'
old=json.loads((qpath.parent.parent/'plan.json').read_text())
assert old['baseline_head']==subprocess.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip()
check_source(old)
base=D/'artifacts/matched-exit-c23'
assert json.loads((D/'progress.json').read_text())['status']=='REGISTERED_SAFETY_BASELINE_PASS'
base.mkdir(exist_ok=False)
prior_path=D.parent/'exit-gap-confirmation-c12-20261215/artifacts/admission-traffic-exit-c12/plan.json'
prior=json.loads(prior_path.read_text());case=prior['cells'][0]['case']
assert sha(C/case['track'])==prior['cells'][0]['assets']['track_sha256']
registry=json.loads((C/'tracks/exits/yield_cases.json').read_text())
write(base/'registry.json',registry)
assets={}
for mode in ('enabled','off'):
    a=export(C/case['track'],C/'tests/fixtures/o4_junction_mounted_surface_spec.yml',
             base/'assets'/mode,requested=True,request_station_m=case['request_station_m'])
    p=Path(a['overlay'])
    cfg=yaml.safe_load(p.read_text())
    cfg['behavior']['route_intent'].update(yield_behind=True,coordination_mode=mode)
    if mode=='enabled':
        cfg['behavior']['route_intent']['coordination_qualification']=str(qpath)
    p.write_text(yaml.safe_dump(cfg,sort_keys=False))
    load_qualification(qpath,load_config(p))
    assets[mode]=a
for key in ('track_sha256','surface_sha256','geometry_sha256'):
    assert assets['enabled'][key]==assets['off'][key]==prior['cells'][0]['assets'][key]
cells=[dict(id=regime+'_'+mode,case=case,regime=regime,assets=assets[mode],
            duration_s=case['duration_s'],coordination_mode=mode)
       for regime in ('awake','asleep') for mode in ('enabled','off')]
pins=dict(old['source_sha256'])
for p in [qpath,Path(__file__),D/'assess_matched_exit.py',D/'run_matched_exit.py',D/'confirmation_evidence.py',D/'campaign.py',base/'registry.json',prior_path,*(base/'assets').rglob('*')]:
    if p.is_file():
        pins[str(p)]=sha(p)
rate=old['storage_budget']['reserved_allocation_rate_bytes_per_sim_second']
profile=json.loads((D/'external-capture-destination-20261213.json').read_text())
root=Path(profile['recording_output_root'])/'matched-exit-c23'
assert not root.exists()
require_space(storage_snapshot(root),4*120*rate)
plan=dict(schema_version='exit_coordination_enabled_design_plan_v1',created_at=now().isoformat(),
    baseline_head=old['baseline_head'],purpose='Fresh enabled traffic exit after measured-gap confirmation and fresh complete departure authority and parallel recovery qualification; targeted design only',
    qualifying_full_milestone=False,player=old['player'],checkpoint=old['checkpoint'],
    registry=registry,registry_path=str(base/'registry.json'),cells=cells,source_sha256=pins,
    model_qualification=str(qpath),model_qualification_sha256=sha(qpath),capture_root=str(root),
    storage_budget=dict(reserve_bytes=15*2**30,reserved_allocation_rate_bytes_per_sim_second=rate,
        per_cell_reservation_bytes={c['id']:rate*c['duration_s'] for c in cells},
        total_output_reservation_bytes=rate*sum(c['duration_s'] for c in cells)),
    candidate_index=1,candidate_limit=1,
    acceptance=['All unchanged physical/source/uncertainty/comfort/scoring gates',
        'Exactly one commit and a physical traffic exit',
        'Enabled commit independently replays from original sources',
        'Enabled commit precedes the original derived navigation window',
        'Existing confirmation, refusal, recovery and safety owners retained'],
    pending_families=['identical-world off/awake/asleep comparisons','supported future-unsafe motion',
        'fast rear','own-lane follower','genuine post-commit recovery','blocked platoon',
        'late request','available gap','no request','multi-lane/curved parity','full frozen overnight release'],
    policy='Start with awake_enabled and grade before further capture. Preserve functional failures; never retry unchanged. No implicit build/rebaseline or heavy analysis during capture.')
write(base/'plan.json',plan)
entries=[]
for source,expected in pins.items():
    p=Path(source)
    target=base/'frozen-source-bundle'/str(p).lstrip('/')
    target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['/bin/cp','-c',str(p),str(target)],check=True)
    assert sha(target)==expected and p.stat().st_ino!=target.stat().st_ino
    entries.append(dict(original=source,frozen=str(target),sha256=expected))
write(base/'frozen-source-bundle-manifest.json',entries)
print(json.dumps(dict(status='FROZEN_ENABLED_DESIGN',plan=str(base/'plan.json'),
    model_qualification=str(qpath),source_pins=len(pins),cells=[c['id'] for c in cells]),indent=2))
