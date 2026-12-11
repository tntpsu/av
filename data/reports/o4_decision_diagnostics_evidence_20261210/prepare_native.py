"""Prospectively freeze traffic-level development inputs and all twelve cells."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import subprocess
import sys

D = Path(__file__).resolve().parent
C = D/'repo'
R = Path('/Users/philtullai/av')
OLD = D.parent/'o4-exit-driving-20261208'
sys.path.insert(0, str(C))
from tools.export_connected_drive import export

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

base = D/'artifacts'/sys.argv[1]
base.mkdir(exist_ok=False)
registry = json.loads((C/'tracks/exits/yield_cases.json').read_text())
assets = {}
for case in registry['cases']:
    if case['id'] not in {'yield_behind','no_gap','no_request'}:continue
    assets[case['id']] = export(
        C/case['track'], C/'tests/fixtures/o4_junction_mounted_surface_spec.yml',
        base/'assets'/case['id'], requested=case['requested'], request_station_m=case['request_station_m'],
    )
import yaml
for case in registry['cases']:
    if case['id'] not in assets:continue
    p=Path(assets[case['id']]['overlay']);value=yaml.safe_load(p.read_text())
    value['behavior']['route_intent']['yield_behind']=case['yield_behind']
    p.write_text(yaml.safe_dump(value,sort_keys=False))
cells = []
for regime in ['awake', 'asleep']:
    for case in registry['cases']:
        if regime+'_'+case['id'] not in {'awake_yield_behind','asleep_yield_behind','awake_no_request','asleep_no_gap'}:continue
        cells.append(dict(id=regime+'_'+case['id'], case=case, regime=regime,
                          assets=assets[case['id']], duration_s=case['duration_s']))
paths = set()
for args in [['ls-files','-z'], ['ls-files','--others','--exclude-standard','-z']]:
    paths.update(p for p in subprocess.check_output(['git',*args],cwd=C,text=True).split('\0') if p)
extensions = {'.py','.cs','.meta','.yml','.yaml','.sh','.unity','.prefab','.shader','.hlsl','.cginc','.asmdef'}
pins = {str(C/p):sha(C/p) for p in sorted(paths)
        if Path(p).suffix in extensions and not p.startswith('data/reports/')}
pins[str(C/'tracks/exits/yield_cases.json')] = sha(C/'tracks/exits/yield_cases.json')
native = json.loads((OLD/'native-followup3/native-sources-final.json').read_text())['files']
for item in native:
    relative = Path(item['path']).relative_to(R)
    p = C/relative
    if str(relative).startswith('unity/AVSimulation/Library/'):
        p = Path(item['path'])  # unchanged dependencies of the reused compiled player
    assert sha(p) == item['sha256'], p
    pins[str(p)] = sha(p)
model = R/'data/segmentation_dataset/checkpoints/segnet_best.pt'
assert sha(model) == '0f248764299ab5b65d5db8b0acb3d07d88929d67bba312ac2cce3af1a641c261'
pins[str(model)] = sha(model)
player = D/'artifacts/private-player/AVSimulation.app'
assert player.is_dir() and player.resolve().is_relative_to(D.resolve())
for root in [base/'assets', player]:
    for p in root.rglob('*'):
        if p.is_file(): pins[str(p)] = sha(p)
for p in player.parent.glob('*stamp*'):
    if p.is_file(): pins[str(p)] = sha(p)
for name in ['prepare_native.py','run_native_batch.py','assess_native_batch.py']:
    p = D/name
    pins[str(p)] = sha(p)
plan = dict(schema_version='traffic_level_development_plan_v1',
            created_at=datetime.now(ZoneInfo('America/New_York')).isoformat(),
            baseline_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip(),
            purpose='targeted read-only decision diagnostics; four selected cases; no original-road full qualification',
            qualifying_full_milestone=False, player=str(player), checkpoint=str(model),
            registry=registry, cells=cells, source_sha256=pins,
            native_dependencies_unchanged=len(native),
            producer_note='Private rebuilt app; same 129 native source/dependency hashes; fresh targeted evidence only.',
            archive_incident=json.loads((D.parent/'traffic-levels-20261209/artifacts/frozen-player-recovery-status.json').read_text()),
            policy='Preserve all attempts; no implicit retry, source rebaseline or simultaneous capture/analysis.')
(base/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print('FROZEN',len(cells),'prospective cells;',len(pins),'inputs;',base,flush=True)
