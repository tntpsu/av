"""Validate each retained drive against its own unchanged prospective plan."""
from pathlib import Path
from datetime import datetime
import hashlib,json

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def validate(plan,cell,receipt,directory):
    binding=plan['acquisition_lineage'][cell['id']]
    parent_path=Path(binding['plan']).resolve()
    if sha(parent_path)!=binding['plan_sha256']:
        raise ValueError('Parent registration changed')
    if plan['source_sha256'].get(str(parent_path))!=binding['plan_sha256']:
        raise ValueError('Parent registration is not in the current source freeze')
    parent=json.loads(parent_path.read_text())
    originals=[c for c in parent['cells'] if c['id']==cell['id']]
    if len(originals)!=1 or originals[0]!=cell or receipt['cell']!=cell:
        raise ValueError('Original prospective case differs')
    if receipt.get('acquisition_valid') is not True:
        raise ValueError('Invalid original acquisition')
    if datetime.fromisoformat(receipt['started_at'])<=datetime.fromisoformat(parent['created_at']):
        raise ValueError('Acquisition predates its actual registration')
    admission=json.loads((Path(directory)/'storage-admission.json').read_text())
    if admission['plan_sha256']!=binding['plan_sha256']:
        raise ValueError('Acquisition was not admitted under its bound parent')
    for key in ('baseline_head','player','checkpoint'):
        if parent[key]!=plan[key]:raise ValueError('Parent executable/assets differ')
    for key in ('partition','policy','domain','prospective_policy_sha256',
        'model_identity','model_configuration','minimum_future_points_per_cell',
        'minimum_horizon_s','required_driver_desired_speed_schema',
        'development_recording_sha256'):
        if parent['motion_error_contract'][key]!=plan['motion_error_contract'][key]:
            raise ValueError('Original numerical/model/partition gate differs: '+key)
    if any(plan['source_sha256'].get(p)!=h for p,h in parent['source_sha256'].items()):
        raise ValueError('Original frozen sources are not retained unchanged')
    return True
