from copy import deepcopy
import json
import pytest
from acquisition_lineage import sha,validate

def scene(tmp_path):
    cell=dict(id='awake_control',case=dict(id='control'),duration_s=120)
    keys=('partition','policy','domain','prospective_policy_sha256','model_identity',
        'model_configuration','minimum_future_points_per_cell','minimum_horizon_s',
        'required_driver_desired_speed_schema','development_recording_sha256')
    parent=dict(created_at='2026-12-15T10:00:00-05:00',baseline_head='source',
        player='player',checkpoint='checkpoint',cells=[cell],
        motion_error_contract={k:k for k in keys},source_sha256={'frozen':'hash'})
    path=tmp_path/'parent.json';path.write_text(json.dumps(parent))
    plan=deepcopy(parent);plan['created_at']='2026-12-15T12:00:00-05:00'
    plan['acquisition_lineage']={cell['id']:dict(plan=str(path),plan_sha256=sha(path))}
    plan['source_sha256'][str(path)]=sha(path)
    receipt=dict(cell=deepcopy(cell),acquisition_valid=True,
        started_at='2026-12-15T11:00:00-05:00')
    (tmp_path/'storage-admission.json').write_text(json.dumps(dict(plan_sha256=sha(path))))
    return plan,cell,receipt,tmp_path

def test_retained_drive_uses_its_actual_unchanged_prior_registration(tmp_path):
    assert validate(*scene(tmp_path))

@pytest.mark.parametrize('fault',['changed_parent','wrong_case','invalid_acquisition',
    'before_parent','wrong_admission','numerical_gate','source_drift','wrong_head'])
def test_registration_or_gate_drift_cannot_be_credited(tmp_path,fault):
    plan,cell,receipt,directory=scene(tmp_path)
    path=directory/'parent.json'
    if fault=='changed_parent':path.write_text(path.read_text()+' ')
    elif fault=='wrong_case':receipt['cell']['duration_s']=60
    elif fault=='invalid_acquisition':receipt['acquisition_valid']=False
    elif fault=='before_parent':receipt['started_at']='2026-12-15T09:00:00-05:00'
    elif fault=='wrong_admission':(directory/'storage-admission.json').write_text('{"plan_sha256":"different"}')
    elif fault=='numerical_gate':plan['motion_error_contract']['minimum_horizon_s']=0
    elif fault=='source_drift':plan['source_sha256']['frozen']='changed'
    else:plan['baseline_head']='different'
    with pytest.raises(ValueError):validate(plan,cell,receipt,directory)
