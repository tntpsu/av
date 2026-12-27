from copy import deepcopy
from pathlib import Path
import json,struct
import pytest
from serialized_limits import read_runtime_limits

D=Path(__file__).parent
PROJECT=(D/'repo').resolve()/'unity/AVSimulation'


@pytest.mark.parametrize('fault',[None,'version','asset','missing','duplicate','own','own_bool','step_bool','step_nan',
    'step_negative','step_large','playing','driving','not_editor','no_parse_proof','other_car','unknown'])
def test_exact_native_operating_probe_is_bound_to_sources_and_never_claims_a_drive(tmp_path,fault):
    p=json.loads((D/'native-operating-probe.json').read_text())
    if fault=='version':p['engine_version']='other'
    elif fault=='asset':p['files'][0]['sha256']='0'*64
    elif fault=='missing':p['files'].pop()
    elif fault=='duplicate':p['files'][-1]=deepcopy(p['files'][0])
    elif fault=='own':p['maximum_own_speed_mps']=13.
    elif fault=='own_bool':p['maximum_own_speed_mps']=True
    elif fault=='step_bool':p['physics_step_s']=True
    elif fault=='step_nan':p['physics_step_s']=float('nan')
    elif fault=='step_negative':p['physics_step_s']=-.02
    elif fault=='step_large':p['physics_step_s']=.21
    elif fault=='playing':p['play_mode']=True
    elif fault=='driving':p['drive_started']=True
    elif fault=='not_editor':p['source_is_editor']=False
    elif fault=='no_parse_proof':p['corrected_input_native_parse_pass']=False
    elif fault=='other_car':p['car_name']='Other'
    elif fault=='unknown':p['model_qualified']=True
    path=tmp_path/'receipt.json';path.write_text(json.dumps(p))
    if fault:
        with pytest.raises(ValueError):read_runtime_limits(PROJECT,path)
    else:
        result=read_runtime_limits(PROJECT,path)
        assert result['maximum_own_speed_mps']==10.
        assert result['physics_step_s']==0.019999992102384567
        assert result['physics_step_s']!=struct.unpack('!f',struct.pack('!f',.02))[0]
        assert result['native_parse_pass'] and not result['qualifying_motion']


def test_corrected_native_input_contains_the_same_exact_api_step_as_the_receipt():
    p=json.loads((D/'native-operating-probe.json').read_text())
    manifest=json.loads((D/'native-operating-probe.json.corrected-input.json').read_text())
    assert manifest['physics_step_s']==p['physics_step_s']
    assert manifest['maximum_own_speed_mps']==p['maximum_own_speed_mps']
