from copy import deepcopy
import hashlib,json
import h5py,pytest
from tests.test_coordinated_prediction_validation import recording
from tools.coordinated_prediction_validation import analyze
from tools.response_prediction_validation import project_truth_branch


def packet():
    p=dict(state='shadow',role='executed_keep',source_time_s=10.,path=dict(from_lane=1,to_lane=1),
        response_schema_version='conditional_driver_response_forecast_v1',pruned_modes=[],response_signal_origin='accepted_command',
        command_authority=False,qualified_for_admission=False)
    p['forecasts']={}
    for mode,error in [('open',0.),('hold',50.),('close',100.)]:
        child={k:deepcopy(p[k]) for k in ('source_time_s','role','path','command_authority','qualified_for_admission')}
        child['trace']=[dict(time_s=t,station_m=100+8*t+error,speed_mps=8.,
            actors=[dict(id='traffic/0',station_m=150+7*t,speed_mps=7.)]) for t in (0.,.1,.2)]
        p['forecasts'][mode]=child
    return p


def test_grading_retains_prebound_bad_future_instead_of_switching_to_open(tmp_path):
    raw=tmp_path/'source.h5';recording(raw,'executed_keep');p=packet()
    with h5py.File(raw,'r+') as f:
        rows=[json.loads(v) for v in f['control/route_intent_json'][:]];rows[0]['coordination_prediction']=p
        f['control/route_intent_json'][:]=[json.dumps(v) for v in rows]
    before=hashlib.sha256(raw.read_bytes()).hexdigest()
    report=analyze(raw,tmp_path/'out',project_prediction=lambda v:project_truth_branch(v,'close','accepted_command'))
    assert report['scored_future_points']==2
    assert report['horizon_bands']['to_1s']['station_error_m']['maximum_abs']==pytest.approx(100.)
    assert before==hashlib.sha256(raw.read_bytes()).hexdigest()
    assert set(p['forecasts'])=={'open','hold','close'}


@pytest.mark.parametrize('fault',['missing','epoch','role','origin','pruned','authority','bad_branch'])
def test_projection_cannot_repair_partial_or_mixed_source_forecasts(fault):
    p=packet();branch='close'
    if fault=='missing':p['forecasts'].pop('hold')
    elif fault=='epoch':p['forecasts']['hold']['source_time_s']=9.
    elif fault=='role':p['forecasts']['hold']['role']='executed_commit'
    elif fault=='origin':p['response_signal_origin']='native_probe'
    elif fault=='pruned':p['pruned_modes']=['close']
    elif fault=='authority':p['forecasts']['open']['command_authority']=True
    else:branch='best_future_fit'
    before=deepcopy(p)
    with pytest.raises(ValueError):project_truth_branch(p,branch,'accepted_command')
    assert p==before
