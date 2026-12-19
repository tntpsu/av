from copy import deepcopy
import pytest
from confirmation_evidence import confirmation_evidence


def history():
    rows=[]
    for t in (0., .4, .8, 1.2):
        rows.append(dict(time_s=t, requested=True, source_available=True,
            lane_change_reason='committed' if t==1.2 else 'awaiting_coordinated_candidate',
            lane_change_safety_margin_mps2=.3,
            traffic=dict(fresh=True,front=True,side=True,rear=True),
            coordination_decision=dict(time_s=t,result='pass' if t==1.2 else 'blocked',
                model_qualification_sha256='a'*64,
                current_gap_confirmation=dict(time_s=t,required_s=1.,elapsed_s=t,
                    target_lane=2,basis='existing_current_measured_gap'))))
    return rows


def test_current_gap_can_confirm_while_future_is_blocked_but_latest_pass_is_required():
    r=history()
    assert confirmation_evidence(r,3,2,1.)['elapsed_s']==1.2
    r[3]['coordination_decision']['result']='blocked'
    with pytest.raises(ValueError):confirmation_evidence(r,3,2,1.)


@pytest.mark.parametrize('fault',['gap','source','traffic','reason','missing','stale','target',
    'qualification','elapsed','required','clock'])
def test_forged_or_interrupted_confirmation_is_rejected(fault):
    r=deepcopy(history());row=r[1];d=row['coordination_decision'];e=d['current_gap_confirmation']
    if fault=='gap':row['lane_change_safety_margin_mps2']=-.01
    elif fault=='source':row['source_available']=False
    elif fault=='traffic':row['traffic']['rear']=False
    elif fault=='reason':row['lane_change_reason']='not_permitted'
    elif fault=='missing':d.pop('current_gap_confirmation')
    elif fault=='stale':d['time_s']=0.
    elif fault=='target':e['target_lane']=0
    elif fault=='qualification':d['model_qualification_sha256']='b'*64
    elif fault=='elapsed':e['elapsed_s']=9.
    elif fault=='required':e['required_s']=.5
    else:row['time_s']=-.4
    with pytest.raises(ValueError):confirmation_evidence(r,3,2,1.)


def test_short_confirmation_cannot_be_relabelled_as_complete():
    r=history()[1:]
    for row in r:row['coordination_decision']['current_gap_confirmation']['elapsed_s']-=.4
    with pytest.raises(ValueError,match='not completed'):confirmation_evidence(r,2,2,1.)


def test_historical_missing_confirmation_has_no_new_qualification_credit():
    r=history()
    for row in r:row['coordination_decision'].pop('current_gap_confirmation')
    with pytest.raises(ValueError):confirmation_evidence(r,3,2,1.)
