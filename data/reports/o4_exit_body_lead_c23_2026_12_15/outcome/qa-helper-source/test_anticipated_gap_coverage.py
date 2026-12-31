from copy import deepcopy
import pytest
from anticipated_gap_coverage import coverage

def scene():
    proposal=dict(desired_speed_schema=1,lane_change_authority=False,cap_mps=8.,
        initial_blockage=dict(current_gap_safe=True,time_s=1.,
            anticipated_follower_risk=dict(actor_id='traffic/1',time_s=1.25,
                model='current_constant_speed_gap_search_only')))
    rows=[dict(yield_plan=deepcopy(proposal)) for _ in range(2)]
    report=dict(forecasts=[dict(frame=0,source_time_s=1.,scored_points=30),
                           dict(frame=1,source_time_s=1.6,scored_points=30)])
    return report,{0,1},rows

def test_distinct_qualified_epochs_exercise_the_new_preparation_choice():
    assert coverage(*scene())['pass_coverage']

@pytest.mark.parametrize('fault',['no_cap','authority','current_unsafe','wrong_actor',
    'missing_warning','unqualified','single_epoch','duplicate_roles'])
def test_flags_or_duplicate_roles_cannot_create_new_branch_coverage(fault):
    report,frames,rows=scene()
    if fault=='unqualified':frames={0}
    elif fault=='single_epoch':report['forecasts']=report['forecasts'][:1]
    elif fault=='duplicate_roles':report['forecasts']=[report['forecasts'][0],dict(report['forecasts'][0],role='other')]
    else:
        for row in rows:
            p=row['yield_plan'];initial=p['initial_blockage']
            if fault=='no_cap':p['cap_mps']=None
            elif fault=='authority':p['lane_change_authority']=True
            elif fault=='current_unsafe':initial['current_gap_safe']=False
            elif fault=='wrong_actor':initial['anticipated_follower_risk']['actor_id']='traffic/0'
            else:initial.pop('anticipated_follower_risk')
    assert not coverage(report,frames,rows)['pass_coverage']
