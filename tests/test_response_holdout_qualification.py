"""Synthetic collector-contract tests; these are not driving evidence."""
from copy import deepcopy
from dataclasses import asdict,replace
import json
from pathlib import Path
import subprocess

import pytest

from av_stack.config import load_config
from behavior.coordination_evidence import file_sha,production_model_config,production_model_identity
from behavior.driver_response_model import ResponseBounds
from behavior.response_hypotheses import ResponseDomain
from tools.response_holdout_qualification import laboratory_context,laboratory_world,_source_closure


@pytest.fixture
def intended_lab(tmp_path):
    domain=ResponseDomain('traffic/20',tuple(('traffic/'+str(i),9.) for i in range(24)),
        ResponseBounds(1.5,.75,1.,2.,75.),2.,.2,13.,15.1)
    lanes=tuple(i//8 for i in range(24))
    p=tmp_path/'domain.json';p.write_text(json.dumps(dict(schema='driver_response_domain_v1',
        **asdict(domain),actor_lanes=lanes)))
    probe=tmp_path/'probe.json';probe.write_text(json.dumps(dict(schema='unity_departure_operating_parameters_v1',
        physics_step_s=.019999992102384567,maximum_own_speed_mps=13.,source_is_editor=True,
        play_mode=False,drive_started=False,corrected_input_native_parse_pass=True)))
    cfg=load_config()
    r=dict(domain=dict(path=str(p),sha256=file_sha(p)),native_tree='a'*40,
        native_operating_probe=dict(path=str(probe),sha256=file_sha(probe)),
        source_sha256={str(probe):file_sha(probe)},production_model_configuration=production_model_config(cfg),
        production_model_identity=production_model_identity(cfg))
    parsed,actual_lanes,scope=laboratory_context(r)
    assert parsed==domain and actual_lanes==lanes
    actor=dict(enabled=True,reaction='idm',travel_direction='same',speed_profile=dict(type='constant',speed_mps=9.),
        gap_response_mode='off',gap_response_delta_speed_mps=1.5,
        idm_max_accel_mps2=scope['actor_idm_max_accel_mps2'][0],
        idm_comfortable_decel_mps2=scope['idm_comfortable_decel_mps2'],
        idm_min_gap_m=scope['idm_min_gap_m'],idm_time_headway_s=scope['idm_time_headway_s'])
    actors=[dict(deepcopy(actor),lane=lane,start_distance_m=100.+100*i) for i,lane in enumerate(lanes)]
    actors[20].update(gap_response_mode='open',gap_response_delay_s=.75,gap_response_rate_mps2=1.,
        gap_response_jerk_mps3=2.,gap_response_range_m=75.)
    world=dict(loop=False,lanes=3,ego_lane=1,lane_change_permitted=True,start_distance=1000.,speed_limit=12.,
        segments=[dict(type='straight',length=9000.)],traffic_actors=actors,lead_vehicle=dict(enabled=False))
    parent={k:deepcopy(scope[k]) for k in ('physics_step_s','maximum_own_speed_mps','actor_lanes',
        'actor_speed_upper_mps','own_body_length_m','actor_body_length_m','body_width_m',
        'own_station_error_m','actor_station_error_m')}
    parent.update(origin_lane=1,target_lane=2,lane_count=3,horizon_s=12.)
    return r,world,dict(truth_branch='open'),dict(duration_s=350.),parent,domain,lanes,scope


def check(fixture):
    _,world,cell,case,parent,domain,lanes,scope=fixture
    return laboratory_world(world,cell,case,parent,domain,lanes,scope)


def test_actual_24_actor_physics_is_checked_before_any_capture_or_futures(intended_lab):
    report=check(intended_lab)
    assert report['actor_count']==24 and report['responder_id']=='traffic/20'
    assert report['all_actor_domain_checked'] and report['authority'] is False
    assert report['required_open_root_length_m']<report['root_length_m']


@pytest.mark.parametrize('fault',['small_registry','other_responder','other_lane','different_base','narrowed_own_domain'])
def test_smaller_or_different_domain_cannot_authorize_intended_exit(intended_lab,fault):
    r,_,_,_,_,domain,lanes,_=intended_lab
    if fault=='small_registry':
        domain=replace(domain,responder_id='traffic/1',base_preferences=domain.base_preferences[:3]);lanes=lanes[:3]
    elif fault=='other_responder':domain=replace(domain,responder_id='traffic/19')
    elif fault=='other_lane':lanes=lanes[:20]+(1,)+lanes[21:]
    elif fault=='different_base':domain=replace(domain,base_preferences=(('traffic/0',8.),)+domain.base_preferences[1:])
    else:domain=replace(domain,maximum_own_speed_mps=10.)
    p=Path(r['domain']['path']);p.write_text(json.dumps(dict(schema='driver_response_domain_v1',**asdict(domain),actor_lanes=lanes)))
    r['domain']['sha256']=file_sha(p)
    with pytest.raises(ValueError,match='Intended 24-actor'):laboratory_context(r)


@pytest.mark.parametrize('index',[0,8,20,23])
@pytest.mark.parametrize('fault',['disabled','lane','scripted','opposite','scheduled_base','acceleration','deceleration',
    'gap','headway','private_delta','unexpected_responder','spawn_nan'])
def test_every_actor_is_checked_including_non_responder_lanes(intended_lab,index,fault):
    a=intended_lab[1]['traffic_actors'][index]
    changes=dict(disabled=('enabled',False),lane=('lane',(a['lane']+1)%3),scripted=('reaction','scripted'),
        opposite=('travel_direction','opposite'),scheduled_base=('speed_profile',dict(type='accel_at_time',speed_mps=9.)),
        acceleration=('idm_max_accel_mps2',4.),deceleration=('idm_comfortable_decel_mps2',9.),
        gap=('idm_min_gap_m',4.),headway=('idm_time_headway_s',3.),private_delta=('gap_response_delta_speed_mps',.5),
        unexpected_responder=('gap_response_mode','hold' if index==20 else 'open'),spawn_nan=('start_distance_m',float('nan')))
    k,v=changes[fault];a[k]=v
    with pytest.raises(ValueError):check(intended_lab)


@pytest.mark.parametrize('field',['gap_response_delay_s','gap_response_rate_mps2','gap_response_jerk_mps3','gap_response_range_m'])
def test_actual_responder_bounds_cannot_drift_from_unknown_model_domain(intended_lab,field):
    intended_lab[1]['traffic_actors'][20][field]*=2
    with pytest.raises(ValueError,match='response bounds'):check(intended_lab)


@pytest.mark.parametrize('field',['physics_step_s','maximum_own_speed_mps','own_body_length_m','actor_body_length_m',
    'body_width_m','own_station_error_m','actor_station_error_m','horizon_s','actor_speed_upper_mps'])
def test_parent_retains_original_loaded_clock_body_error_and_derived_caps(intended_lab,field):
    parent=intended_lab[4]
    if field=='actor_speed_upper_mps':parent[field][23]=15.1
    else:parent[field]*=1.1
    with pytest.raises(ValueError,match='Departure parent'):check(intended_lab)


def test_root_length_accounts_for_farthest_actor_not_just_ego_or_responder(intended_lab):
    baseline=check(intended_lab)['required_open_root_length_m']
    intended_lab[1]['traffic_actors'][0]['start_distance_m']=7000.
    with pytest.raises(ValueError,match='every original actor'):check(intended_lab)
    intended_lab[1]['segments'][0]['length']=12000.
    report=check(intended_lab)
    assert report['required_open_root_length_m']>baseline
    assert report['required_open_root_length_m']>7000.+intended_lab[-1]['actor_speed_upper_mps'][0]*362.


@pytest.mark.parametrize('fault',['loop','grade','curve','native_probe','foreign_lead','too_fast','zero_limit','negative_actor_spawn','negative_ego_spawn'])
def test_original_geometry_and_operating_assumptions_remain_mandatory(intended_lab,fault):
    world=intended_lab[1]
    if fault=='loop':world['loop']=True
    elif fault=='grade':world['segments'][0]['grade']=.01
    elif fault=='curve':world['segments'][0]['type']='arc'
    elif fault=='native_probe':world['driver_signal_probe_lane']=2
    elif fault=='foreign_lead':world['lead_vehicle']['enabled']=True
    elif fault=='too_fast':world['speed_limit']=15.
    elif fault=='zero_limit':world['speed_limit']=0.
    elif fault=='negative_actor_spawn':world['traffic_actors'][0]['start_distance_m']=-1.
    else:world['start_distance']=-1.
    with pytest.raises(ValueError):check(intended_lab)


def test_frozen_executable_inventory_includes_recorder_root_helpers_and_all_original_graders(tmp_path):
    files=['tools/response_holdout_qualification.py','tools/response_mechanism_validation.py',
        'tools/response_activation_validation.py','tools/response_prediction_validation.py',
        'tools/response_native_capture.py','data/recorder.py','data/formats/data_format.py','bridge/server.py','start_av_stack.sh',
        'requirements.txt','docs/notes.md']
    for name in files:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# original '+name+'\n')
    subprocess.run(['git','init','-q'],cwd=tmp_path,check=True)
    subprocess.run(['git','add','.'],cwd=tmp_path,check=True)
    subprocess.run(['git','-c','user.name=C31 test','-c','user.email=c31-test@example.invalid',
        'commit','-qm','Synthetic source inventory'],cwd=tmp_path,check=True)
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=tmp_path,text=True).strip()
    expected={str(tmp_path/n):file_sha(tmp_path/n) for n in files if n!='docs/notes.md'}
    assert _source_closure(tmp_path,head)==expected
    (tmp_path/'docs/notes.md').write_text('New prose only\n')
    assert _source_closure(tmp_path,head)==expected
    (tmp_path/'data/recorder.py').write_text('# changed executable\n')
    assert _source_closure(tmp_path,head)[str(tmp_path/'data/recorder.py')]!=file_sha(tmp_path/'data/recorder.py')


def test_frozen_revision_without_original_whole_drive_collector_is_rejected(tmp_path):
    subprocess.run(['git','init','-q'],cwd=tmp_path,check=True)
    subprocess.run(['git','-c','user.name=C31 test','-c','user.email=c31-test@example.invalid',
        'commit','--allow-empty','-qm','Incomplete synthetic candidate'],cwd=tmp_path,check=True)
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=tmp_path,text=True).strip()
    with pytest.raises(ValueError,match='complete original collector'):_source_closure(tmp_path,head)


@pytest.mark.parametrize('history,expected',[
    ([],False),([(0.,0),(1.,0),(2.,99)],False),
    ([(0.,0),(1.,0),(2.,1),(4.,101)],True),
    ([(0.,100),(0.,100),(1.,150)],True),
    ([(0.,100),(1.,100)],False),([(0.,100),(1.,99)],False),
    ([(0.,100),(0.,101)],False),([(1.,100),(0.,101)],False),
])
def test_native_physics_counter_must_actually_advance_after_priming(history,expected):
    from tools.response_mechanism_validation import native_monitor_progress
    assert native_monitor_progress(history) is expected
