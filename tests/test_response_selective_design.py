"""Development metadata/absence contracts; synthetic rows earn no drive credit."""
from copy import deepcopy
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from av_stack.activation_experiment import SCHEMA,SCOPE
from behavior.coordination_evidence import digest,file_sha
from behavior.driver_response_model import ResponseBounds
from behavior.response_hypotheses import ResponseDomain
from tools.response_holdout_registration import (
    PERMISSIONS,SELECTIVE_DESIGN_SPECS,load_design_registration,load_registration,
)
from tools.response_selective_design import assess_off_control,validate_design_sources
from tests.test_response_holdout_registration import registered as holdout_registered
from tests.test_response_observation import scene,transition
from tests.test_driver_response_contract import packet


@pytest.fixture
def selective(tmp_path,holdout_registered):
    _,base,_,save=holdout_registered
    plan=dict(base,schema='driver_response_selective_design_v1',partition='development',cells=[])
    common=plan['production_model_identity'];common_cfg=plan['production_model_configuration']
    auditor=Path(__file__).resolve().parents[1]/'tools/response_activation_validation.py'
    plan['source_sha256'][str(auditor)]=file_sha(auditor)
    for regime in ('awake','asleep'):
        matched=None
        for kind,(branch,role,family,coupled) in SELECTIVE_DESIGN_SPECS.items():
            original_family='recovery' if kind=='off_no_request' else 'departure' if family=='keep' else family
            old=next(c for c in base['cells'] if (c['regime'],c['truth_branch'],c['initial_relative_role'],c['family'])
                ==(regime,branch,role,original_family))
            cell=deepcopy(old);cell.update(design_kind=kind,family=family,collection=dict(coupled=coupled))
            if kind in ('coupled_keep','off_no_request'):cell['id']+='-'+kind
            cid=cell['id'];case=json.loads(Path(old['validation_case']['path']).read_text())
            case.update(id=cid,partition='development',source_selection='no_request_off_control' if kind=='off_no_request'
                else 'current_applied_indication_or_evolving_response_episode' if family=='keep'
                else 'current_keep_before_departure_window_or_selected_maneuver')
            for name in PERMISSIONS:case.pop(name+'_experiment_sha256',None)
            pcfg=deepcopy(common_cfg);permissions={}
            if kind!='off_no_request':
                parent=json.loads(Path(old['permissions']['departure']['path']).read_text());parent['case_id']=cid
                permissions['departure']=save(cid+'-design-parent.json',parent)
                if family=='recovery':
                    child=json.loads(Path(old['permissions']['return']['path']).read_text());child.update(case_id=cid,
                        departure_manifest_sha256=permissions['departure']['sha256'])
                    permissions['return']=save(cid+'-design-return.json',child);case['return_motion_expectation']='return'
                activation={k:parent[k] for k in ('case_id','track_sha256','surface_sha256','domain_sha256',
                    'model_config_sha256','model_sources_sha256','native_tree')}
                activation.update(schema=SCHEMA,partition='development',scope=SCOPE,
                    departure_manifest_sha256=permissions['departure']['sha256'],initial_relative_role=role,start_time_s=60.,end_time_s=100.)
                permissions['activation']=save(cid+'-design-activation.json',activation)
                for name,value in permissions.items():
                    case[name+'_experiment_sha256']=value['sha256'];pcfg['response_'+name+'_experiment_sha256']=value['sha256']
            else:
                pcfg.pop('response_domain_sha256');case.pop('return_motion_expectation',None)
                cell['world']=deepcopy(matched['world'])
            cell.update(permissions=permissions,model_configuration=pcfg,
                producer_model_identity=dict(common,config_sha256=digest(pcfg)),validation_case=save(cid+'-design-case.json',case))
            plan['cells'].append(cell)
            if kind=='behind_recovery':matched=cell
    path=tmp_path/'selective-design.json';path.write_text(json.dumps(plan))
    return path,plan,save


def read_design(fixture):
    path,plan,_=fixture;path.write_text(json.dumps(plan));return load_design_registration(path,file_sha(path))


def test_eight_development_cells_are_distinct_from_full_independent_qualification(selective):
    path,plan,_=selective
    assert read_design(selective)==plan and len(plan['cells'])==8
    assert plan['partition']=='development'
    for cell in plan['cells']:
        assert json.loads(Path(cell['validation_case']['path']).read_text())['partition']=='development'
    with pytest.raises(ValueError):load_registration(path,file_sha(path))
    # This metadata fixture deliberately has the old small actor registry. A
    # successful metadata parse cannot authorize a capture or model receipt.
    with pytest.raises(ValueError,match='Intended 24-actor'):validate_design_sources(plan)


def test_initial_role_source_pin_is_still_required_for_development(selective):
    _,plan,_=selective
    auditor=Path(__file__).resolve().parents[1]/'tools/response_activation_validation.py'
    plan['source_sha256'].pop(str(auditor))
    with pytest.raises(ValueError,match='initial-role auditor source pin required'):read_design(selective)


def test_original_complete_independent_registration_still_requires_and_accepts_all36(holdout_registered):
    path,plan,_,_=holdout_registered
    assert load_registration(path,file_sha(path))==plan and len(plan['cells'])==36
    with pytest.raises(ValueError):load_design_registration(path,file_sha(path))


@pytest.mark.parametrize('fault',['missing_case','extra_case','wrong_kind','wrong_regime','wrong_role','wrong_coupling',
    'off_permission','off_domain_kept','positive_domain_removed','policy_changed'])
def test_partial_mislabeled_or_authorized_off_design_is_rejected(selective,fault):
    _,plan,_=selective
    if fault=='missing_case':plan['cells'].pop()
    elif fault=='extra_case':plan['cells'].append(deepcopy(plan['cells'][0]))
    elif fault=='wrong_kind':plan['cells'][0]['design_kind']='easy_control'
    elif fault=='wrong_regime':plan['cells'][0]['regime']='unknown'
    elif fault=='wrong_role':plan['cells'][0]['initial_relative_role']=1
    elif fault=='wrong_coupling':next(c for c in plan['cells'] if c['design_kind']=='coupled_keep')['collection']['coupled']=False
    elif fault=='off_permission':
        off=next(c for c in plan['cells'] if c['design_kind']=='off_no_request')
        off['permissions']=deepcopy(plan['cells'][0]['permissions'])
    elif fault=='off_domain_kept':
        off=next(c for c in plan['cells'] if c['design_kind']=='off_no_request')
        off['model_configuration']['response_domain_sha256']=plan['domain']['sha256']
        off['producer_model_identity']['config_sha256']=digest(off['model_configuration'])
    elif fault=='positive_domain_removed':
        cell=plan['cells'][0];cell['model_configuration'].pop('response_domain_sha256')
        cell['producer_model_identity']['config_sha256']=digest(cell['model_configuration'])
    else:plan['policy']=dict(plan['policy'],horizon_s=5.)
    with pytest.raises(ValueError):read_design(selective)


def test_off_control_must_match_exact_positive_world_even_when_branch_and_registry_agree(selective,tmp_path):
    _,plan,save=selective;off=next(c for c in plan['cells'] if c['design_kind']=='off_no_request')
    world=tmp_path/'foreign-matched-world.yml';world.write_text(Path(off['world']['path']).read_text()+'\n# different physical source\n')
    off['world']=dict(path=str(world),sha256=file_sha(world));plan['source_sha256'][str(world)]=file_sha(world)
    case=json.loads(Path(off['validation_case']['path']).read_text());case['track_sha256']=file_sha(world)
    off['validation_case']=save('foreign-off-case.json',case)
    with pytest.raises(ValueError,match='exact positive matched world'):read_design(selective)


@pytest.fixture
def off_recording(tmp_path):
    domain=ResponseDomain('traffic/20',tuple(('traffic/'+str(i),9.) for i in range(24)),
        ResponseBounds(1.5,.75,1.,2.,75.),1.1,.2,13.,15.1)
    lanes=tuple(i//8 for i in range(24));scope=dict(maximum_own_speed_mps=13.,actor_speed_upper_mps=[10.54]*24)
    raw,_=scene();base_clock=json.loads(raw['physicsClockJson']);base_applied=json.loads(raw['egoAppliedIndicationJson'])
    clocks=[];applied=[];observed=[];audits=[];rows=[]
    for i in range(4):
        t=60.+i*.02;frame=3000+i
        c=dict(base_clock,unity_frame_count=frame,physics_time_s=t,simulation_time_s=t+.01);clocks.append(json.dumps(c))
        p=dict(base_applied,unity_frame_count=frame,physics_time_s=t,target_lane=-1,side=0,episode_start_physics_s=-1,
            state_change_physics_s=0.,last_event_seq=0,dropped_before_seq=0,events=[],feedback_deadline_physics_s=t+.2)
        applied.append(json.dumps(p));o=packet(frame);a=deepcopy(o['actors'][0])
        a.update(phase=0,role=0,ageS=0.,offsetMps=0.,offsetRateMps2=0.,baseDesiredMps=9.,effectiveDesiredMps=9.)
        o.update(targetLane=-1,side=0,signalProbe=False,lit=False,signalAgeS=0.,
            actors=[dict(deepcopy(a),actorId=j,capable=j==20) for j in range(24)])
        observed.append(json.dumps(o));modes=[0]*24;modes[20]=1
        audits.append(json.dumps(dict(schema=1,unityFrameCount=frame,actorIds=list(range(24)),modes=modes)))
        rows.append(json.dumps(dict(requested=False,lane_change_reason='keep',lane_change_state='keep')))
    path=tmp_path/'synthetic-off.h5'
    with h5py.File(path,'w') as f:
        for name,values in [('physics_clock_json',clocks),('ego_applied_indication_json',applied),
                ('traffic_driver_response_observation_json',observed),('traffic_driver_response_audit_json',audits),
                ('response_departure_experiment_json',['']*4),('response_qualification_json',['']*4)]:
            f.create_dataset('vehicle/'+name,data=values)
        f.create_dataset('vehicle/traffic_actor_count',data=[24]*4);f.create_dataset('vehicle/speed',data=[9.]*4)
        f.create_dataset('vehicle/traffic_actor_speed_mps',data=np.full((4,24),9.))
        f.create_dataset('control/route_intent_json',data=rows)
        f.create_dataset('vehicle/control_client_events_json',data=[json.dumps(dict(events=[dict(stage='enqueued',
            session='session',command_seq=1,event_seq=1,source=dict(feedback={}))]))])
    return path,domain,lanes,scope


def assess(fixture):
    path,domain,lanes,scope=fixture
    with h5py.File(path,'r') as f:return assess_off_control(f,domain,lanes,scope)


def test_off_absence_audit_has_zero_model_credit_and_checks_actual_original_rows(off_recording):
    result=assess(off_recording)
    assert result['status']=='PASS' and result['checked_rows']==4 and result['published_commands']==1
    assert result['model_predictions_scored']==0 and result['independent_qualification_credit'] is False
    assert result['initial_actual_episode_role'] is None


@pytest.mark.parametrize('fault',['native_permission','qualification','response_phase','actual_signal','foreign_audit',
    'other_capability','request','commit','forecast','published_request','dropped_journal','actor_count','actor_cap','source_gap'])
def test_off_audit_refuses_actual_hidden_activity_or_partial_source(off_recording,fault):
    path,_,_,_=off_recording
    with h5py.File(path,'r+') as f:
        if fault in ('native_permission','qualification'):
            key='response_departure_experiment_json' if fault=='native_permission' else 'response_qualification_json'
            f['vehicle/'+key][1]='{"unexpected_permission":true}'
        elif fault in ('response_phase','other_capability'):
            p=json.loads(f['vehicle/traffic_driver_response_observation_json'][1])
            if fault=='response_phase':p['actors'][20].update(phase=1,role=1,ageS=.5)
            else:p['actors'][0]['capable']=True
            f['vehicle/traffic_driver_response_observation_json'][1]=json.dumps(p)
        elif fault=='actual_signal':
            p=json.loads(f['vehicle/ego_applied_indication_json'][1]);t=p['physics_time_s'];e=transition(1,t,2,deadline=t+.2)
            p.update(target_lane=2,side=1,episode_start_physics_s=t,state_change_physics_s=t,last_event_seq=1,events=[e])
            f['vehicle/ego_applied_indication_json'][1]=json.dumps(p)
        elif fault=='foreign_audit':
            p=json.loads(f['vehicle/traffic_driver_response_audit_json'][1]);p['modes'][20]=3
            f['vehicle/traffic_driver_response_audit_json'][1]=json.dumps(p)
        elif fault in ('request','commit','forecast'):
            p=json.loads(f['control/route_intent_json'][1])
            if fault=='request':p['requested']=True
            elif fault=='commit':p['lane_change_reason']='committed'
            else:p['coordination_prediction']=dict(state='shadow',artifact_relative_path='unexpected.json')
            f['control/route_intent_json'][1]=json.dumps(p)
        elif fault in ('published_request','dropped_journal'):
            p=json.loads(f['vehicle/control_client_events_json'][0])
            if fault=='published_request':p['events'][0]['source']['feedback']['indication_request']=dict(target_lane=2)
            else:p['dropped_event_count']=1
            f['vehicle/control_client_events_json'][0]=json.dumps(p)
        elif fault=='actor_count':f['vehicle/traffic_actor_count'][1]=23
        elif fault=='actor_cap':f['vehicle/traffic_actor_speed_mps'][1,23]=20.
        else:
            p=json.loads(f['vehicle/physics_clock_json'][3]);p['physics_time_s']=61.
            f['vehicle/physics_clock_json'][3]=json.dumps(p)
    try:result=assess(off_recording)
    except ValueError:return
    assert result['status']=='NOT_MET' and result['failures']


@pytest.mark.parametrize('development',[False,True])
def test_exact_config_hash_keeps_boolean_and_numeric_flags_distinct(holdout_registered,selective,development):
    if development:path,plan,_=selective
    else:path,plan,_,_=holdout_registered
    cell=plan['cells'][0];cfg=cell['model_configuration']
    original=cfg['lane_change']['enabled'];assert type(original) is bool
    cfg['lane_change']['enabled']=int(original)
    cell['producer_model_identity']['config_sha256']=digest(cfg)
    path.write_text(json.dumps(plan))
    reader=load_design_registration if development else load_registration
    with pytest.raises(ValueError,match='Case producer differs'):reader(path,file_sha(path))


def test_design_grading_cannot_touch_an_existing_assessment_directory(tmp_path):
    from tools.response_selective_design import grade_design_cell
    out=tmp_path/'retained';out.mkdir();sentinel=out/'original.txt';sentinel.write_text('original failed evidence')
    with pytest.raises(ValueError,match='output must be new'):
        grade_design_cell('/absent/plan.json','a'*64,'/absent/acquisition.json','b'*64,'unrun',out)
    assert list(out.iterdir())==[sentinel] and sentinel.read_text()=='original failed evidence'


@pytest.mark.parametrize('fault',[None,'moving','late','post_command','target','foreign_field','hidden_response','missing_after_command'])
def test_off_control_exact_unavailable_startup_never_hides_activity(off_recording,fault):
    path,_,_,_=off_recording
    with h5py.File(path,'r+') as f:
        for i in range(4):
            t=i*.02;c=json.loads(f['vehicle/physics_clock_json'][i]);c['physics_time_s']=t
            f['vehicle/physics_clock_json'][i]=json.dumps(c)
            p=json.loads(f['vehicle/ego_applied_indication_json'][i]);p['physics_time_s']=t
            f['vehicle/ego_applied_indication_json'][i]=json.dumps(p)
        i=1 if fault=='post_command' else 0
        c=json.loads(f['vehicle/physics_clock_json'][i]);t=c['physics_time_s']
        if fault=='late':
            for j in range(4):
                c=json.loads(f['vehicle/physics_clock_json'][j]);c['physics_time_s']+=60.
                f['vehicle/physics_clock_json'][j]=json.dumps(c)
                p=json.loads(f['vehicle/ego_applied_indication_json'][j]);p['physics_time_s']+=60.
                f['vehicle/ego_applied_indication_json'][j]=json.dumps(p)
            t=60.
        default=dict(schema='native_applied_indication_v1',origin='accepted_command',trace_session='',reason='',
            physics_time_s=t,unity_frame_count=c['unity_frame_count'] if fault!='late' else 3000,
            state_change_physics_s=0.,episode_start_physics_s=-1.,feedback_deadline_physics_s=-1.,
            target_lane=-1,side=0,accepted=False,source_fresh=False,trace_seq=0,last_event_seq=0,dropped_before_seq=0,events=[])
        if fault=='target':default.update(target_lane=2,side=1)
        elif fault=='foreign_field':default['foreign_authority']=False
        f['vehicle/ego_applied_indication_json'][i]=json.dumps(default)
        f['vehicle/speed'][i]=6. if fault=='moving' else 0.
        if fault=='hidden_response':
            p=json.loads(f['vehicle/traffic_driver_response_observation_json'][i]);p['actors'][20]['phase']=1
            f['vehicle/traffic_driver_response_observation_json'][i]=json.dumps(p)
        elif fault=='missing_after_command':f['vehicle/ego_applied_indication_json'][2]=''
    if fault is None:
        result=assess(off_recording)
        assert result['status']=='PASS' and result['inactive_startup_rows']==[0]
        assert result['model_predictions_scored']==0 and result['independent_qualification_credit'] is False
    elif fault in ('hidden_response','missing_after_command'):
        assert assess(off_recording)['status']=='NOT_MET'
    else:
        with pytest.raises(ValueError):assess(off_recording)
