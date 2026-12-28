"""Additional actor-specific attribution; original whole-drive verdict is retained."""
from pathlib import Path
import json,math,sys
import h5py
D=Path(__file__).resolve().parent;sys.path[:0]=[str(D),str(D/'repo')]
import causal_grader_v2 as original


def named_actor_future_risk(prediction,arguments,actor_id):
    """Keep the complete original ego timeline; isolate one actor's risk.

    This is attribution of an already validated full prediction, never a new
    prediction, maneuver authority, or substitute for the full assessment.
    """
    if not isinstance(actor_id,str) or not actor_id:
        raise ValueError('Named source-bound actor required')
    trace=[]
    for point in prediction['trace']:
        selected=[a for a in point['actors'] if a['id']==actor_id]
        if len(selected)!=1:
            raise ValueError('Named actor identity missing or duplicated')
        trace.append(dict(point,actors=selected))
    report=original.assess(prediction=dict(trace=trace),**arguments)
    risks={key:value for key,value in report['checks'].items()
        if key in ('body_clearance','traffic_braking') and value['status']=='fail'
        and value['reason'] in ('actor:'+actor_id,'body_conflict:'+actor_id)}
    return dict(named_risk=bool(risks),checks=risks,metrics=report['metrics'],
        original_ego_timeline_unchanged=True,qualification_credit=False)


def analyze(recording,roles,expected_qualification_sha,*,diagnostic_only=False):
    original.verify_evaluation_sources()
    facts,policy=original.read_facts(recording,'fast_rear_future_unsafe',roles,
        expected_qualification_sha=expected_qualification_sha,diagnostic_only=diagnostic_only)
    named='traffic/'+str(roles['target_rear_actor_index']);j=roles['target_rear_actor_index']
    details=[];seen=set()
    with h5py.File(recording,'r') as f:
        rows=[json.loads(x) for x in f['control/route_intent_json'][:]]
        feedback=[json.loads(x) for x in f['control/lane_feedback_json'][:]]
        network=original.recorded_network(f)
        cfg=json.loads(f['meta/runtime_config_json'][0])
        connection=network.topology.connections[cfg['behavior']['route_intent']['connection_id']]
        for row in rows:
            ref=row.get('coordination_prediction') or {}
            i=ref.get('source_recording_frame')
            if i not in facts.future_unsafe_frames or ref.get('state')!='shadow' or ref.get('role')!='counterfactual_commit_now':
                continue
            if ref['artifact_sha256'] in seen:continue
            seen.add(ref['artifact_sha256'])
            prediction=original.completed_artifact(ref,f.filename)
            first=prediction['trace'][0]
            current_rear=bool(facts.actor_station[i,j]<facts.own_station[i] and
                facts.actor_speed[i,j]-facts.own_speed[i]>=policy['fast_rear_closing_mps'])
            packet=prediction['model_qualification_packet'].encode()
            q=original.verify_qualification(packet,prediction['model_configuration'],
                require_current_sources=not diagnostic_only)
            if q.receipt_sha256!=expected_qualification_sha:raise ValueError('Model receipt differs')
            model_cfg=dict(prediction['model_configuration']);model_cfg['behavior']=dict(lane_change=model_cfg.pop('lane_change'))
            lc=original.LaneChangeConfig.from_config(model_cfg);path=original.LaneChangePath(**prediction['path'])
            layout=list(network.topology.roads[connection.from_road].section(path.u0).layout(path.u0).values())
            cov=feedback[i]['covariance']
            args=dict(path=path,envelope=q.envelope(3*math.sqrt(cov[0][0])),cfg=lc,lane_count=len(layout),
                lane_width_m=layout[path.from_lane][1],lateral_bound_m=3*math.sqrt(cov[1][1])+lc.abort_tracking_margin_m,
                deadline_station_m=connection.decision_station_m,crossing_permitted=True,source_verified=True,
                free_flow_mps=prediction['source_free_flow_mps'],straight_road=True)
            complete=original.assess(prediction=prediction,**args)
            if complete!=prediction['common_assessment']['primary']:raise ValueError('Original full assessment differs')
            result=named_actor_future_risk(prediction,args,named)
            details.append(dict(frame=i,source_time_s=prediction['source_time_s'],actor_id=named,
                artifact_sha256=ref['artifact_sha256'],current_named_rear_closing=current_rear,
                generic_future_unsafe=True,named_future_risk=result['named_risk'],
                named_checks=result['checks'],complete_original_assessment_reproduced=True))
    witnesses=[r['frame'] for r in details if r['current_named_rear_closing'] and r['named_future_risk']]
    return dict(schema='named_fast_rear_attribution_v1',status='PASS' if witnesses else 'NOT_MET',
        failures=[] if witnesses else ['named_fast_rear_future_risk_not_exercised'],
        actor_id=named,generic_future_unsafe_frames=list(facts.future_unsafe_frames),
        named_current_rear_future_unsafe_frames=witnesses,details=details,
        scope='Additional attribution only; every original source/whole-drive/physical/uncertainty/comfort/scoring gate remains',
        diagnostic_only=bool(diagnostic_only),qualification_credit=False)
