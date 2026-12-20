"""Purpose withdrawal is distinct from a hazard; existing recovery still owns it.

No runtime source verifier populates this input yet. These are planner-only
interface checks, not driving permission or physical-return qualification.
"""
from copy import deepcopy
from dataclasses import replace
import math

import pytest

from behavior.lane_change import LaneChangeCancellation,LaneChangePlanner,LaneTraffic
from tests.test_lane_change_behavior import _cfg,_obs


def active(progress=.15):
    p=LaneChangePlanner(_cfg(tracking_overhead_ratio=.5,abort_tracking_margin_m=.2))
    traffic=LaneTraffic();traffic.add(2,31.,10.)
    for t in (0.,.5,1.):decision=p.step(_obs(t,traffic,v=12.6,v0=15.))
    assert decision.state=='changing' and decision.path.to_lane==1
    obs=_obs(2.,traffic,v=12.6,v0=15.,station=p.path.u0+progress*p.path.length_m,physical=2,target=1)
    request=LaneChangeCancellation('unit-request','a'*64,LaneChangeCancellation.path_digest(p.path),
        obs.t,obs.station_m,obs.speed_mps,obs.t+.2,p.origin_lane,p.target,obs.physical_lane,obs.lane_count,obs.lane_width_m)
    return p,obs,request


def test_current_explicit_purpose_can_withdraw_through_existing_return_without_fake_hazard():
    p,obs,request=active()
    decision=p.step(replace(obs,cancellation=request))
    assert decision.state=='abort' and decision.reason=='cancelled_by_request'
    assert decision.target_lane==2 and decision.cancellation_request_id==request.request_id
    assert decision.safety_margin_mps2>0 and decision.abort_clearance_m>=p.cfg.abort_tracking_margin_m
    assert decision.path.to_lane==2 and decision.path.to_dict()['two_phase']


def test_late_request_keeps_continuation_and_existing_unreachable_return_diagnostic():
    p,obs,request=active(.35)
    before=p.path
    d=p.step(replace(obs,cancellation=request))
    assert d.state=='changing' and d.reason=='committed_past_abort_point' and d.target_lane==1
    assert d.path==before and d.abort_clearance_m<p.cfg.abort_tracking_margin_m
    assert d.cancellation_request_id==''


@pytest.mark.parametrize('fault',['source_epoch','station','speed','physical_lane','lane_width','path','request_type','regime','legacy_rule','legacy_path'])
def test_mismatched_or_unsupported_request_has_identical_ordinary_continuation(fault):
    p,obs,request=active();baseline=deepcopy(p)
    if fault=='source_epoch':request=replace(request,time_s=request.time_s-.02)
    if fault=='station':request=replace(request,station_m=request.station_m+.01)
    if fault=='speed':request=replace(request,speed_mps=request.speed_mps+.01)
    if fault=='physical_lane':request=replace(request,physical_lane=1)
    if fault=='lane_width':request=replace(request,lane_width_m=3.7)
    if fault=='path':request=replace(request,path_sha256='b'*64)
    if fault=='request_type':request={'source_sha256':'a'*64,'return_requested':True}
    if fault=='regime':obs=replace(obs,regime_is_lmpc=False)
    if fault=='legacy_rule':p.cfg.abort_decision=baseline.cfg.abort_decision='progress'
    if fault=='legacy_path':p.cfg.abort_path_sizing=baseline.cfg.abort_path_sizing='full_change'
    a=baseline.step(obs);b=p.step(replace(obs,cancellation=request))
    for key,value in vars(a).items():
        other=getattr(b,key)
        if isinstance(value,float) and math.isnan(value):assert math.isnan(other)
        else:assert value==other
    assert b.reason=='changing'


def test_real_safety_hazard_retains_original_reason_and_owner_when_purpose_also_withdraws():
    p,obs,request=active();traffic=deepcopy(obs.traffic);traffic.add(1,-6.,15.)
    d=p.step(replace(obs,traffic=traffic,cancellation=request))
    assert d.state=='abort' and d.reason=='aborted_follower' and d.safety_margin_mps2<0
    assert d.cancellation_request_id==''


@pytest.mark.parametrize('field,value',[('time_s',True),('station_m',float('nan')),('speed_mps',-1.),
    ('feedback_deadline_s',1.),('origin_lane',True),('lane_width_m',0.),('source_sha256',''),('path_sha256','future'),('request_id','')])
def test_invalid_request_cannot_be_constructed(field,value):
    _,_,request=active()
    with pytest.raises(ValueError):replace(request,**{field:value})


def test_camera_source_at_nine_mps_binds_the_same_existing_return_geometry():
    from dataclasses import asdict
    from tests.test_return_support import source_and_motion
    from behavior.return_support import assess_source,capture_source
    from behavior.lane_change import LaneChangeObservation
    camera,raw,motion,cfg=source_and_motion()
    support=assess_source(capture_source(camera,raw),motion,cfg)
    assert support['state']=='current_source_observed' and support['nominal_return_origin_clearance_m']>0
    planner=LaneChangePlanner(cfg)
    planner.state='changing';planner.path=motion.path;planner.origin_lane=1;planner.target=2
    obs=LaneChangeObservation(motion.time_s,motion.station_m,motion.speed_mps,9.,3,3.6,1,2,LaneTraffic())
    request=LaneChangeCancellation('source-unit',support['source_sha256'],LaneChangeCancellation.path_digest(motion.path),
        obs.t,obs.station_m,obs.speed_mps,camera['feedback_deadline_physics_s'],1,2,1,3,3.6)
    d=planner.step(replace(obs,cancellation=request))
    assert d.reason=='cancelled_by_request' and d.target_lane==1
    assert asdict(d.path)==support['return_path']
    assert d.path.arrest.peak_lateral_accel(9.)<=cfg.abort_lateral_accel_budget_mps2+1e-8


def test_existing_positional_decision_time_field_keeps_its_original_meaning():
    from behavior.lane_change import LaneChangeDecision
    d=LaneChangeDecision(1,'changing','changing',0.,3.,5.,60.,.2,2,None,.4,.5,3.2)
    assert d.in_lane_predicted_s==3.2 and d.cancellation_request_id==''


def test_boolean_current_epoch_cannot_alias_a_numeric_cancellation_source():
    p,obs,request=active();request=replace(request,time_s=1.)
    assert not request.matches(replace(obs,t=True),p.path,p.origin_lane)
