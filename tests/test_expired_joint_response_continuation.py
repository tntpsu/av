"""A real expired joint observer must retain scalar-only witnessed timers."""
import math
import pytest
from perception.junction_feedback import JunctionFeedback
from perception.lane_estimator import ImageNoise
from av_stack.response_capture import observe
from behavior.response_hypotheses import ResponseHistory
from behavior.response_observation import decode_observation
from tests.test_junction_estimator import rig,pixels
from tests.test_preparation_experiment import registered,prepared_scene
from tests.test_response_history_capture import native,camera


@pytest.mark.parametrize('speed',[0.,9.])
def test_genuine_joint_expiry_has_no_control_deadline_but_keeps_measured_active_timers(rig,registered,speed):
    route,_,_=registered
    est=JunctionFeedback(rig[1],'main',1,rig[3].joint_settings,rig[3].settings,ImageNoise(),
        localization_sigma_m=.001,delivery_horizon_s=.2,delivery_uncertainty_m=.0353)
    route.estimator=est
    rt=route.coordination_runtime;reference=ResponseHistory(rt.domain)
    def packet(t):
        # Native speed belongs to the completed step ending at t. The
        # first moving interval is (10.0, 10.02], not (9.98, 10.0].
        p=native(t);p['speed']=speed if t>10. else 0.;point=rig[0].curves['main'].world_point(400.+speed*max(0.,t-10.),0.)
        p['position']=dict(zip('xyz',map(float,point)))
        frame=rig[0].curves['main'].frame(400.+speed*max(0.,t-10.))
        p['angularVelocity']['y']=p['speed']*(-frame.curvature_left_per_m)
        p['wheelSteerAngleActual']=-math.degrees(math.atan(3.6*(-frame.curvature_left_per_m))) if p['speed'] else 0.
        p['trafficActorStationM']=[x+100 for x in p['trafficActorStationM']]
        return p
    def full(t):
        c=camera(t);c['mean'][0]=400.+speed*max(0.,t-10.)
        return decode_observation(packet(t),c,actor_lanes=(1,2,1),lane_count=3)
    for i in range(51):
        t=round(9.+i*.02,2);p=packet(t);est.add_raw(p)
        e=pixels(rig,t,400.,p['unityFrameCount'],left='main/b1',right='main/b2',offset=0.)
        assert est.observe(e,rig[2]),est.inner.last_reason
        if t>=9.9:
            assert observe(route,p,est,t),rt.history_capture
            reference.update(full(t))
    observer=est.inner.observer;seen=False
    for dt in (.02,.04,.08,.12,.16,.22,.30,.38):
        t=10.+dt;p=packet(t);est.add_raw(p);status=est.snapshot(t)
        if dt>.2:
            seen=True
            assert status['state'] is None and status['pose_available'] is False
            assert status['feedback_deadline_physics_s'] is None and status['local_candidate_eligible'] is False
        assert observe(route,p,est,t),dict(status=status,stats=rt.history_capture)
        reference.update(full(t))
        assert est.inner.observer is observer
        if dt>.2:
            with pytest.raises(ValueError,match='fresh qualified camera'):rt.response_history.freeze()
    assert seen
    # A newly accepted image still has to pass the genuine moving quality
    # gates. Repeated real observations may be needed after acceleration.
    for i in range(51):
        t=round(10.4+i*.02,2);p=packet(t);est.add_raw(p)
        assert est.observe(pixels(rig,t,400.+speed*(t-10.),p['unityFrameCount'],left='main/b1',right='main/b2',offset=0.),rig[2])
        assert observe(route,p,est,t),rt.history_capture
        reference.update(full(t))
        if est.snapshot(t)['local_candidate_eligible']:
            assert rt.response_history.freeze()==reference.freeze()
            break
        with pytest.raises(ValueError,match='fresh qualified camera'):rt.response_history.freeze()
    else:pytest.fail('Genuine fresh camera quality never rejoined: '+repr(est.snapshot(t)))
    assert rt.history_capture['active_continuations']>=3


@pytest.mark.parametrize('fault',['pose_claim','state_claim','missing_capture','future_capture','wrong_body','nonfinite_deadline','eligible_claim'])
def test_absent_deadline_cannot_claim_pose_or_omit_causal_source_status(registered,fault):
    from tests.test_response_history_capture import seed
    from tests.test_active_response_continuation import scalar
    route,_,_=registered;rt=seed(route);t=10.04;c=camera(t)
    c.update(local_candidate_eligible=False,state=None,pose_available=False,feedback_deadline_physics_s=None)
    if fault=='pose_claim':c['pose_available']=True
    if fault=='state_claim':c['state']={'unqualified_pose':True}
    if fault=='missing_capture':c['observation_time_s']=None
    if fault=='future_capture':c['observation_time_s']=t+.01
    if fault=='wrong_body':c['input_physics_time_s']=t+.02
    if fault=='nonfinite_deadline':c['feedback_deadline_physics_s']=float('nan')
    if fault=='eligible_claim':c['local_candidate_eligible']=True
    before=rt.response_history.last
    assert not rt.observe_source(native(t),c,lane_count=3,station_source=scalar(t,route))
    assert rt.response_history.last==before and rt.response_history.unavailable_reason is None
