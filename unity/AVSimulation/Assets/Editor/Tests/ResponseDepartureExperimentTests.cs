using System;
using NUnit.Framework;
using UnityEngine;

public class ResponseDepartureExperimentTests
{
    private static TrackConfig World() => TrackLoader.LoadFromText(
        "name: departure\nlanes: 3\nego_lane: 1\nloop: false\nlane_change_permitted: true\nspeed_limit: 9\n"+
        "traffic_actors:\n  - enabled: true\n    reaction: idm\n    lane: 2\n    travel_direction: same\n"+
        "    gap_response_mode: open\n    gap_response_delta_speed_mps: 1.5\n    idm_max_accel_mps2: 2\n"+
        "    speed_profile:\n      type: constant\n      speed_mps: 9\nsegments:\n  - type: straight\n    length: 6000\n");
    private static ResponseDepartureExperiment.Manifest Pin() => new ResponseDepartureExperiment.Manifest {
        schema="response_departure_experiment_v1",partition="development",scope="monitored_development_departure_no_model_authority",
        case_id="native-departure-test",track_sha256=new string('a',64),surface_sha256=new string('b',64),
        domain_sha256=new string('c',64),model_config_sha256=new string('d',64),model_sources_sha256=new string('e',64),native_tree=new string('f',40),
        origin_lane=1,target_lane=2,lane_count=3,start_time_s=155,end_time_s=175,horizon_s=12,
        signal_start_time_s=60,signal_end_time_s=195,physics_step_s=(double).02f,maximum_own_speed_mps=13,
        actor_speed_upper_mps=new[]{ResponseDepartureExperiment.IdmSpeedCeiling(9,1.5,2,(double).02f)},actor_lanes=new[]{2},
        own_body_length_m=5,actor_body_length_m=5,body_width_m=2.5,own_station_error_m=.1,actor_station_error_m=1
    };
    private static ResponseDepartureExperiment Parse(ResponseDepartureExperiment.Manifest pin=null,TrackConfig world=null,string json=null) {
        string raw=json??JsonUtility.ToJson(pin??Pin());
        return ResponseDepartureExperiment.Parse(raw,RoadJunctionSurface.Sha256(System.Text.Encoding.UTF8.GetBytes(raw)),
            world??World(),new string('a',64),new string('b',64),new string('f',40),13,(double).02f);
    }
    private static ResponseDepartureExperiment Ready() {
        var guard=Parse();guard.Observe(156,9,9,new[]{9.0},true);return guard;
    }
    private static ResponseDepartureExperiment.Receipt Receipt(ResponseDepartureExperiment guard,double now=156,double actor=1500,int physical=1) =>
        guard.Assess(now,7800,physical,1000,new[]{actor},true);

    [Test]
    public void NativePermissionRequiresActualCurrentPhysicsAndFullHorizonGap() {
        var guard=Parse();Assert.IsFalse(Receipt(guard).bounds_valid);
        guard.Observe(156,9,9,new[]{9.0},true);
        var good=Receipt(guard);Assert.IsTrue(good.bounds_valid);Assert.IsTrue(good.new_departure_allowed);
        Assert.Greater(good.minimum_clearance_m,0);Assert.IsFalse(good.committed);
        Assert.IsFalse(Receipt(guard,156.02).bounds_valid);
        Assert.IsFalse(Receipt(guard,156,1045).new_departure_allowed);
        Assert.IsFalse(Receipt(guard,156,995).new_departure_allowed);
        Assert.IsFalse(Receipt(guard,154).new_departure_allowed);
        Assert.IsFalse(Receipt(guard,176).new_departure_allowed);
        Assert.IsFalse(Receipt(guard,156,1500,2).new_departure_allowed);
        Assert.IsFalse(guard.Assess(156,7800,1,1000,new[]{1500.0},false).new_departure_allowed);
    }

    [TestCase("speed")] [TestCase("reverse")] [TestCase("actor")] [TestCase("registry")]
    [TestCase("source")] [TestCase("clock")] [TestCase("nonfinite")]
    public void EveryObservedViolationLatchesWithoutRepairingMotion(string fault) {
        var guard=Ready();double now=156.02,own=9,forward=9;double[] actors={9};bool source=true;
        if(fault=="speed")own=13.001;
        if(fault=="reverse")forward=-.001;
        if(fault=="actor")actors[0]=11;
        if(fault=="registry")actors=new double[0];
        if(fault=="source")source=false;
        if(fault=="clock")now=156.22;
        if(fault=="nonfinite")own=Double.NaN;
        guard.Observe(now,own,forward,actors,source);
        guard.Observe(now+.02,9,9,new[]{9.0},true);
        var receipt=Receipt(guard,now+.02);Assert.IsFalse(receipt.bounds_valid);Assert.IsFalse(receipt.new_departure_allowed);
        Assert.Greater(receipt.violations,0);
    }

    [Test]
    public void ExactCurrentTraceAndDeadlineCanCommitOnlyTheRegisteredAdjacentTarget() {
        var guard=Ready();var receipt=Receipt(guard);
        Assert.IsFalse(guard.AcceptTarget(2,156,"",1,true,156.2,receipt));
        Assert.IsFalse(guard.AcceptTarget(2,156,"session",0,true,156.2,receipt));
        Assert.IsFalse(guard.AcceptTarget(2,156,"session",1,false,156.2,receipt));
        Assert.IsFalse(guard.AcceptTarget(2,156,"session",1,true,155.9,receipt));
        Assert.IsFalse(guard.AcceptTarget(0,156,"session",1,true,156.2,receipt));
        Assert.IsFalse(guard.AcceptTarget(2,156.02,"session",1,true,156.2,receipt));
        Assert.IsTrue(guard.AcceptTarget(2,156,"session",7,true,156.2,receipt));
        var committed=Receipt(guard);Assert.IsTrue(committed.committed);Assert.IsFalse(committed.new_departure_allowed);
        Assert.AreEqual("session",committed.commit_trace_session);Assert.AreEqual(7,committed.commit_trace_seq);
        Assert.IsTrue(guard.AcceptTarget(1,156,"session",8,true,156.2,committed)); // original reachable return
        guard.NoteCompletion(2,1,true);Assert.IsFalse(Receipt(guard).completed);
        guard.NoteCompletion(2,2,false);Assert.IsFalse(Receipt(guard).completed);
        guard.NoteCompletion(1,1,true);Assert.IsFalse(Receipt(guard).completed);
        guard.NoteCompletion(2,2,true);Assert.IsTrue(Receipt(guard).completed);
    }

    [TestCase(false)] [TestCase(true)]
    public void ExistingContinuationKeepsItsOwnerBeyondExperimentHorizon(bool reportCompletion) {
        var guard=Ready();
        Assert.IsTrue(guard.AcceptTarget(2,156,"session",7,true,156.2,Receipt(guard)));
        if(reportCompletion)guard.NoteCompletion(2,2,true);
        double now=156;
        for(int i=0;i<750;i++){now+=.02;guard.Observe(now,9,9,new[]{9.0},true);}
        var r=Receipt(guard,now,1500,2);
        Assert.Greater(now,168);Assert.IsTrue(r.bounds_valid);Assert.IsFalse(r.new_departure_allowed);
        Assert.IsTrue(guard.AcceptTarget(2,now,"session",8,true,now+.2,r));
        Assert.IsFalse(guard.AcceptTarget(2,now,"session",9,true,now-.1,r));
        Assert.IsFalse(guard.AcceptTarget(0,now,"session",10,true,now+.2,r));
        guard.Observe(now+.02,9,9,new[]{11.0},true);
        r=Receipt(guard,now+.02,1500,2);
        Assert.IsFalse(r.bounds_valid);Assert.Greater(r.violations,0);
        Assert.IsTrue(guard.AcceptTarget(2,now+.02,"session",11,true,now+.2,r));
        Assert.IsFalse(r.new_departure_allowed); // violation is never repaired or qualification credit
    }

    [Test]
    public void PrimingRetainsOriginalLaneAndDoesNotEarnMovingEvidence() {
        var guard=Parse();guard.Observe(0,0,0,new[]{9.0},true);
        var r=Receipt(guard,0);Assert.IsFalse(r.bounds_valid);Assert.AreEqual(0,r.native_samples);
        Assert.IsTrue(guard.AcceptTarget(1,0,"session",1,true,.2,r));
        Assert.IsTrue(guard.AcceptTarget(1,0,"session",2,false,-1,r)); // original standing-prime owner
        Assert.IsFalse(guard.AcceptTarget(2,0,"session",2,false,-1,r));
        Assert.IsFalse(guard.AcceptTarget(2,0,"session",1,true,.2,r));
    }

    [TestCase("scope")] [TestCase("tree")] [TestCase("world")] [TestCase("horizon")]
    [TestCase("window")] [TestCase("lane")] [TestCase("cap")] [TestCase("registry")]
    [TestCase("step")] [TestCase("body")] [TestCase("loop")] [TestCase("curve")]
    public void StartupRejectsChangedOrUnsupportedOperatingContract(string fault) {
        var p=Pin();var w=World();
        if(fault=="scope")p.scope="ordinary_exit";
        if(fault=="tree")p.native_tree=new string('a',40);
        if(fault=="world")p.track_sha256=new string('b',64);
        if(fault=="horizon")p.horizon_s=1;
        if(fault=="window")p.signal_end_time_s=176;
        if(fault=="lane")p.target_lane=0;
        if(fault=="cap")p.actor_speed_upper_mps[0]=11;
        if(fault=="registry")p.actor_lanes=new int[0];
        if(fault=="step")p.physics_step_s=.03;
        if(fault=="body")p.own_body_length_m=Double.PositiveInfinity;
        if(fault=="loop")w.loop=true;
        if(fault=="curve")w.segments[0].type="arc";
        // Target zero is also adjacent; it is valid only if explicitly authored.
        if(fault=="lane")p.target_lane=3;
        Assert.Throws<ArgumentException>(()=>Parse(p,w));
    }

    [Test]
    public void ExactFlatSchemaRejectsExtraMissingAndDuplicateMembers() {
        string raw=JsonUtility.ToJson(Pin());
        Assert.Throws<ArgumentException>(()=>Parse(json:raw.Replace("\"partition\":\"development\",","")));
        Assert.Throws<ArgumentException>(()=>Parse(json:raw.Replace("{","{\"exit_permission\":true,")));
        Assert.Throws<ArgumentException>(()=>Parse(json:raw.Replace("{","{\"partition\":\"development\",")));
        Assert.DoesNotThrow(()=>Parse(json:raw));
    }

    [Test]
    public void NativeEulerCeilingIncludesBinary32ProductAndSumRounding() {
        double ceiling=ResponseDepartureExperiment.IdmSpeedCeiling(9,1.5,2,(double).02f);
        Assert.AreEqual(10.540000915527344,ceiling);
        float v=10.5f;v+=2f*.02f;Assert.LessOrEqual(v,ceiling);
        Assert.Throws<ArgumentException>(()=>ResponseDepartureExperiment.FloatCeiling(Double.MaxValue));
    }
}
