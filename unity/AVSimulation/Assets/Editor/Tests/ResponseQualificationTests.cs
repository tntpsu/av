using System;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using NUnit.Framework;

/// <summary>Synthetic parser/monitor fixtures, never a native driving receipt.</summary>
public class ResponseQualificationTests
{
    private const string Tree="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private static string H(string s)=>RoadJunctionSurface.Sha256(System.Text.Encoding.UTF8.GetBytes(s));
    private static TrackConfig World(string mode="open")=>TrackLoader.LoadFromText(
        "name: native_qualification_unit\nlanes: 3\nego_lane: 1\nloop: false\nlane_change_permitted: true\nspeed_limit: 9\n"+
        "traffic_actors:\n  - enabled: true\n    reaction: idm\n    lane: 2\n    travel_direction: same\n"+
        "    gap_response_mode: "+mode+"\n    gap_response_delta_speed_mps: 1.5\n    gap_response_delay_s: 0.75\n"+
        "    gap_response_rate_mps2: 1\n    gap_response_jerk_mps3: 2\n    gap_response_range_m: 75\n"+
        "    idm_max_accel_mps2: 2\n    speed_profile:\n      type: constant\n      speed_mps: 9\n"+
        "segments:\n  - type: straight\n    length: 6000\n");
    private static JObject Fixture(bool extra=false) {
        string policyJson="{\"actor_speed_mps\":0.15,\"actor_speed_rate_mps2\":0.01,\"actor_station_accel_mps2\":0,\"actor_station_m\":1,\"actor_station_rate_mps\":0.05,\"horizon_s\":12,\"own_speed_mps\":1.2,\"own_speed_rate_mps2\":0,\"own_station_accel_mps2\":0,\"own_station_m\":0.1,\"own_station_rate_mps\":0.4}";
        double step=(double).02f;
        var identity=new JObject { ["config_sha256"]=new string('b',64),["source_sha256"]=new JObject { ["unit-source.cs"]=new string('c',64) } };
        var scope=JObject.FromObject(new ResponseQualification.Scope {
            schema="native_response_qualification_scope_v1",operating_contract="source_bound_monitored_physics_not_general_plant_proof",
            native_tree=Tree,domain_sha256=new string('d',64),model_config_sha256=new string('b',64),
            model_sources_sha256=H("{\"unit-source.cs\":\""+new string('c',64)+"\"}"),
            physics_step_s=step,maximum_source_gap_s=.2,minimum_own_speed_mps=6,maximum_own_speed_mps=13,maximum_actor_speed_mps=15.1,
            own_body_length_m=5,actor_body_length_m=5,body_width_m=2.5,own_station_error_m=.1,actor_station_error_m=1,
            actor_lanes=new[]{2},actor_idm_max_accel_mps2=new[]{2.0},actor_speed_upper_mps=new[]{ResponseDepartureExperiment.IdmSpeedCeiling(9,1.5,2,step)},
            idm_comfortable_decel_mps2=3,idm_min_gap_m=2,idm_time_headway_s=1.5 });
        var cells=new JArray();var registered=new JArray();var ids=new JArray();
        foreach(string display in new[]{"awake","asleep"})foreach(string mode in new[]{"open","hold","close"})
        foreach(int role in new[]{-1,1})foreach(string family in new[]{"keep","departure","recovery"}) {
            string id=display+"-"+mode+"-"+role+"-"+family;
            var cell=new JObject { ["id"]=id,["regime"]=display,["truth_branch"]=mode,["initial_relative_role"]=role,["family"]=family,
                ["status"]="PASS",["physical_source_pass"]=true,["signal_origin"]="accepted_command",["envelope_violations"]=0,
                ["scored_future_points"]=100,["maximum_horizon_s"]=12.0,["recording_sha256"]=H(id),
                ["scored_roles"]=new JArray(family=="keep" ? new[]{"executed_keep"} : family=="departure" ? new[]{"executed_commit","executed_continuation"} : new[]{"executed_recovery"}) };
            foreach(string field in new[]{"assessment_sha256","prospective_case_sha256","acquisition_receipt_sha256","physical_assessment_sha256",
                "source_assessment_sha256","mechanism_assessment_sha256","errors_sha256"})cell[field]=H(id+field);
            cells.Add(cell);ids.Add(id);
            var c=new JObject();foreach(string k in new[]{"id","regime","truth_branch","initial_relative_role","family"})c[k]=cell[k];
            c["validation_case"]=new JObject { ["sha256"]=cell["prospective_case_sha256"] };registered.Add(c);
        }
        if(extra) {
            var cell=(JObject)cells[0].DeepClone();cell["id"]="registered-extra";cell["recording_sha256"]=H("extra");cells.Add(cell);ids.Add("registered-extra");
            var c=(JObject)registered[0].DeepClone();c["id"]="registered-extra";registered.Add(c);
        }
        var probe=new JObject { ["schema"]="unity_departure_operating_parameters_v1",["maximum_own_speed_mps"]=13.0,["physics_step_s"]=step,
            ["source_is_editor"]=true,["play_mode"]=false,["drive_started"]=false,["corrected_input_native_parse_pass"]=true };
        string probeJson=probe.ToString(Formatting.None);
        var registration=new JObject { ["schema"]="driver_response_holdout_registration_v1",["partition"]="independent_holdout",["native_tree"]=Tree,
            ["domain"]=new JObject { ["sha256"]=scope["domain_sha256"] },["production_model_identity"]=identity.DeepClone(),
            ["native_operating_probe"]=new JObject { ["sha256"]=H(probeJson) },["prospective_policy_sha256"]=H(policyJson),["cells"]=registered };
        string registrationJson=registration.ToString(Formatting.None);
        return new JObject { ["schema_version"]="driver_response_holdout_qualification_v2",["status"]="PASS",["partition"]="independent_holdout",
            ["driving_release_complete"]=false,["native_scope"]=scope,["model_identity"]=identity,["domain_sha256"]=scope["domain_sha256"],
            ["response_domain"]=new JObject { ["responder_id"]="traffic/0",["base_preferences"]=new JArray { new JArray("traffic/0",9.0) },
                ["maximum_own_speed_mps"]=13.0,["maximum_actor_speed_mps"]=15.1,["maximum_source_gap_s"]=.2,
                ["bounds"]=new JObject { ["delta_mps"]=1.5,["delay_s"]=.75,["rate_mps2"]=1.0,["jerk_mps3"]=2.0,["range_m"]=75.0 } },
            ["policy"]=JObject.Parse(policyJson),["prospective_policy_sha256"]=H(policyJson),["registration_json"]=registrationJson,
            ["registration_sha256"]=H(registrationJson),["native_operating_probe_json"]=probeJson,["cells"]=cells,["prospective_cell_ids"]=ids,
            ["development_recording_sha256"]=new JArray(new string('e',64)) };
    }
    private static ResponseQualification Parse(JObject p,TrackConfig world=null) {
        string raw=p.ToString(Formatting.None);
        return ResponseQualification.Parse(raw,H(raw),world??World(),Tree,13,(double).02f);
    }
    private static ResponseQualification Ready() { var g=Parse(Fixture());g.Observe(9.98,9,9,new[]{9.0},true);g.Observe(10,9,9,new[]{9.0},true);return g; }
    private static JObject DisplayOnFixture() {
        var p=Fixture();var r=JObject.Parse((string)p["registration_json"]);
        var cells=new JArray(((JArray)p["cells"]).Where(c=>(string)c["regime"]=="awake").Select(c=>c.DeepClone()));
        var rows=new JArray(((JArray)r["cells"]).Where(c=>(string)c["regime"]=="awake").Select(c=>c.DeepClone()));
        foreach(var c in cells){c["coupled"]=false;c["operating_assessment_sha256"]=H((string)c["id"]+"operating");}
        foreach(var c in rows)c["collection"]=new JObject {["coupled"]=false};
        foreach(var original in cells.Where(c=>(string)c["family"]=="keep").ToArray()) {
            var extra=(JObject)original.DeepClone();string id=(string)extra["id"]+"-coupled";
            extra["id"]=id;extra["coupled"]=true;extra["recording_sha256"]=H(id);extra["prospective_case_sha256"]=H(id+"case");
            extra["operating_assessment_sha256"]=H(id+"operating");
            var row=(JObject)rows.First(c=>(string)c["id"]==(string)original["id"]).DeepClone();
            row["id"]=id;row["collection"]=new JObject {["coupled"]=true};row["validation_case"]=new JObject {["sha256"]=extra["prospective_case_sha256"]};
            cells.Add(extra);rows.Add(row);
        }
        foreach(var value in new[]{p,r}) {
            value["operating_profile"]=JObject.Parse(ResponseDisplaySupport.ProfileJson);
            value["operating_profile_sha256"]=ResponseDisplaySupport.ProfileSha;
        }
        p["schema_version"]="driver_response_holdout_qualification_v3";
        r["schema"]="driver_response_holdout_registration_v2";r["cells"]=rows;
        string text=r.ToString(Formatting.None);p["registration_json"]=text;p["registration_sha256"]=H(text);
        p["cells"]=cells;p["prospective_cell_ids"]=new JArray(cells.Select(c=>(string)c["id"]));
        return p;
    }
    private static ResponseDisplaySupport.Observation DisplayObservation(bool unlocked=true,bool clock=true) {
        double now=UnityEngine.Time.realtimeSinceStartupAsDouble;
        return new ResponseDisplaySupport.Observation {started=now,completed=now,available=true,
            consoleUnlocked=unlocked,displayClock=clock,mainDisplay=17,awakeDisplays=new uint[]{17}};
    }

    [Test] public void ScopedProfileRequiresIts24CasesAndCannotBecomeLegacyEvidence() {
        var p=DisplayOnFixture();var gate=Parse(p);
        Assert.AreEqual(24,((JArray)p["cells"]).Count);Assert.NotNull(gate.DisplaySupport);
        Assert.IsFalse(Target(gate,2)); // No current physical or host observation.
        p["schema_version"]="driver_response_holdout_qualification_v2";
        Assert.Throws<ArgumentException>(()=>Parse(p));
    }
    [TestCase("missing_coupled")][TestCase("coupled_replaces_core")][TestCase("asleep")]
    [TestCase("profile")][TestCase("profile_hash")][TestCase("receipt_role")]
    public void ScopedReceiptRefusesIncompleteOrForeignCoverage(string fault) {
        var p=DisplayOnFixture();var r=JObject.Parse((string)p["registration_json"]);var cells=(JArray)p["cells"];var rows=(JArray)r["cells"];
        if(fault=="missing_coupled") {
            string id=(string)cells.Last["id"];cells.Last.Remove();rows.Last.Remove();
            p["prospective_cell_ids"]=new JArray(cells.Select(c=>(string)c["id"]));
        }
        else if(fault=="coupled_replaces_core") {
            var c=cells.First(x=>(string)x["family"]=="keep");c["coupled"]=true;
            rows.First(x=>(string)x["id"]==(string)c["id"])["collection"]["coupled"]=true;
        }
        else if(fault=="asleep") {cells[0]["regime"]="asleep";rows[0]["regime"]="asleep";}
        else if(fault=="profile")p["operating_profile"]["console_unlocked_required"]=1;
        else if(fault=="profile_hash")r["operating_profile_sha256"]=new string('0',64);
        else cells[0]["coupled"]=true;
        string text=r.ToString(Formatting.None);p["registration_json"]=text;p["registration_sha256"]=H(text);
        Assert.Throws<ArgumentException>(()=>Parse(p));
    }
    [Test] public void LostDisplaySupportBlocksNewTargetsWhileActualAppliedOwnerRetainsRecovery() {
        var g=Parse(DisplayOnFixture());g.Observe(9.98,9,9,new[]{9.0},true);g.Observe(10,9,9,new[]{9.0},true);
        g.DisplaySupport.Observe(DisplayObservation());Assert.IsTrue(Target(g,2));Apply(g);
        g.DisplaySupport.Observe(DisplayObservation(unlocked:false));
        Assert.IsFalse(g.Current(10,300,true).operating_support_valid);
        Assert.IsTrue(Target(g,2));Assert.IsTrue(Target(g,1,"return",physical:2));
        Assert.IsFalse(Target(g,0,"unrelated"));Assert.IsFalse(Target(g,2,deadline:9.99));
        Assert.IsFalse(Target(g,2,hash:new string('0',64)));
    }
    [Test] public void DisplaySupportNeedsFreshCompleteObservationsAndOriginalTopology() {
        var support=new ResponseDisplaySupport();var first=DisplayObservation();support.Observe(first);
        Assert.IsTrue(support.Supported(first.completed));Assert.IsFalse(support.Supported(first.started+.200001));
        var repeated=DisplayObservation();repeated.started=first.started;repeated.completed=first.completed;
        support.Observe(repeated);Assert.IsFalse(support.Supported(first.completed));
        var changed=DisplayObservation();changed.started=first.started+.01;changed.completed=changed.started;
        changed.awakeDisplays=new uint[]{17,18};support.Observe(changed);Assert.IsFalse(support.Supported(changed.completed));
        var restored=DisplayObservation();restored.started=first.started+.02;restored.completed=restored.started;
        support.Observe(restored);Assert.IsTrue(support.Supported(restored.completed));
        var late=DisplayObservation();late.started=first.started+1;late.completed=late.started;
        support.Observe(late);Assert.IsFalse(support.Supported(late.completed));
    }
    [Test] public void RealMacHostProbeIsReadOnlyAndReturnsExplicitAvailability() {
        if(UnityEngine.Application.platform!=UnityEngine.RuntimePlatform.OSXEditor)Assert.Ignore("Actual macOS API probe only");
        var value=ResponseDisplaySupport.Capture();
        Assert.IsTrue(value.available,value.reason);Assert.Greater(value.mainDisplay,0);
        Assert.GreaterOrEqual(value.completed,value.started);
        TestContext.Progress.WriteLine("Read-only host probe: available="+value.available+", unlocked="+value.consoleUnlocked+", displayClock="+value.displayClock);
    }
    [Test] public void HostObservationReceiptDoesNotGrantQualificationOrCommandAuthority() {
        var support=new ResponseDisplaySupport();var observation=DisplayObservation();support.Observe(observation);
        var value=JObject.Parse(UnityEngine.JsonUtility.ToJson(support.Current(10,300,observation.completed)));
        Assert.AreEqual("native_response_operating_support_v1",(string)value["schema"]);
        Assert.AreEqual(ResponseDisplaySupport.ProfileSha,(string)value["operating_profile_sha256"]);
        Assert.IsFalse((bool)value["command_authority"]);Assert.IsFalse((bool)value["qualification_issued"]);
        Assert.IsNull(value["qualification_sha256"]);
    }
    [Test] public void ProfileEnvironmentIsExactAndOptionalForLegacyOperation() {
        string name=Environment.GetEnvironmentVariable(ResponseDisplaySupport.EnvironmentName),hash=Environment.GetEnvironmentVariable(ResponseDisplaySupport.EnvironmentHash);
        try {
            Environment.SetEnvironmentVariable(ResponseDisplaySupport.EnvironmentName,null);Environment.SetEnvironmentVariable(ResponseDisplaySupport.EnvironmentHash,null);
            Assert.IsFalse(ResponseDisplaySupport.SelectedEnvironment());
            Environment.SetEnvironmentVariable(ResponseDisplaySupport.EnvironmentName,"b05_current_speed_display_on_v1");
            Assert.Throws<ArgumentException>(()=>ResponseDisplaySupport.SelectedEnvironment());
            Environment.SetEnvironmentVariable(ResponseDisplaySupport.EnvironmentHash,ResponseDisplaySupport.ProfileSha);
            Assert.IsTrue(ResponseDisplaySupport.SelectedEnvironment());
            Environment.SetEnvironmentVariable(ResponseDisplaySupport.EnvironmentName,"unrestricted");
            Assert.Throws<ArgumentException>(()=>ResponseDisplaySupport.SelectedEnvironment());
        }
        finally {Environment.SetEnvironmentVariable(ResponseDisplaySupport.EnvironmentName,name);Environment.SetEnvironmentVariable(ResponseDisplaySupport.EnvironmentHash,hash);}
    }
    private static bool Target(ResponseQualification g,int lane,string epoch="path-A",double now=10,int physical=1,string hash=null,double deadline=10.2,bool root=true)
        =>g.AcceptTarget(lane,physical,now,hash??g.Sha,epoch,"unit-session",1,true,deadline,root);

    private static void Apply(ResponseQualification gate,long sequence=1,double usedTime=10,string session="unit-session") {
        var trace=new ControlCommandTrace();
        trace.Receive(session,sequence,10,10,300,false,.1f,.2f,0f,10.2);
        trace.CopyInput(true,10,10,300,false,.1f,.2f,0f);
        trace.UsePhysics(usedTime,usedTime,300,true,.1f,.2f,0f);
        string actualSession;long actualSequence;double actualTime;
        Assert.IsTrue(trace.TryGetLastPhysicsSource(out actualSession,out actualSequence,out actualTime));
        gate.NotePhysicsUse(actualSession,actualSequence,actualTime);
    }
    [TestCase("open")][TestCase("hold")][TestCase("close")]
    public void AllPrivateModesUseTheSameQualifiedScope(string mode) { Assert.NotNull(Parse(Fixture(),World(mode))); }
    [Test] public void EveryRegisteredExtraMustPassWithoutReplacingRequiredKeys() {
        var p=Fixture(true);Assert.NotNull(Parse(p));((JObject)p["cells"][36])["envelope_violations"]=1;
        Assert.Throws<ArgumentException>(()=>Parse(p));
    }
    [TestCase("schema")][TestCase("partition")][TestCase("failure")][TestCase("release")][TestCase("registration")]
    [TestCase("tree")][TestCase("step")][TestCase("limit")][TestCase("body")][TestCase("registry")][TestCase("boolean_lane")]
    [TestCase("actor_bound")][TestCase("idm_trait")][TestCase("source")][TestCase("policy")][TestCase("cell")]
    [TestCase("raw_reuse")][TestCase("development")][TestCase("horizon")][TestCase("evidence")][TestCase("role")]
    public void IncompleteOrChangedReceiptIsRejected(string fault) {
        var p=Fixture();var s=(JObject)p["native_scope"];
        switch(fault) {
            case "schema":p["schema_version"]="driver_response_holdout_qualification_v1";break;
            case "partition":p["partition"]="development";break;
            case "failure":p["status"]="NOT_MET";break;
            case "release":p["driving_release_complete"]=true;break;
            case "registration":p["registration_sha256"]=new string('0',64);break;
            case "tree":s["native_tree"]=new string('0',40);break;
            case "step":s["physics_step_s"]=.02;break;
            case "limit":s["maximum_own_speed_mps"]=10;break;
            case "body":s["body_width_m"]=3;break;
            case "registry":s["actor_lanes"]=new JArray(2,2);break;
            case "boolean_lane":s["actor_lanes"]=new JArray(true);break;
            case "actor_bound":s["actor_speed_upper_mps"]=new JArray(15.1);break;
            case "idm_trait":s["idm_time_headway_s"]=2;break;
            case "source":s["model_sources_sha256"]=new string('0',64);break;
            case "policy":p["policy"]["actor_speed_mps"]=.3;break;
            case "cell":((JArray)p["cells"]).RemoveAt(0);break;
            case "raw_reuse":p["cells"][1]["recording_sha256"]=p["cells"][0]["recording_sha256"];break;
            case "development":p["cells"][0]["recording_sha256"]=new string('e',64);break;
            case "horizon":p["cells"][0]["maximum_horizon_s"]=11.95;break;
            case "evidence":((JObject)p["cells"][0]).Remove("acquisition_receipt_sha256");break;
            case "role":p["cells"][0]["scored_roles"]=new JArray();break;
        }
        Assert.Throws<ArgumentException>(()=>Parse(p));
    }
    [TestCase("scripted")][TestCase("opposite")][TestCase("profile")][TestCase("lane")][TestCase("idm")][TestCase("no_responder")]
    public void AQualificationCannotAuthorizeAnUnsupportedLoadedWorld(string fault) {
        var world=World();var a=world.trafficActors[0];
        switch(fault){case "scripted":a.reaction="scripted";break;case "opposite":a.travelDirection="opposite";break;
            case "profile":a.speedProfileType="brake_at_time";break;case "lane":a.laneIndex=1;break;
            case "idm":a.idmMinGapM=3;break;case "no_responder":a.gapResponseMode="off";break;}
        Assert.Throws<ArgumentException>(()=>Parse(Fixture(),world));
    }
    [Test] public void DuplicateJsonAndWrongFileHashCannotAcquirePermission() {
        string text=Fixture().ToString(Formatting.None);
        Assert.Throws<ArgumentException>(()=>ResponseQualification.Parse(text,new string('0',64),World(),Tree,13,(double).02f));
        string duplicate="{\"status\":\"PASS\","+text.Substring(1);
        Assert.Throws<JsonReaderException>(()=>ResponseQualification.Parse(duplicate,H(duplicate),World(),Tree,13,(double).02f));
    }
    [TestCase("sha")][TestCase("deadline")][TestCase("epoch")][TestCase("root")][TestCase("source")][TestCase("speed")][TestCase("lane")]
    public void NewTargetNeedsCurrentQualifiedSourceAndActualCommand(string fault) {
        var g=Ready();
        if(fault=="source")g.Observe(10.02,9,9,new[]{9.0},false);
        if(fault=="speed")g.Observe(10.02,14,14,new[]{9.0},true);
        Assert.IsFalse(Target(g,fault=="lane" ? 3 : 2,epoch:fault=="epoch" ? "" : "path-A",
            hash:fault=="sha" ? new string('0',64) : null,deadline:fault=="deadline" ? 9.9 : 10.2,root:fault!="root"));
    }
    [Test] public void ContinuationAndReturnKeepOwnerButCompletedEpochCannotStartAgain() {
        var g=Ready();Assert.IsTrue(Target(g,2));Apply(g);
        g.Observe(10.02,14,14,new[]{9.0},true);Assert.IsFalse(g.Current(10.02,501,true).bounds_valid);
        Assert.IsTrue(Target(g,2,now:10.02));
        Assert.IsFalse(Target(g,2,epoch:"foreign-path",now:10.02));
        Assert.IsTrue(Target(g,1,epoch:"return-path",physical:2,now:10.02));
        Assert.IsTrue(Target(g,1,epoch:"",physical:1,now:10.02));
        Assert.IsFalse(Target(g,2,epoch:"new-path",physical:1,now:10.02));
    }
    [Test] public void OneLaneBranchKeepsItsCurrentLaneWithoutNewResponseAdmission() {
        var g=Ready();Assert.IsTrue(Target(g,2));
        Assert.IsTrue(Target(g,0,epoch:"",physical:0,root:false));
        Assert.AreEqual(-1,g.Current(10,300,false).owner_target_lane);
        Assert.IsFalse(Target(g,1,epoch:"new-branch-change",physical:0,root:false));
    }
    [Test] public void BridgeAcceptanceAloneCannotRetainANewTargetAfterBoundLoss() {
        var g=Ready();Assert.IsTrue(Target(g,2));
        g.Observe(10.02,14,14,new[]{9.0},true);
        Assert.IsFalse(Target(g,2,now:10.02),"A received command is not an executed maneuver owner");
    }
    [TestCase("foreign",1,10.0)][TestCase("unit-session",2,10.0)]
    [TestCase("unit-session",1,9.98)][TestCase("unit-session",1,10.22)]
    public void ForeignOrOffDeadlinePhysicsDoesNotCreateAnExecutionOwner(string session,long sequence,double usedTime) {
        var g=Ready();Assert.IsTrue(Target(g,2));Apply(g,sequence,usedTime,session);
        g.Observe(10.02,14,14,new[]{9.0},true);Assert.IsFalse(Target(g,2,now:10.02));
        Assert.AreEqual(-1,g.Current(10.02,501,true).owner_target_lane);
    }
    [Test] public void LaterObservationKeepsOriginalOnTimePhysicsWithoutRenewingBounds() {
        var g=Ready();Assert.IsTrue(Target(g,2));g.Observe(10.02,14,14,new[]{9.0},true);
        Apply(g);Assert.IsTrue(Target(g,2,now:10.02));
        var receipt=g.Current(10.02,501,true);Assert.AreEqual(10,receipt.owner_first_physics_time_s);Assert.IsFalse(receipt.bounds_valid);
    }
    [Test] public void LatestWinsUsesTheActuallyAppliedRegisteredCommand() {
        var g=Ready();Assert.IsTrue(Target(g,2));
        Assert.IsTrue(g.AcceptTarget(2,1,10,g.Sha,"path-A","unit-session",2,true,10.2,true));
        Apply(g,2);Assert.AreEqual(2,g.Current(10,300,true).owner_trace_seq);
    }
    [Test] public void AReceivedOrSuppressedTraceHasNoPhysicsSource() {
        var trace=new ControlCommandTrace();trace.Receive("s",1,10,10,300,false,.1f,.2f,0f,10.2);
        string session;long sequence;double time;
        Assert.IsFalse(trace.TryGetLastPhysicsSource(out session,out sequence,out time));
        trace.CopyInput(true,10,10,300,false,.1f,.2f,0f);trace.SuppressPhysics();
        trace.UsePhysics(10.02,10.02,301,true,.1f,.2f,0f);
        Assert.IsFalse(trace.TryGetLastPhysicsSource(out session,out sequence,out time));
    }
    [Test] public void APhysicsBoundViolationCannotBeRepairedByLaterGoodSamples() {
        var g=Ready();g.Observe(10.02,9,9,new[]{20.0},true);g.Observe(10.04,9,9,new[]{9.0},true);
        Assert.Greater(g.Current(10.04,502,true).violations,0);Assert.IsFalse(Target(g,2,now:10.04));
    }
}


/// <summary>Actual CF types plus synthetic lock/login/transition faults; no driving.</summary>
public class ResponseConsolePropertyTests
{
    private const string CF="/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation";
    private const string IO="/System/Library/Frameworks/IOKit.framework/IOKit";
    [System.Runtime.InteropServices.DllImport(IO)] private static extern uint IORegistryGetRootEntry(uint port);
    [System.Runtime.InteropServices.DllImport(IO)] private static extern int IORegistryEntryCreateCFProperties(uint entry,out IntPtr properties,IntPtr allocator,uint options);
    [System.Runtime.InteropServices.DllImport(IO)] private static extern int IOObjectRelease(uint entry);
    [System.Runtime.InteropServices.DllImport(CF)] private static extern IntPtr CFDataCreate(IntPtr allocator,byte[] bytes,long length);
    [System.Runtime.InteropServices.DllImport(CF)] private static extern IntPtr CFPropertyListCreateWithData(IntPtr allocator,IntPtr data,long options,IntPtr format,out IntPtr error);
    [System.Runtime.InteropServices.DllImport(CF)] private static extern void CFRelease(IntPtr value);
    [System.Runtime.InteropServices.DllImport("/usr/lib/libSystem.B.dylib")] private static extern uint getuid();
    private static object Call(string name,params object[] args)=>typeof(ResponseDisplaySupport).GetMethod(
        name,System.Reflection.BindingFlags.Static|System.Reflection.BindingFlags.NonPublic).Invoke(null,args);
    private sealed class Snapshot:IDisposable {
        private IntPtr root;
        public IntPtr Users,Lock;
        public Snapshot(string fault="valid") {
            if(UnityEngine.Application.platform!=UnityEngine.RuntimePlatform.OSXEditor)Assert.Ignore("Actual CoreFoundation typed fixtures only");
            string rootLock=fault=="missing_root"||fault=="missing_locks" ? "" : "<key>IOConsoleLocked</key>"+
                (fault=="root_locked" ? "<true/>" : fault=="root_integer" ? "<integer>0</integer>" : "<false/>");
            string session=fault=="session_false"||fault=="session_locked"||fault=="session_integer" ?
                "<key>CGSSessionScreenIsLocked</key>"+(fault=="session_locked" ? "<true/>" : fault=="session_integer" ? "<integer>0</integer>" : "<false/>") : "";
            uint uid=fault=="foreign_user" ? getuid()+1 : getuid();
            string row="<dict><key>kCGSSessionOnConsoleKey</key>"+(fault=="on_console_integer" ? "<integer>1</integer>" : "<true/>")+
                "<key>kCGSSessionUserIDKey</key><integer>"+uid+"</integer><key>kCGSessionLoginDoneKey</key>"+
                (fault=="login_incomplete" ? "<false/>" : "<true/>")+session+"</dict>";
            string users=fault=="missing_users" ? "" : "<key>IOConsoleUsers</key><array>"+row+(fault=="ambiguous" ? row : "")+"</array>";
            byte[] bytes=System.Text.Encoding.UTF8.GetBytes("<?xml version=\"1.0\"?><plist version=\"1.0\"><dict>"+rootLock+users+"</dict></plist>");
            IntPtr data=CFDataCreate(IntPtr.Zero,bytes,bytes.Length),error;
            try{root=CFPropertyListCreateWithData(IntPtr.Zero,data,0,IntPtr.Zero,out error);if(error!=IntPtr.Zero)CFRelease(error);}
            finally{CFRelease(data);}
            Assert.AreNotEqual(IntPtr.Zero,root);
            Users=(IntPtr)Call("Get",root,"IOConsoleUsers");Lock=(IntPtr)Call("Get",root,"IOConsoleLocked");
        }
        public void Dispose(){if(root!=IntPtr.Zero){CFRelease(root);root=IntPtr.Zero;}}
    }
    [TestCase("valid",true)]
    [TestCase("session_false",true)]
    [TestCase("missing_users",false)]
    [TestCase("ambiguous",false)]
    [TestCase("foreign_user",false)]
    [TestCase("missing_locks",false)]
    [TestCase("missing_root",false)]
    [TestCase("root_locked",false)]
    [TestCase("session_locked",false)]
    [TestCase("login_incomplete",false)]
    public void SelectedPropertiesPreserveExplicitLockAndUniqueLoginRules(string fault,bool expected) {
        using(var s=new Snapshot(fault))Assert.AreEqual(expected,(bool)Call("ConsolePropertiesUnlocked",s.Users,s.Lock));
    }
    [TestCase("root_integer")]
    [TestCase("session_integer")]
    [TestCase("on_console_integer")]
    public void MalformedHostBooleansNeverBecomeUnlocked(string fault) {
        using(var s=new Snapshot(fault)) {
            var error=Assert.Throws<System.Reflection.TargetInvocationException>(()=>Call("ConsolePropertiesUnlocked",s.Users,s.Lock));
            Assert.IsInstanceOf<ArgumentException>(error.InnerException);
        }
    }
    [TestCase("valid",true)]
    [TestCase("root_locked",false)]
    [TestCase("foreign_user",false)]
    [TestCase("session_false",false)]
    [TestCase("missing_root",false)]
    public void MixedPropertyReadsRefuseChangedContentIncludingLockOrLoginTransition(string second,bool expected) {
        using(var a=new Snapshot())using(var b=new Snapshot(second))
            Assert.AreEqual(expected,(bool)Call("StableConsoleProperties",a.Users,a.Lock,b.Users,b.Lock));
    }
    [Test] public void ActualMacSelectedReadsMatchOriginalWholeRootConsoleResult() {
        if(UnityEngine.Application.platform!=UnityEngine.RuntimePlatform.OSXEditor)Assert.Ignore("Actual macOS parity probe only");
        uint root=IORegistryGetRootEntry(0);Assert.AreNotEqual(0,root);
        double originalMs=0,currentMs=0;
        try {
            for(int i=0;i<12;i++) {
                IntPtr properties=IntPtr.Zero;
                var clock=System.Diagnostics.Stopwatch.StartNew();
                Assert.AreEqual(0,IORegistryEntryCreateCFProperties(root,out properties,IntPtr.Zero,0));
                originalMs+=clock.Elapsed.TotalMilliseconds;
                try {
                    bool expected=(bool)Call("ConsolePropertiesUnlocked",Call("Get",properties,"IOConsoleUsers"),Call("Get",properties,"IOConsoleLocked"));
                    clock.Restart();var observed=ResponseDisplaySupport.Capture();currentMs+=clock.Elapsed.TotalMilliseconds;
                    Assert.IsTrue(observed.available,observed.reason);Assert.AreEqual(expected,observed.consoleUnlocked);
                }
                finally {if(properties!=IntPtr.Zero)CFRelease(properties);}
            }
        }
        finally {IOObjectRelease(root);}
        TestContext.WriteLine("Read-only component measurement, not driving credit: complete Root copy mean ms="+
            originalMs/12+"; current complete Capture mean ms="+currentMs/12);
    }
}
