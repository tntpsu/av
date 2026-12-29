using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

/// <summary>
/// Native half of a source-bound response-model qualification. It never drives
/// a body or supplies model predictions. Each new target still needs the
/// Python response union, current camera command and original deadline.
/// </summary>
public sealed class ResponseQualification
{
    [Serializable] public sealed class Scope {
        public string schema, operating_contract, native_tree, domain_sha256,
            model_config_sha256, model_sources_sha256;
        public double physics_step_s, maximum_source_gap_s, minimum_own_speed_mps,
            maximum_own_speed_mps, maximum_actor_speed_mps, own_body_length_m,
            actor_body_length_m, body_width_m, own_station_error_m, actor_station_error_m,
            idm_comfortable_decel_mps2,idm_min_gap_m,idm_time_headway_s;
        public int[] actor_lanes;
        public double[] actor_idm_max_accel_mps2, actor_speed_upper_mps;
    }
    [Serializable] public sealed class Receipt {
        public string schema="native_response_qualification_v1", qualification_sha256,
            native_tree, domain_sha256, model_config_sha256, model_sources_sha256,
            operating_contract="source_bound_monitored_physics_not_general_plant_proof",reason,owner_path_epoch,owner_trace_session;
        public long owner_trace_seq;
        public int owner_origin_lane,owner_target_lane;
        public double physics_time_s,owner_first_physics_time_s=-1;
        public int unity_frame_count,native_samples,violations;
        public bool bounds_valid,source_supported,root_reporting_chart;
        public double[] actor_speed_upper_mps;
        public string operating_profile_sha256;
        public bool operating_support_valid;
        public long operating_observation_seq;
        public double operating_observation_age_s=-1;
    }

    public readonly Scope Pin;
    public readonly string Sha;
    public readonly int LaneCount;
    public readonly ResponseDisplaySupport DisplaySupport;
    private int samples,violations,acceptedTarget=-1,acceptedOrigin=-1;
    private string acceptedEpoch="",acceptedSession="";
    private long acceptedSequence;
    private double firstPhysicsTime=-1;
    private bool executionObserved;
    private sealed class Candidate {
        public string session,epoch;public long sequence;
        public int origin,target;public double admitted,deadline;
    }
    private readonly Queue<Candidate> pending=new Queue<Candidate>();
    private double lastTime=-1,currentOwnSpeed;
    private bool sourceSupported;
    private string failure="";
    private ResponseQualification(Scope pin,string sha,int lanes,bool displayOn=false){Pin=pin;Sha=sha;LaneCount=lanes;DisplaySupport=displayOn ? new ResponseDisplaySupport() : null;}
    private static bool Finite(double v)=>!Double.IsNaN(v)&&!Double.IsInfinity(v);
    private static bool Hex(string s,int n)=>s!=null&&s.Length==n&&s.All(c=>"0123456789abcdef".Contains(c));
    private static JObject Object(string text) => JObject.Parse(text,new JsonLoadSettings {
        DuplicatePropertyNameHandling=DuplicatePropertyNameHandling.Error,
        CommentHandling=CommentHandling.Ignore});
    private static bool Text(JToken p,string k,string value)=>p[k]?.Type==JTokenType.String&&(string)p[k]==value;
    private static bool Flag(JToken p,string k,bool value)=>p[k]?.Type==JTokenType.Boolean&&(bool)p[k]==value;
    private static double Number(JToken p,string k) {
        var t=p[k];if(t==null||(t.Type!=JTokenType.Float&&t.Type!=JTokenType.Integer)||!Finite((double)t))
            throw new ArgumentException("Finite qualification number required: "+k);
        return (double)t;
    }
    private static string Hash(JToken p,string k,int n=64) {
        string s=p[k]?.Type==JTokenType.String ? (string)p[k] : null;
        if(!Hex(s,n))throw new ArgumentException("Explicit qualification hash required: "+k);
        return s;
    }
    private static string DigestSources(JObject value) {
        if(value==null||!value.Properties().Any()||value.Properties().Any(p=>!Hex((string)p.Value,64)))
            throw new ArgumentException("Complete qualified model source hashes required");
        var ordered=new JObject(value.Properties().OrderBy(p=>p.Name,StringComparer.Ordinal).Select(p=>new JProperty(p.Name,p.Value)));
        return RoadJunctionSurface.Sha256(System.Text.Encoding.UTF8.GetBytes(ordered.ToString(Formatting.None)));
    }

    public static ResponseQualification Parse(string json,string expectedSha,TrackConfig track,
        string nativeTree,double ownLimit,double fixedStep)
    {
        if(!Hex(expectedSha,64)||RoadJunctionSurface.Sha256(System.Text.Encoding.UTF8.GetBytes(json))!=expectedSha)
            throw new ArgumentException("Exact qualified response receipt hash required");
        var p=Object(json);
        bool scoped=Text(p,"schema_version","driver_response_holdout_qualification_v3");
        if((!scoped&&!Text(p,"schema_version","driver_response_holdout_qualification_v2"))||!Text(p,"status","PASS")||
           !Text(p,"partition","independent_holdout")||!Flag(p,"driving_release_complete",false))
            throw new ArgumentException("Independent native-bound model qualification required");
        string registration=p["registration_json"]?.Type==JTokenType.String ? (string)p["registration_json"] : null;
        if(registration==null||RoadJunctionSurface.Sha256(System.Text.Encoding.UTF8.GetBytes(registration))!=Hash(p,"registration_sha256"))
            throw new ArgumentException("Frozen independent response registration differs");
        var registered=Object(registration);
        if(!Text(registered,"schema",scoped ? "driver_response_holdout_registration_v2" : "driver_response_holdout_registration_v1")||!Text(registered,"partition","independent_holdout"))
            throw new ArgumentException("Original independent registration required");
        if(scoped) {
            ResponseDisplaySupport.VerifyProfile(p["operating_profile"] as JObject,Hash(p,"operating_profile_sha256"));
            ResponseDisplaySupport.VerifyProfile(registered["operating_profile"] as JObject,Hash(registered,"operating_profile_sha256"));
        }
        else if(p["operating_profile"]!=null||p["operating_profile_sha256"]!=null||registered["operating_profile"]!=null||registered["operating_profile_sha256"]!=null)
            throw new ArgumentException("Legacy evidence cannot grant a scoped operating profile");
        var scope=p["native_scope"] as JObject;
        string[] keys={"schema","operating_contract","native_tree","domain_sha256","model_config_sha256","model_sources_sha256",
            "physics_step_s","maximum_source_gap_s","minimum_own_speed_mps","maximum_own_speed_mps","maximum_actor_speed_mps",
            "own_body_length_m","actor_body_length_m","body_width_m","own_station_error_m","actor_station_error_m",
            "idm_comfortable_decel_mps2","idm_min_gap_m","idm_time_headway_s",
            "actor_lanes","actor_idm_max_accel_mps2","actor_speed_upper_mps"};
        if(scope==null||!new HashSet<string>(scope.Properties().Select(x=>x.Name)).SetEquals(keys))
            throw new ArgumentException("Exact native response scope required");
        foreach(string name in keys.Skip(6).Take(13))Number(scope,name);
        foreach(string name in new[]{"actor_lanes","actor_idm_max_accel_mps2","actor_speed_upper_mps"}) {
            var array=scope[name] as JArray;
            if(array==null||array.Any(v=>name=="actor_lanes" ? v.Type!=JTokenType.Integer :
                (v.Type!=JTokenType.Integer&&v.Type!=JTokenType.Float)||!Finite((double)v)))
                throw new ArgumentException("Typed complete native actor registry required");
        }
        var s=scope.ToObject<Scope>();
        if(!Text(scope,"schema","native_response_qualification_scope_v1")||
           !Text(scope,"operating_contract","source_bound_monitored_physics_not_general_plant_proof")||
           Hash(scope,"native_tree",40)!=nativeTree||registered["native_tree"]?.Value<string>()!=nativeTree||
           Hash(scope,"domain_sha256")!=Hash(p,"domain_sha256")||
           registered["domain"]?["sha256"]?.Value<string>()!=s.domain_sha256||
           Hash(scope,"model_config_sha256")!=p["model_identity"]?["config_sha256"]?.Value<string>()||
           Hash(scope,"model_sources_sha256")!=DigestSources(p["model_identity"]?["source_sha256"] as JObject))
            throw new ArgumentException("Qualified model/native/domain source differs");
        double[] positive={s.physics_step_s,s.maximum_source_gap_s,s.minimum_own_speed_mps,s.maximum_own_speed_mps,
            s.maximum_actor_speed_mps,s.own_body_length_m,s.actor_body_length_m,s.body_width_m,s.own_station_error_m,s.actor_station_error_m,
            s.idm_comfortable_decel_mps2,s.idm_min_gap_m,s.idm_time_headway_s};
        if(positive.Any(v=>!Finite(v)||v<=0)||s.physics_step_s!=fixedStep||fixedStep>s.maximum_source_gap_s||
           s.maximum_source_gap_s>.2||s.maximum_own_speed_mps!=ownLimit||s.minimum_own_speed_mps!=6||
           s.maximum_own_speed_mps<=s.minimum_own_speed_mps||s.own_body_length_m!=5||s.actor_body_length_m!=5||
           s.body_width_m!=2.5||s.own_station_error_m!=.1||s.actor_station_error_m!=1)
            throw new ArgumentException("Original loaded physical response scope differs");
        string probeJson=p["native_operating_probe_json"]?.Type==JTokenType.String ? (string)p["native_operating_probe_json"] : null;
        if(probeJson==null||RoadJunctionSurface.Sha256(System.Text.Encoding.UTF8.GetBytes(probeJson))!=registered["native_operating_probe"]?["sha256"]?.Value<string>())
            throw new ArgumentException("Exact frozen native operating probe required");
        var probe=Object(probeJson);
        if(!Text(probe,"schema","unity_departure_operating_parameters_v1")||!Flag(probe,"source_is_editor",true)||
           !Flag(probe,"play_mode",false)||!Flag(probe,"drive_started",false)||!Flag(probe,"corrected_input_native_parse_pass",true)||
           Number(probe,"maximum_own_speed_mps")!=ownLimit||Number(probe,"physics_step_s")!=fixedStep||
           !JToken.DeepEquals(p["model_identity"],registered["production_model_identity"]))
            throw new ArgumentException("Registered native/model operating source differs");
        var domain=p["response_domain"] as JObject;var bounds=domain?["bounds"] as JObject;
        var bases=domain?["base_preferences"] as JArray;
        if(domain==null||bounds==null||bases==null||Number(domain,"maximum_own_speed_mps")!=s.maximum_own_speed_mps||
           Number(domain,"maximum_actor_speed_mps")!=s.maximum_actor_speed_mps||Number(domain,"maximum_source_gap_s")!=s.maximum_source_gap_s)
            throw new ArgumentException("Native and qualified response domains differ");
        if(track==null||track.loop||!track.laneChangePermitted||track.driverSignalProbeLane>=0||track.lanes<2||
           track.segments.Count==0||track.segments.Any(x=>x.type!="straight"||x.grade!=0)||track.speedLimit<=0||
           track.speedLimit>ownLimit||track.segments.Any(x=>x.speedLimit>ownLimit))
            throw new ArgumentException("Supported straight-root native response world required");
        var actors=new List<LeadVehicleConfig>();
        if(track.leadVehicle!=null&&track.leadVehicle.enabled)actors.Add(track.leadVehicle);
        actors.AddRange(track.trafficActors.Where(a=>a!=null&&a.enabled));
        if(s.actor_lanes==null||s.actor_speed_upper_mps==null||s.actor_idm_max_accel_mps2==null||actors.Count<1||
           actors.Count!=s.actor_lanes.Length||actors.Count!=s.actor_speed_upper_mps.Length||
           actors.Count!=s.actor_idm_max_accel_mps2.Length||actors.Count!=bases.Count)
            throw new ArgumentException("Complete qualified native actor registry required");
        int responders=0;
        for(int i=0;i<actors.Count;i++) {
            var a=actors[i];var pair=bases[i] as JArray;string id="traffic/"+i;
            double accel=a.idmMaxAccelMps2>0 ? a.idmMaxAccelMps2 : 2;
            if(pair==null||pair.Count!=2||pair[0].Type!=JTokenType.String||(string)pair[0]!=id||
               a.reaction!="idm"||a.travelDirection!="same"||a.speedProfileType!="constant"||
               (float)(double)pair[1]!=a.speedMps||a.laneIndex!=s.actor_lanes[i]||a.laneIndex<0||a.laneIndex>=track.lanes||
               s.actor_idm_max_accel_mps2[i]!=accel||a.idmComfortableDecelMps2!=(float)s.idm_comfortable_decel_mps2||
               a.idmMinGapM!=(float)s.idm_min_gap_m||a.idmTimeHeadwayS!=(float)s.idm_time_headway_s||
               s.actor_speed_upper_mps[i]!=ResponseDepartureExperiment.IdmSpeedCeiling(a.speedMps,Number(bounds,"delta_mps"),accel,fixedStep)||
               s.actor_speed_upper_mps[i]>s.maximum_actor_speed_mps)
                throw new ArgumentException("Actual native actor integration domain differs");
            if(DriverGapResponse.ParseMode(a.gapResponseMode)!=DriverGapResponse.Mode.Off) {
                responders++;
                if((string)domain["responder_id"]!=id||a.gapResponseDeltaSpeedMps!=Number(bounds,"delta_mps")||
                   a.gapResponseDelayS!=Number(bounds,"delay_s")||a.gapResponseRateMps2!=Number(bounds,"rate_mps2")||
                   a.gapResponseJerkMps3!=Number(bounds,"jerk_mps3")||a.gapResponseRangeM!=Number(bounds,"range_m"))
                    throw new ArgumentException("Actual potential responder bounds differ");
            }
        }
        if(responders!=1)throw new ArgumentException("One registered potential responder required");
        const string originalPolicy="{\"actor_speed_mps\":0.15,\"actor_speed_rate_mps2\":0.01,\"actor_station_accel_mps2\":0,\"actor_station_m\":1,\"actor_station_rate_mps\":0.05,\"horizon_s\":12,\"own_speed_mps\":1.2,\"own_speed_rate_mps2\":0,\"own_station_accel_mps2\":0,\"own_station_m\":0.1,\"own_station_rate_mps\":0.4}";
        var policy=Object(originalPolicy);var supplied=p["policy"] as JObject;
        string policySha=RoadJunctionSurface.Sha256(System.Text.Encoding.UTF8.GetBytes(originalPolicy));
        if(supplied==null||supplied.Count!=policy.Count||policy.Properties().Any(x=>Number(supplied,x.Name)!=(double)x.Value)||
           !Text(p,"prospective_policy_sha256",policySha)||!Text(registered,"prospective_policy_sha256",policySha))
            throw new ArgumentException("Original prospective error policy required");
        VerifyCells(p,registered,scoped);
        return new ResponseQualification(s,expectedSha,track.lanes,scoped);
    }

    private static void VerifyCells(JObject p,JObject registration,bool scoped) {
        var cells=p["cells"] as JArray;var registered=registration["cells"] as JArray;
        var prospective=p["prospective_cell_ids"] as JArray;
        if(cells==null||registered==null||prospective==null||cells.Count<(scoped ? 24 : 36)||cells.Count!=registered.Count||cells.Count!=prospective.Count)
            throw new ArgumentException("Complete prospective independent whole drives required");
        var ids=new HashSet<string>();var raw=new HashSet<string>();var coverage=new HashSet<string>();
        var coupled=new HashSet<string>();
        var development=p["development_recording_sha256"] as JArray;
        if(development==null||development.Count==0)throw new ArgumentException("Frozen development exclusion ledger required");
        foreach(var cell in cells) {
            string id=cell["id"]?.Type==JTokenType.String ? (string)cell["id"] : null;
            if(String.IsNullOrEmpty(id)||!ids.Add(id)||!Flag(cell,"physical_source_pass",true)||!Text(cell,"status","PASS")||
               !Text(cell,"signal_origin","accepted_command")||Number(cell,"envelope_violations")!=0||Number(cell,"scored_future_points")<=0||
               Number(cell,"maximum_horizon_s")<12||!raw.Add(Hash(cell,"recording_sha256"))||development.Any(x=>(string)x==(string)cell["recording_sha256"]))
                throw new ArgumentException("Every original whole-drive/error gate must pass");
            foreach(string name in new[]{"assessment_sha256","prospective_case_sha256","acquisition_receipt_sha256",
                "physical_assessment_sha256","source_assessment_sha256","mechanism_assessment_sha256","errors_sha256"})Hash(cell,name);
            if(scoped)Hash(cell,"operating_assessment_sha256");
            var match=registered.Where(x=>Text(x,"id",id)).ToArray();
            if(match.Length!=1||!prospective.Any(x=>x.Type==JTokenType.String&&(string)x==id)||
               match[0]["validation_case"]?["sha256"]?.Value<string>()!=(string)cell["prospective_case_sha256"])
                throw new ArgumentException("Registered case identity differs");
            foreach(string key in new[]{"regime","truth_branch","initial_relative_role","family"})
                if(!JToken.DeepEquals(match[0][key],cell[key]))throw new ArgumentException("Registered coverage key differs");
            string display=(string)cell["regime"],mode=(string)cell["truth_branch"],family=(string)cell["family"];
            if(cell["initial_relative_role"]?.Type!=JTokenType.Integer||!(new[]{-1,1}).Contains((int)cell["initial_relative_role"])||
               !(scoped ? new[]{"awake"} : new[]{"awake","asleep"}).Contains(display)||!(new[]{"open","hold","close"}).Contains(mode)||
               !(new[]{"keep","departure","recovery"}).Contains(family))throw new ArgumentException("Registered original coverage required");
            var roles=cell["scored_roles"] as JArray;
            string[] needed=family=="keep" ? new[]{"executed_keep"} : family=="departure" ? new[]{"executed_commit","executed_continuation"} : new[]{"executed_recovery"};
            if(roles==null||needed.Any(role=>!roles.Any(x=>x.Type==JTokenType.String&&(string)x==role)))throw new ArgumentException("Actual executed phases required");
            bool isCoupled=false;
            if(scoped) {
                var kind=match[0]["collection"]?["coupled"];
                if(kind?.Type!=JTokenType.Boolean||cell["coupled"]?.Type!=JTokenType.Boolean||!JToken.DeepEquals(kind,cell["coupled"]))
                    throw new ArgumentException("Explicit matching core/coupled coverage required");
                isCoupled=(bool)kind;
            }
            if(isCoupled) {
                if(family!="keep")throw new ArgumentException("Coupled keep coverage required");
                coupled.Add(display+"/"+mode+"/"+(int)cell["initial_relative_role"]);
            }
            else coverage.Add(display+"/"+mode+"/"+(int)cell["initial_relative_role"]+"/"+family);
        }
        if(coverage.Count!=(scoped ? 18 : 36)||scoped&&coupled.Count!=6||registered.Any(x=>!ids.Contains((string)x["id"])))
            throw new ArgumentException("All registered core/coupled coverage keys and every extra drive must pass");
    }

    public static ResponseQualification Load(TrackConfig track,CarController car) {
        string path=Environment.GetEnvironmentVariable("AV_RESPONSE_QUALIFICATION");
        string hash=Environment.GetEnvironmentVariable("AV_RESPONSE_QUALIFICATION_SHA256");
        if(String.IsNullOrEmpty(path)&&String.IsNullOrEmpty(hash))return null;
        if(String.IsNullOrEmpty(path)||String.IsNullOrEmpty(hash)||car==null||car.groundTruthMode||
           !String.IsNullOrEmpty(Environment.GetEnvironmentVariable("AV_RESPONSE_DEPARTURE_EXPERIMENT"))||
           !String.IsNullOrEmpty(Environment.GetEnvironmentVariable("AV_RESPONSE_DEPARTURE_EXPERIMENT_SHA256")))
            throw new ArgumentException("One complete native qualification owner required");
        var app=new DirectoryInfo(Application.dataPath);
        while(app!=null&&!app.Name.EndsWith(".app",StringComparison.Ordinal))app=app.Parent;
        if(app==null)throw new ArgumentException("Source-stamped private native player required");
        var guard=Parse(File.ReadAllText(path),hash,track,File.ReadAllText(app.FullName+".stamp").Trim(),car.maxSpeed,Time.fixedDeltaTime);
        var body=car.GetComponent<BoxCollider>();
        if(body==null)throw new ArgumentException("Actual native own-body enclosure required");
        Vector3 size=Vector3.Scale(body.size,car.transform.lossyScale);
        if(Math.Abs(size.z)>guard.Pin.own_body_length_m||Math.Abs(size.x)>guard.Pin.body_width_m)
            throw new ArgumentException("Actual own footprint exceeds qualification");
        if((guard.DisplaySupport!=null)!=ResponseDisplaySupport.SelectedEnvironment())
            throw new ArgumentException("Actual native profile selection differs from the qualified scope");
        if(guard.DisplaySupport!=null) {
            guard.DisplaySupport.Observe(ResponseDisplaySupport.Capture());
            if(!guard.DisplaySupport.Supported(Time.realtimeSinceStartupAsDouble))
                throw new ArgumentException("Current display-on console/clock support required");
        }
        return guard;
    }

    private void Reject(string reason){violations++;if(failure=="")failure=reason;}
    public void Observe(double now,double ownSpeed,double forwardSpeed,double[] actorSpeeds,bool supported) {
        if(now==lastTime)return;
        if(!Finite(now)||now<0||lastTime>=0&&(now<lastTime||now-lastTime>Pin.maximum_source_gap_s))Reject("native_physics_epoch_gap");
        lastTime=now;currentOwnSpeed=ownSpeed;sourceSupported=supported;
        if(samples==0&&ownSpeed<Pin.minimum_own_speed_mps)return;
        samples++;
        if(!supported||!Finite(ownSpeed)||!Finite(forwardSpeed)||ownSpeed<0||ownSpeed>Pin.maximum_own_speed_mps||forwardSpeed<0)
            Reject("native_own_motion_outside_qualification");
        if(actorSpeeds==null||actorSpeeds.Length!=Pin.actor_speed_upper_mps.Length)Reject("native_actor_registry_incomplete");
        else for(int i=0;i<actorSpeeds.Length;i++)
            if(!Finite(actorSpeeds[i])||actorSpeeds[i]<0||actorSpeeds[i]>Pin.actor_speed_upper_mps[i])Reject("native_actor_motion_outside_qualification");
    }
    public Receipt Current(double now,int frame,bool root)=>new Receipt {
        qualification_sha256=Sha,native_tree=Pin.native_tree,domain_sha256=Pin.domain_sha256,
        model_config_sha256=Pin.model_config_sha256,model_sources_sha256=Pin.model_sources_sha256,
        physics_time_s=now,unity_frame_count=frame,native_samples=samples,violations=violations,
        bounds_valid=samples>0&&violations==0&&now==lastTime,source_supported=sourceSupported,
        root_reporting_chart=root,actor_speed_upper_mps=Pin.actor_speed_upper_mps,
        operating_profile_sha256=DisplaySupport==null ? null : ResponseDisplaySupport.ProfileSha,
        operating_support_valid=DisplaySupport!=null&&DisplaySupport.Supported(Time.realtimeSinceStartupAsDouble),
        operating_observation_seq=DisplaySupport==null ? 0 : DisplaySupport.Sequence,
        operating_observation_age_s=DisplaySupport==null ? -1 : DisplaySupport.Age(Time.realtimeSinceStartupAsDouble),
        owner_path_epoch=acceptedEpoch,owner_trace_session=acceptedSession,owner_trace_seq=acceptedSequence,
        owner_origin_lane=acceptedOrigin,owner_target_lane=acceptedTarget,owner_first_physics_time_s=firstPhysicsTime,reason=failure=="" ? "qualified_operating_bounds" : failure};
    public void NotePhysicsUse(string session,long sequence,double usedTime) {
        if(executionObserved||String.IsNullOrEmpty(session)||sequence<=0||!Finite(usedTime))return;
        foreach(var candidate in pending) {
            if(candidate.session!=session||candidate.sequence!=sequence||usedTime<candidate.admitted||usedTime>candidate.deadline)continue;
            acceptedTarget=candidate.target;acceptedOrigin=candidate.origin;acceptedEpoch=candidate.epoch;
            acceptedSession=session;acceptedSequence=sequence;firstPhysicsTime=usedTime;executionObserved=true;
            pending.Clear();return;
        }
    }
    public bool AcceptTarget(int target,int physicalLane,double now,string hash,string pathEpoch,string session,long sequence,bool deadlineEnabled,double deadline,bool root) {
        bool fresh=hash==Sha&&deadlineEnabled&&Finite(deadline)&&now<=deadline&&!String.IsNullOrEmpty(session)&&sequence>0;
        if(target==physicalLane) {
            if(fresh&&pathEpoch==""){acceptedTarget=acceptedOrigin=-1;acceptedEpoch=acceptedSession="";acceptedSequence=0;firstPhysicsTime=-1;executionObserved=false;pending.Clear();}
            return true;
        }
        if(!fresh||String.IsNullOrEmpty(pathEpoch)||pathEpoch.Length>256||physicalLane<0||physicalLane>=LaneCount||target<0||target>=LaneCount)return false;
        // An active path and its original-lane return keep their execution
        // owner under loss of new-admission bounds. Completion clears it.
        if(executionObserved&&((target==acceptedTarget&&pathEpoch==acceptedEpoch)||target==acceptedOrigin))return true;
        if(DisplaySupport!=null&&!DisplaySupport.Supported(Time.realtimeSinceStartupAsDouble))return false;
        if(!root||samples==0||violations!=0||!sourceSupported||now!=lastTime||
           currentOwnSpeed<Pin.minimum_own_speed_mps||currentOwnSpeed>Pin.maximum_own_speed_mps||Math.Abs(target-physicalLane)!=1)return false;
        pending.Enqueue(new Candidate {session=session,sequence=sequence,epoch=pathEpoch,origin=physicalLane,
            target=target,admitted=now,deadline=deadline});
        while(pending.Count>ControlCommandTrace.Capacity)pending.Dequeue();
        return true;
    }
}
