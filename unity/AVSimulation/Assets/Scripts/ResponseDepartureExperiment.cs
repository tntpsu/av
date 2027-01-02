using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using UnityEngine;

/// <summary>
/// Independent permission for a registered research maneuver. Physical limits
/// are monitored operating assumptions, not a guarantee about arbitrary PhysX
/// impulses. No steering, pose, velocity, speed target or actor state is written.
/// </summary>
public sealed class ResponseDepartureExperiment
{
    [Serializable] public sealed class Manifest
    {
        public string schema, partition, scope, case_id, track_sha256, surface_sha256,
            domain_sha256, model_config_sha256, model_sources_sha256, native_tree;
        public int origin_lane, target_lane, lane_count;
        public double start_time_s, end_time_s, horizon_s, signal_start_time_s,
            signal_end_time_s, physics_step_s, maximum_own_speed_mps,
            own_body_length_m, actor_body_length_m, body_width_m,
            own_station_error_m, actor_station_error_m;
        public double[] actor_speed_upper_mps;
        public int[] actor_lanes;
    }

    [Serializable] public sealed class Receipt
    {
        public string schema = "native_departure_permission_v1", manifest_sha256, case_id,
            native_tree, reason, operating_contract = "source_bound_monitored_physics_not_general_plant_proof";
        public double physics_time_s, maximum_own_speed_mps, maximum_observed_own_speed_mps,
            minimum_clearance_m, commit_physics_time_s = -1;
        public int unity_frame_count, native_samples, violations;
        public double[] actor_speed_upper_mps;
        public bool bounds_valid, new_departure_allowed, committed, completed;
        public string commit_trace_session = "";
        public long commit_trace_seq;
        [NonSerialized] internal bool clearanceValid;
    }

    public readonly Manifest Pin;
    public readonly string Sha;
    public bool Committed { get; private set; }
    public bool Completed { get; private set; }
    private int samples, violations;
    private string failure = "";
    private double lastTime = -1, largestOwnSpeed, commitTime = -1;
    private string commitSession = "";
    private long commitSequence;

    // Receipt, Update and FixedUpdate can see different commands. Reserve the
    // one departure at admission, then bind only the input used by physics.
    private struct Admission {
        public long sequence;
        public double time, deadline;
    }
    private readonly List<Admission> pending = new List<Admission>();
    private string reservedSession;
    private bool returning;

    private ResponseDepartureExperiment(Manifest pin, string sha) { Pin=pin; Sha=sha; }
    private static bool Finite(double value) => !Double.IsNaN(value) && !Double.IsInfinity(value);
    private static bool Hex(string value, int length) => value!=null && value.Length==length && value.All(c=>"0123456789abcdef".Contains(c));
    private static double Up(double value) {
        if(!Finite(value)) throw new ArgumentException("Nonfinite clearance arithmetic");
        if(value==0) return Double.Epsilon;
        double result=BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(value)+(value>0 ? 1 : -1));
        if(!Finite(result))throw new ArgumentException("Clearance arithmetic overflow");
        return result;
    }
    private static double Down(double value) => -Up(-value);
    public static double FloatCeiling(double value) {
        if(!Finite(value)||value<0) throw new ArgumentException("Invalid native physical upper bound");
        float rounded=(float)value;
        if(rounded<value) rounded=BitConverter.ToSingle(BitConverter.GetBytes(BitConverter.ToInt32(BitConverter.GetBytes(rounded),0)+1),0);
        if(!float.IsFinite(rounded)) throw new ArgumentException("Native physical bound overflow");
        return rounded;
    }
    public static double IdmSpeedCeiling(double baseSpeed,double delta,double acceleration,double step) {
        if(!Finite(baseSpeed)||!Finite(delta)||!Finite(acceleration)||!Finite(step)||baseSpeed<=0||delta<0||acceleration<=0||step<=0)
            throw new ArgumentException("Explicit native IDM physical parameters required");
        return FloatCeiling(FloatCeiling(baseSpeed+delta)+FloatCeiling(acceleration*step));
    }
    private static double Radius(double length,double width) => Up(Up(Math.Sqrt(Up(Up(length*length)+Up(width*width))))/2);

    public static ResponseDepartureExperiment Parse(string json,string expectedSha,TrackConfig track,
        string trackSha,string surfaceSha,string nativeTree,double ownLimit,double fixedStep)
    {
        if(!Hex(expectedSha,64)||RoadJunctionSurface.Sha256(System.Text.Encoding.UTF8.GetBytes(json))!=expectedSha)
            throw new ArgumentException("Registered native experiment hash differs");
        string[] keys={"schema","partition","scope","case_id","track_sha256","surface_sha256","domain_sha256",
            "model_config_sha256","model_sources_sha256","native_tree","origin_lane","target_lane","lane_count",
            "start_time_s","end_time_s","horizon_s","signal_start_time_s","signal_end_time_s","physics_step_s",
            "maximum_own_speed_mps","actor_speed_upper_mps","actor_lanes","own_body_length_m","actor_body_length_m",
            "body_width_m","own_station_error_m","actor_station_error_m"};
        var members=Regex.Matches(json,"\"([^\"\\\\]+)\"\\s*:").Cast<Match>().Select(m=>m.Groups[1].Value).ToArray();
        if(members.Length!=keys.Length||members.Distinct().Count()!=keys.Length||!new HashSet<string>(members).SetEquals(keys))
            throw new ArgumentException("Exact flat native experiment schema required");
        var p=JsonUtility.FromJson<Manifest>(json);
        if(p==null||p.schema!="response_departure_experiment_v1"||p.partition!="development"||
           p.scope!="monitored_development_departure_no_model_authority"||String.IsNullOrEmpty(p.case_id)||
           p.track_sha256!=trackSha||p.surface_sha256!=surfaceSha||p.native_tree!=nativeTree||!Hex(nativeTree,40)||
           !Hex(p.domain_sha256,64)||!Hex(p.model_config_sha256,64)||!Hex(p.model_sources_sha256,64))
            throw new ArgumentException("Explicit source-bound development experiment required");
        double[] values={p.start_time_s,p.end_time_s,p.horizon_s,p.signal_start_time_s,p.signal_end_time_s,
            p.physics_step_s,p.maximum_own_speed_mps,p.own_body_length_m,p.actor_body_length_m,p.body_width_m,
            p.own_station_error_m,p.actor_station_error_m};
        if(values.Any(x=>!Finite(x)||x<=0)||p.horizon_s!=12||p.physics_step_s!=fixedStep||fixedStep>.2||
           p.maximum_own_speed_mps!=ownLimit||p.own_station_error_m!=.1||p.actor_station_error_m!=1||
           !(p.signal_start_time_s<p.start_time_s&&p.start_time_s<=p.end_time_s&&p.end_time_s+p.horizon_s<=p.signal_end_time_s))
            throw new ArgumentException("Native physical/window parameters differ");
        if(track==null||track.loop||!track.laneChangePermitted||track.driverSignalProbeLane>=0||
           track.lanes!=p.lane_count||track.egoLane!=p.origin_lane||Math.Abs(p.target_lane-p.origin_lane)!=1||
           Math.Min(p.origin_lane,p.target_lane)<0||Math.Max(p.origin_lane,p.target_lane)>=p.lane_count||
           track.segments.Count==0||track.segments.Any(s=>s.type!="straight"||s.grade!=0)||
           track.speedLimit<=0||track.speedLimit>ownLimit||track.segments.Any(s=>s.speedLimit>ownLimit))
            throw new ArgumentException("Supported straight nonlooping experiment geometry required");
        var actors=new List<LeadVehicleConfig>();
        if(track.leadVehicle!=null&&track.leadVehicle.enabled)actors.Add(track.leadVehicle);
        actors.AddRange(track.trafficActors.Where(a=>a!=null&&a.enabled));
        if(p.actor_lanes==null||p.actor_speed_upper_mps==null||actors.Count<1||
           actors.Count!=p.actor_lanes.Length||actors.Count!=p.actor_speed_upper_mps.Length)
            throw new ArgumentException("Complete native actor registry required");
        for(int i=0;i<actors.Count;i++) {
            var a=actors[i];double accel=a.idmMaxAccelMps2>0 ? a.idmMaxAccelMps2 : 2;
            if(a.reaction!="idm"||a.travelDirection!="same"||a.speedProfileType!="constant"||a.laneIndex!=p.actor_lanes[i]||
               p.actor_speed_upper_mps[i]!=IdmSpeedCeiling(a.speedMps,a.gapResponseDeltaSpeedMps,accel,fixedStep))
                throw new ArgumentException("Native actor integration domain differs");
        }
        return new ResponseDepartureExperiment(p,expectedSha);
    }

    public static ResponseDepartureExperiment Load(TrackConfig track,ConnectedRoadRuntime road,CarController car)
    {
        string file=Environment.GetEnvironmentVariable("AV_RESPONSE_DEPARTURE_EXPERIMENT");
        string expected=Environment.GetEnvironmentVariable("AV_RESPONSE_DEPARTURE_EXPERIMENT_SHA256");
        if(String.IsNullOrEmpty(file)&&String.IsNullOrEmpty(expected))return null;
        if(String.IsNullOrEmpty(file)||String.IsNullOrEmpty(expected)||road==null||car==null||car.groundTruthMode)
            throw new ArgumentException("Complete native departure experiment environment required");
        var app=new DirectoryInfo(Application.dataPath);
        while(app!=null&&!app.Name.EndsWith(".app",StringComparison.Ordinal))app=app.Parent;
        if(app==null)throw new ArgumentException("Registered private native player required");
        var result=Parse(File.ReadAllText(file),expected,track,road.TrackSha256,road.SurfaceSha256,
                         File.ReadAllText(app.FullName+".stamp").Trim(),car.maxSpeed,Time.fixedDeltaTime);
        var body=car.GetComponent<BoxCollider>();
        if(body==null)throw new ArgumentException("Native ego body collider required");
        Vector3 size=Vector3.Scale(body.size,car.transform.lossyScale);
        if(Math.Abs(size.z)>result.Pin.own_body_length_m||Math.Abs(size.x)>result.Pin.body_width_m)
            throw new ArgumentException("Native ego footprint exceeds registered enclosure");
        return result;
    }

    private void Reject(string reason) { violations++;if(failure=="")failure=reason; }
    public void Observe(double now,double ownSpeed,double forwardSpeed,double[] actorSpeeds,bool sourceSupported)
    {
        if(now==lastTime)return;
        if(!Finite(now)||now<0||lastTime>=0&&(now<lastTime||now-lastTime>.2))Reject("native_physics_epoch_gap");
        lastTime=now;
        // Standing priming precedes the physical response domain. A departure
        // still requires samples, current bounds and the registered window.
        if(samples==0&&ownSpeed<6)return;
        samples++;
        if(!sourceSupported||!Finite(ownSpeed)||!Finite(forwardSpeed)||ownSpeed<0||
           ownSpeed>Pin.maximum_own_speed_mps||forwardSpeed<0)Reject("native_own_motion_outside_contract");
        largestOwnSpeed=Math.Max(largestOwnSpeed,ownSpeed);
        if(actorSpeeds==null||actorSpeeds.Length!=Pin.actor_speed_upper_mps.Length)Reject("native_actor_registry_incomplete");
        else for(int i=0;i<actorSpeeds.Length;i++)
            if(!Finite(actorSpeeds[i])||actorSpeeds[i]<0||actorSpeeds[i]>Pin.actor_speed_upper_mps[i])Reject("native_actor_motion_outside_contract");
    }

    public Receipt Assess(double now,int frame,int physicalLane,double ownStation,double[] stations,bool root)
    {
        var r=new Receipt {manifest_sha256=Sha,case_id=Pin.case_id,native_tree=Pin.native_tree,
            physics_time_s=now,unity_frame_count=frame,native_samples=samples,violations=violations,
            maximum_own_speed_mps=Pin.maximum_own_speed_mps,maximum_observed_own_speed_mps=largestOwnSpeed,
            actor_speed_upper_mps=Pin.actor_speed_upper_mps,committed=Committed,completed=Completed,
            commit_physics_time_s=commitTime,commit_trace_session=commitSession,commit_trace_seq=commitSequence,
            bounds_valid=samples>0&&violations==0&&now==lastTime,reason=failure=="" ? "outside_development_window" : failure};
        r.minimum_clearance_m=0;
        if(!root||!r.bounds_valid||!Finite(now)||!Finite(ownStation)||stations==null||stations.Length!=Pin.actor_lanes.Length)return r;
        double footprint=Up(Up(Radius(Pin.own_body_length_m,Pin.body_width_m)+Radius(Pin.actor_body_length_m,Pin.body_width_m))+
                            Up(Pin.own_station_error_m+Pin.actor_station_error_m));
        double clearance=Double.PositiveInfinity;
        for(int i=0;i<stations.Length;i++) {
            if(!Finite(stations[i]))return r;
            double delta=stations[i]-ownStation;
            double closing=delta>=0 ? Pin.maximum_own_speed_mps : Pin.actor_speed_upper_mps[i];
            clearance=Math.Min(clearance,Down(Down(Down(Math.Abs(delta))-Up(closing*Pin.horizon_s))-footprint));
        }
        r.minimum_clearance_m=clearance;
        r.clearanceValid=physicalLane==Pin.origin_lane&&
            now>=Pin.start_time_s&&now<=Pin.end_time_s&&clearance>0;
        r.new_departure_allowed=reservedSession==null&&!Committed&&!Completed&&r.clearanceValid;
        r.reason=r.new_departure_allowed ? "independent_monitored_clearance" : "clearance_or_window_or_single_departure_owner";
        return r;
    }

    public bool AcceptTarget(int target,double now,string session,long sequence,bool deadlineEnabled,double deadline,Receipt current)
    {
        // The experiment adds permission only for a new target. Original-lane
        // priming/return commands retain the vehicle's existing native checks,
        // including its ordinary feedback deadline when supplied.
        if(target==Pin.origin_lane) {
            // A return can supersede the pending target. Never issue a second
            // permit. An already copied input may still run before the return.
            if(reservedSession!=null&&!Committed)returning=true;
            return true;
        }
        if(!deadlineEnabled||!Finite(deadline)||now>deadline||String.IsNullOrEmpty(session)||sequence<=0||current==null||
           current.physics_time_s!=now||current.manifest_sha256!=Sha||current.case_id!=Pin.case_id||
           current.native_tree!=Pin.native_tree||current.native_samples!=samples||current.violations!=violations)return false;
        if(target!=Pin.target_lane)return false;
        // The independent horizon authorizes one NEW departure, not an
        // expiry on ordinary commands following the committed path/lane.
        // Current trace/deadline checks above and normal bridge checks stay.
        // Observed bound violations still latch and invalidate qualification.
        if(Committed)return true;
        if(!current.bounds_valid||!current.clearanceValid||returning)return false;
        if(reservedSession==null) {
            if(!current.new_departure_allowed)return false;
            reservedSession=session;
        } else {
            // A fresh replacement may reach the actuator first. Never extend
            // the original permission, change session, or accept a replay.
            if(session!=reservedSession||sequence<=pending[pending.Count-1].sequence||
               now>pending[0].deadline||pending.Count>=ControlCommandTrace.Capacity)return false;
        }
        pending.Add(new Admission {sequence=sequence,time=now,deadline=deadline});
        return true;
    }

    public void NotePhysicsUse(string session,long sequence,double usedTime,double deadline)
    {
        if(Committed||reservedSession==null||session!=reservedSession||!Finite(usedTime))return;
        foreach(var candidate in pending) {
            if(candidate.sequence!=sequence)continue;
            if(deadline!=candidate.deadline||usedTime<candidate.time||
               usedTime>candidate.deadline||usedTime>pending[0].deadline||violations!=0) {
                Reject("departure_execution_outside_original_permission");
                return;
            }
            Committed=true;
            commitTime=usedTime;
            commitSession=session;
            commitSequence=sequence;
            pending.Clear();
            return;
        }
    }
    public void NoteCompletion(int physicalLane,int selectedLane,bool roadFrameValid)
    {
        if(roadFrameValid&&Committed&&physicalLane==Pin.target_lane&&selectedLane==physicalLane)Completed=true;
    }
}
