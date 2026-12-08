using System;
using System.IO;
using System.Linq;
using UnityEngine;

/// <summary>Opt-in read-only native body observations. No command/pose/path writer.</summary>
[DefaultExecutionOrder(30000)]
public sealed class NativeWorldCapture : MonoBehaviour
{
    [Serializable] public class Manifest {
        public string schema_version, track_path, track_sha256, map_sha256, root_road_id, output_path;
        public string[] root_lane_ids;
        public int expected_actor_count;
        public int maximum_frames;
        public bool observer_only;
    }
    [Serializable] public class Body {
        public string id, road_id, reason;
        public int native_instance_id, lane_index;
        public bool valid, root_path_bound;
        public double state_physics_time_s;
        public Vector3 position, velocity, gravity_up_body, box_center_local, box_size_local, lossy_scale;
        public Quaternion rotation;
        public Vector3[] world_corners;
        public float heading_world_right_rad, profile_speed_mps;
    }
    [Serializable] public class Batch {
        public string schema_version="native_world_observations_v1", track_sha256, map_sha256, root_road_id, physics_clock_json;
        public long batch_id;
        public int unity_frame_count, expected_actor_count, observed_actor_count;
        public bool registry_complete, epochs_match, command_authority=false, physical_merge_qualified=false;
        public float own_scalar_horizontal_speed_mps;
        public int[] scene_actor_ids;
        public Body own;
        public Body[] actors;
    }
    private Manifest manifest;
    private StreamWriter writer;
    private AVBridge bridge;
    private CarController car;
    private RoadGenerator generator;
    private long batch;
    private int[] initialIds;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    public static void InstallIfRequested() {
        string file=Environment.GetEnvironmentVariable("AV_NATIVE_WORLD_CAPTURE_MANIFEST");
        if(String.IsNullOrEmpty(file))return;
        try {
            var m=JsonUtility.FromJson<Manifest>(File.ReadAllText(file));
            ValidateManifest(m,Environment.GetCommandLineArgs());
            var output=new StreamWriter(new FileStream(m.output_path,FileMode.CreateNew,FileAccess.Write,FileShare.Read),
                                        new System.Text.UTF8Encoding(false),65536);
            var capture=new GameObject("NativeWorldReadOnlyCapture").AddComponent<NativeWorldCapture>();
            capture.manifest=m;capture.writer=output;
        } catch(Exception error) {Debug.LogException(error);Application.Quit(2);}
    }
    public static void ValidateManifest(Manifest m,string[] arguments) {
        int i=Array.IndexOf(arguments,"--track-yaml");
        if(m==null || m.schema_version!="native_world_capture_manifest_v1" || !m.observer_only ||
           m.expected_actor_count<0 || m.expected_actor_count>1000 || m.root_lane_ids==null ||
           m.root_lane_ids.Length<1 || m.root_lane_ids.Distinct().Count()!=m.root_lane_ids.Length ||
           String.IsNullOrWhiteSpace(m.root_road_id) || !Path.IsPathRooted(m.output_path) ||
           m.maximum_frames<1 || m.maximum_frames>100000 ||
           m.map_sha256==null || m.map_sha256.Length!=64 || !m.map_sha256.All(Uri.IsHexDigit) || i<0 || i+1>=arguments.Length ||
           Path.GetFullPath(arguments[i+1])!=Path.GetFullPath(m.track_path) ||
           RoadJunctionSurface.Sha256(File.ReadAllBytes(m.track_path))!=m.track_sha256)
            throw new ArgumentException("Explicit source-bound read-only capture manifest required.");
    }
    public static Body ObserveBody(GameObject obj,string id,string road,int lane,Vector3 velocity,double epoch,bool rootBound) {
        var result=new Body{id=id,road_id=road,lane_index=lane,state_physics_time_s=epoch,root_path_bound=rootBound,
                            native_instance_id=obj!=null?obj.GetInstanceID():0,valid=false,reason="missing_body",world_corners=new Vector3[0]};
        if(obj==null || !obj.activeInHierarchy)return result;
        var box=obj.GetComponent<BoxCollider>();
        if(box==null || !box.enabled || box.size.x<=0 || box.size.y<=0 || box.size.z<=0)return result;
        result.position=obj.transform.position;result.velocity=velocity;
        result.rotation=obj.transform.rotation;
        result.gravity_up_body=obj.transform.InverseTransformDirection(Vector3.up);
        result.box_center_local=box.center;result.box_size_local=box.size;result.lossy_scale=obj.transform.lossyScale;
        result.heading_world_right_rad=Mathf.Atan2(obj.transform.forward.x,obj.transform.forward.z);
        result.world_corners=new Vector3[8];int index=0;
        foreach(int x in new[]{-1,1})foreach(int y in new[]{-1,1})foreach(int z in new[]{-1,1})
            result.world_corners[index++]=box.transform.TransformPoint(box.center+Vector3.Scale(box.size*.5f,new Vector3(x,y,z)));
        result.valid=true;result.reason="direct_collider_snapshot";return result;
    }
    public static bool CompleteRegistry(LeadVehicle[] registered,LeadVehicle[] scene,int expected) {
        return registered!=null && scene!=null && registered.Length==expected && scene.Length==expected &&
            registered.All(x=>x!=null && x.gameObject.activeInHierarchy) && scene.All(x=>x!=null) &&
            registered.Select(x=>x.GetInstanceID()).Distinct().Count()==expected &&
            registered.Select(x=>x.GetInstanceID()).OrderBy(x=>x).SequenceEqual(scene.Select(x=>x.GetInstanceID()).OrderBy(x=>x));
    }
    void LateUpdate() {
        if(writer==null)return;
        if(batch>=manifest.maximum_frames){Close();enabled=false;return;}
        try {
            if(bridge==null)bridge=FindFirstObjectByType<AVBridge>();
            if(car==null)car=FindFirstObjectByType<CarController>();
            if(generator==null)generator=FindFirstObjectByType<RoadGenerator>();
            if(bridge==null || car==null || generator==null || generator.TrackPath==null)return;
            var rb=car.GetComponent<Rigidbody>();
            var registered=bridge.trafficActors.ToArray();
            var scene=FindObjectsByType<LeadVehicle>(FindObjectsInactive.Include,FindObjectsSortMode.None);
            bool complete=CompleteRegistry(registered,scene,manifest.expected_actor_count);
            var ids=registered.Where(x=>x!=null).Select(x=>x.GetInstanceID()).OrderBy(x=>x).ToArray();
            if(complete && initialIds==null)initialIds=ids;
            complete=complete && initialIds!=null && ids.SequenceEqual(initialIds);
            var connected=generator.GetComponent<ConnectedRoadRuntime>();
            bool root=connected!=null && connected.IsRootReportingChart &&
                connected.TrackSha256==manifest.track_sha256 && connected.MapSourceSha256==manifest.map_sha256 &&
                connected.RootRoadId==manifest.root_road_id;
            var actors=registered.Select((actor,index)=>{
                var follower=actor!=null?actor.GetComponent<TrackWaypointFollower>():null;
                bool bound=follower!=null && System.Object.ReferenceEquals(follower.waypoints,generator.TrackPath.Points) && root;
                var body=ObserveBody(actor!=null?actor.gameObject:null,"actor:"+(actor!=null?actor.GetInstanceID():index),
                    manifest.root_road_id,follower!=null?follower.laneIndex:-1,
                    follower!=null && follower.isMovementEnabled?follower.Velocity:Vector3.zero,
                    follower!=null?follower.LastStatePhysicsTimeS:-1,bound);
                body.profile_speed_mps=follower!=null && follower.isMovementEnabled?follower.CurrentSpeed:0f;
                return body;
            }).ToArray();
            var packet=new Batch{track_sha256=manifest.track_sha256,map_sha256=manifest.map_sha256,root_road_id=manifest.root_road_id,
                batch_id=batch++,unity_frame_count=Time.frameCount,expected_actor_count=manifest.expected_actor_count,
                observed_actor_count=scene.Length,scene_actor_ids=scene.Select(x=>x.GetInstanceID()).OrderBy(x=>x).ToArray(),
                registry_complete=complete && root,physics_clock_json=PhysicsClockTrace.Snapshot("vehicle",-1,rb,true,car.groundTruthMode),
                own_scalar_horizontal_speed_mps=rb!=null?new Vector2(rb.linearVelocity.x,rb.linearVelocity.z).magnitude:0f,
                own=ObserveBody(car.gameObject,"ego",manifest.root_road_id,-1,rb!=null?rb.linearVelocity:Vector3.zero,Time.fixedTimeAsDouble,root),
                actors=actors,epochs_match=actors.All(x=>x.valid && x.root_path_bound && x.state_physics_time_s==Time.fixedTimeAsDouble)};
            writer.WriteLine(JsonUtility.ToJson(packet));
        } catch(Exception error) {Debug.LogException(error);Close();enabled=false;}
    }
    private void Close(){if(writer!=null){writer.Flush();writer.Dispose();writer=null;}}
    void OnApplicationQuit(){Close();}
    void OnDestroy(){Close();}
}
