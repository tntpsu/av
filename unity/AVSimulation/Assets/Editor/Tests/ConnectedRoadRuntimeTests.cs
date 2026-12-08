using System;
using System.IO;
using System.Linq;
using NUnit.Framework;
using UnityEngine;

public class ConnectedRoadRuntimeTests {
    private const string Hash="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private string folder,oldEnv;private GameObject root,preview;private Material material;
    [SetUp]public void Setup(){oldEnv=Environment.GetEnvironmentVariable("AV_CONNECTED_ROAD_MANIFEST");Environment.SetEnvironmentVariable("AV_CONNECTED_ROAD_MANIFEST",null);folder=Path.Combine(Path.GetTempPath(),"connected-test-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(folder);}
    [TearDown]public void Cleanup(){Environment.SetEnvironmentVariable("AV_CONNECTED_ROAD_MANIFEST",oldEnv);foreach(var obj in new[]{preview,root})if(obj!=null){foreach(var f in obj.GetComponentsInChildren<MeshFilter>())UnityEngine.Object.DestroyImmediate(f.sharedMesh);UnityEngine.Object.DestroyImmediate(obj);}if(material!=null)UnityEngine.Object.DestroyImmediate(material);Directory.Delete(folder,true);}
    private RoadGenerator Generator(){root=new GameObject("ConnectedRootTest");var g=root.AddComponent<RoadGenerator>();g.generateOnStart=false;material=new Material(Shader.Find("Universal Render Pipeline/Unlit"));g.roadMaterial=g.whiteLaneMaterial=g.yellowLaneMaterial=material;File.WriteAllText(Path.Combine(folder,"track.yml"),"name: connected_test\nlanes: 3\nroad_width: 10.8\nsegments:\n- type: straight\n  length: 30\n");g.GenerateTrackRoad(TrackLoader.LoadFromText(File.ReadAllText(Path.Combine(folder,"track.yml"))));return g;}
    private string Manifest(){string track=Path.Combine(folder,"track.yml"),hash=RoadJunctionSurface.Sha256(File.ReadAllBytes(track));string surface=Path.Combine(folder,"surface.json"),geometry=Path.Combine(folder,"geometry.json");string vertices="{\"x\":0,\"y\":0,\"z\":0},{\"x\":0,\"y\":0,\"z\":10},{\"x\":10,\"y\":0,\"z\":0}";string part="{\"id\":\"KIND\",\"kind\":\"KIND\",\"area_m2\":50,\"vertices\":["+vertices+"],\"triangles\":[0,1,2]}";
        File.WriteAllText(surface,"{\"schema_version\":\"road_junction_surface_v1\",\"source_sha256\":\""+Hash+"\",\"source_file_sha256\":\""+hash+"\",\"specification_file_sha256\":\""+Hash+"\",\"branch_control_supported\":false,\"route_completion_qualified\":false,\"meshes\":["+part.Replace("KIND","pavement")+","+part.Replace("KIND","paint")+"]}");
        string road="{\"id\":\"ID\",\"length_plan_m\":30,\"points\":[{\"x\":0,\"y\":0,\"z\":0},{\"x\":0,\"y\":0,\"z\":30}],\"plan_stations_m\":[0,30],\"surface_stations_m\":[0,30]}";
        File.WriteAllText(geometry,"{\"schema_version\":\"road_network_geometry_v1\",\"source_sha256\":\""+Hash+"\",\"source_file_sha256\":\""+hash+"\",\"root_road_id\":\"main\",\"branch_control_supported\":false,\"roads\":["+road.Replace("ID","main")+","+road.Replace("ID","exit")+"]}");
        return "{\"schema_version\":\"connected_road_driving_v1\",\"track\":\""+track+"\",\"track_sha256\":\""+hash+"\",\"geometry\":\""+geometry+"\",\"geometry_sha256\":\""+RoadJunctionSurface.Sha256(File.ReadAllBytes(geometry))+"\",\"surface\":\""+surface+"\",\"surface_sha256\":\""+RoadJunctionSurface.Sha256(File.ReadAllBytes(surface))+"\",\"specification_sha256\":\""+Hash+"\",\"roads\":[{\"id\":\"main\",\"lanes\":3,\"lane_width_m\":3.6},{\"id\":\"exit\",\"lanes\":1,\"lane_width_m\":3.6}],\"connections\":[{\"id\":\"exit_1\",\"from_road\":\"main\",\"to_road\":\"exit\"}]}";
    }
    [Test]public void DisabledLeavesRenderingPhysicsAndPathUnchanged(){var g=Generator();var path=g.TrackPath;var colliders=root.GetComponentsInChildren<Collider>();Assert.IsFalse(ConnectedRoadRuntime.InstallIfRequested(g));Assert.AreSame(path,g.TrackPath);Assert.IsTrue(colliders.All(x=>x.enabled));Assert.IsTrue(root.GetComponentsInChildren<Renderer>().All(x=>x.enabled));}
    [Test]public void PhysicalUnionReplacesOldColliderAndReportingTransitionNeverMovesBody(){var g=Generator();var path=g.TrackPath;var colliders=root.GetComponentsInChildren<Collider>();string json=Manifest();var runtime=ConnectedRoadRuntime.Install(g,json,new[]{"--track-yaml",Path.Combine(folder,"track.yml")});preview=GameObject.Find("ConnectedRoadPhysicalSurface");Assert.IsNotNull(preview);Assert.AreEqual(1,preview.GetComponentsInChildren<Collider>().Length);Assert.IsTrue(colliders.All(x=>!x.enabled));Assert.AreSame(path,g.TrackPath);Physics.SyncTransforms();Assert.IsTrue(Physics.Raycast(new Vector3(2,2,2),Vector3.down,out var hit,3));Assert.IsTrue(hit.collider.transform.IsChildOf(preview.transform));var reporter=root.AddComponent<GroundTruthReporter>();reporter.useTimeBasedReference=false;var position=root.transform.position;var rotation=root.transform.rotation;Assert.Throws<ArgumentException>(()=>runtime.SelectReportingRoad("exit","wrong",runtime.TrackSha256,reporter));Assert.IsTrue(runtime.SelectReportingRoad("exit","exit_1",runtime.TrackSha256,reporter));Assert.AreEqual(position,root.transform.position);Assert.AreEqual(rotation,root.transform.rotation);Assert.AreEqual(1,g.ActiveTrackConfig.lanes);Assert.AreEqual(3.6f,g.roadWidth,.001);Assert.IsFalse(runtime.SelectReportingRoad("exit","exit_1",runtime.TrackSha256,reporter));}
    [Test]public void BranchActorsUseCurrentFootprintWithoutRootLaneOrdinalOrClampedOffRoadMembership(){
        var g=Generator();var runtime=ConnectedRoadRuntime.Install(g,Manifest(),new[]{"--track-yaml",Path.Combine(folder,"track.yml")});preview=GameObject.Find("ConnectedRoadPhysicalSurface");
        Assert.AreEqual(2,runtime.ReportingActorLane(2,3.6f,1f,2.25f,0f));
        var reporter=root.AddComponent<GroundTruthReporter>();reporter.useTimeBasedReference=false;
        runtime.SelectReportingRoad("exit","exit_1",runtime.TrackSha256,reporter);
        Assert.AreEqual(0,runtime.ReportingActorLane(2,0f,1f,2.25f,0f));
        Assert.AreEqual(-1,runtime.ReportingActorLane(1,-3.6f,1f,2.25f,0f));
        Assert.AreEqual(-1,runtime.ReportingActorLane(2,-3.2f,1f,2.25f,0f));
        Assert.AreEqual(0,runtime.ReportingActorLane(2,-3.2f,1f,2.25f,45f));
        Assert.AreEqual(-1,runtime.ReportingActorLane(2,0f,1f,2.25f,float.NaN));
    }
    [Test]public void ScriptedActorReportsItsFiniteEndpointStopAsZeroTargetSpeed(){
        root=new GameObject("FiniteActorTest");var follower=root.AddComponent<TrackWaypointFollower>();
        typeof(TrackWaypointFollower).GetMethod("Awake",System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.NonPublic).Invoke(follower,null);root.GetComponent<SpeedProfiler>().Initialise(new LeadVehicleConfig{speedProfileType="constant",speedMps=10f});
        follower.waypoints=new System.Collections.Generic.List<Vector3>{Vector3.zero,new Vector3(0,0,10)};follower.loop=false;
        follower.SetArcDistance(9.99f,new System.Collections.Generic.List<float>{0f,10f});follower.isMovementEnabled=true;
        typeof(TrackWaypointFollower).GetMethod("FixedUpdate",System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.NonPublic).Invoke(follower,null);
        Assert.AreEqual(10f,follower.ArcDistance,.001f);Assert.AreEqual(0f,follower.CurrentSpeed);Assert.AreEqual(0f,follower.DesiredSpeed);
    }
    [Test]public void WrongPinsRejectBeforeHidingRootOrDisablingPhysics(){var g=Generator();string json=Manifest();Assert.Throws<ArgumentException>(()=>ConnectedRoadRuntime.Install(g,json,new[]{"--track-yaml","wrong"}));Assert.IsTrue(root.GetComponentsInChildren<Renderer>().All(x=>x.enabled));Assert.IsTrue(root.GetComponentsInChildren<Collider>().All(x=>x.enabled));}
}
