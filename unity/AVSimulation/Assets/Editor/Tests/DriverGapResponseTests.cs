using System;
using NUnit.Framework;
using UnityEngine;

public class DriverGapResponseTests
{
    private static DriverGapResponse Response(DriverGapResponse.Mode mode) => new DriverGapResponse(mode,1.5,.75,1,2,75);

    [TestCase(DriverGapResponse.Mode.Open, 30, 1)]
    [TestCase(DriverGapResponse.Mode.Open, -30, -1)]
    [TestCase(DriverGapResponse.Mode.Hold, 30, 0)]
    [TestCase(DriverGapResponse.Mode.Hold, -30, 0)]
    [TestCase(DriverGapResponse.Mode.Close, 30, -1)]
    [TestCase(DriverGapResponse.Mode.Close, -30, 1)]
    public void ObservableIndicationPrecedesBoundedPreferenceAndActualMotion(DriverGapResponse.Mode mode,double gap,int sign)
    {
        var r=Response(mode);
        for(int i=0;i<200;i++) {r.Observe(false,-1,2,true,gap); Assert.AreEqual(9,r.Step(9,.02));}
        r.Observe(true,2,2,true,gap);
        double lastRate=0,oldOffset=0;float v=9;double station=0;
        for(int i=0;i<500;i++)
        {
            float desired=r.Step(9,.02);
            if(i<37) Assert.AreEqual(9,desired);
            Assert.LessOrEqual(Math.Abs(r.OffsetMps),1.5+1e-9);
            Assert.LessOrEqual(Math.Abs(r.OffsetRateMps2),1+1e-9);
            Assert.LessOrEqual(Math.Abs(r.OffsetRateMps2-lastRate)/.02,2+1e-9);
            Assert.LessOrEqual(Math.Abs(r.OffsetMps-oldOffset)/.02,1+1e-9);
            float acc=TrackWaypointFollower.IdmAcceleration(v,desired,1e6f,0,1.5f,2,2,3);
            v=Mathf.Max(0,v+acc*.02f);station+=v*.02;
            double excessBound=.1+10.5*(Math.Pow(1+1.0/2,.25)-1);
            Assert.LessOrEqual(v-desired,excessBound);
            lastRate=r.OffsetRateMps2;oldOffset=r.OffsetMps;
        }
        Assert.AreEqual(1.5*sign,r.OffsetMps,1e-9);
        Assert.AreEqual(90,station,sign==0 ? .001 : 20);
        if(sign!=0) Assert.Greater(sign*(station-90),0);
    }

    [Test]
    public void RoleDoesNotReverseWhenActorPassesEgo()
    {
        var r=Response(DriverGapResponse.Mode.Open);r.Observe(true,2,2,true,-1);
        for(int i=0;i<500;i++) {r.Observe(true,2,2,true,20);r.Step(9,.02);}
        Assert.AreEqual(-1,r.Role);Assert.AreEqual(-1.5,r.OffsetMps,1e-9);
    }

    [TestCase(0.2)] [TestCase(1.4)] [TestCase(5.0)]
    public void CancellationKeepsRateAndJerkBoundsThroughTheReturn(double cancelAt)
    {
        var r=Response(DriverGapResponse.Mode.Open);r.Observe(true,2,2,true,30);
        double lastRate=0,oldOffset=0;
        for(int i=0;i<1000;i++)
        {
            if(i*.02>=cancelAt) r.Observe(false,-1,2,true,30);
            r.Step(9,.02);
            Assert.LessOrEqual(Math.Abs(r.OffsetRateMps2-lastRate)/.02,2+1e-8);
            Assert.LessOrEqual(Math.Abs(r.OffsetMps-oldOffset)/.02,1+1e-8);
            lastRate=r.OffsetRateMps2;oldOffset=r.OffsetMps;
        }
        Assert.AreEqual(0,r.OffsetMps,1e-9);Assert.AreEqual(0,r.Phase);
    }

    [TestCase(false,2,2,true,30)] [TestCase(true,1,2,true,30)]
    [TestCase(true,2,2,false,30)] [TestCase(true,2,2,true,76)]
    public void UnobservedOrOutOfScopeIndicationsDoNotTrigger(bool on,int target,int lane,bool adjacent,double gap)
    {
        var r=Response(DriverGapResponse.Mode.Open);r.Observe(on,target,lane,adjacent,gap);
        for(int i=0;i<500;i++) Assert.AreEqual(9,r.Step(9,.02));
    }

    [Test]
    public void DisabledResponsePreservesEveryInputFloatExactly()
    {
        var r=new DriverGapResponse(DriverGapResponse.Mode.Off,0,0,0,0,0);
        foreach(float input in new[]{0f,-0f,1.234567f,9f,25f})
        {r.Observe(true,2,2,true,30);Assert.AreEqual(BitConverter.GetBytes(input),BitConverter.GetBytes(r.Step(input,.02)));}
    }

    [Test]
    public void OpeningNeverOverridesEmergencyFollowing()
    {
        var r=Response(DriverGapResponse.Mode.Open);r.Observe(true,2,2,true,30);
        float desired=9;for(int i=0;i<500;i++) desired=r.Step(9,.02);
        Assert.Greater(desired,9);
        Assert.AreEqual(-12,TrackWaypointFollower.IdmAcceleration(9,desired,.5f,9,1.5f,2,2,3));
    }

    [TestCase(0,0,1,2,75)] [TestCase(1,-1,1,2,75)] [TestCase(1,0,0,2,75)]
    [TestCase(1,0,1,0,75)] [TestCase(1,0,1,2,0)] [TestCase(double.NaN,0,1,2,75)]
    public void InvalidEnabledBoundsFail(double delta,double delay,double rate,double jerk,double range)
    {Assert.Throws<ArgumentException>(()=>new DriverGapResponse(DriverGapResponse.Mode.Open,delta,delay,rate,jerk,range));}

    [Test]
    public void FlatYamlSettingsAndFollowingRootKeysSurviveNativeParser()
    {
        var cfg=TrackLoader.LoadFromText("name: response\nlanes: 3\ntraffic_actors:\n  - enabled: true\n    reaction: idm\n    lane: 2\n    gap_response_mode: close\n    gap_response_delta_speed_mps: 1.5\n    gap_response_delay_s: 0.75\n    gap_response_rate_mps2: 1\n    gap_response_jerk_mps3: 2\n    gap_response_range_m: 75\ndriver_signal_probe_lane: 2\ndriver_signal_probe_station_m: 400\nsegments:\n  - type: straight\n    length: 2000\n");
        Assert.AreEqual(1,cfg.trafficActors.Count);Assert.AreEqual("close",cfg.trafficActors[0].gapResponseMode);
        Assert.AreEqual(1.5f,cfg.trafficActors[0].gapResponseDeltaSpeedMps);Assert.AreEqual(.75f,cfg.trafficActors[0].gapResponseDelayS);
        Assert.AreEqual(1,cfg.trafficActors[0].gapResponseRateMps2);Assert.AreEqual(2,cfg.trafficActors[0].gapResponseJerkMps3);
        Assert.AreEqual(75,cfg.trafficActors[0].gapResponseRangeM);Assert.AreEqual(2,cfg.driverSignalProbeLane);
        Assert.AreEqual(400,cfg.driverSignalProbeStationM);Assert.AreEqual(2000,cfg.segments[0].length);
    }

    [Test]
    public void SignalRendersOnlyTheIndicatedSideWithoutAddingPhysicsObjects()
    {
        var ego=new GameObject("signal-test");
        try
        {
            var s=new EgoLaneSignal(ego.transform);s.Set(2,1);
            Assert.AreEqual(4,ego.GetComponentsInChildren<MeshRenderer>(true).Length);
            Assert.AreEqual(0,ego.GetComponentsInChildren<Collider>(true).Length);
            Assert.AreEqual(0,ego.GetComponentsInChildren<Rigidbody>(true).Length);
            foreach(var r in ego.GetComponentsInChildren<MeshRenderer>(true)) if(r.gameObject.activeSelf) Assert.Greater(r.transform.localPosition.x,0);
            s.Step(.5);Assert.IsFalse(s.Lit);s.Step(.5);Assert.IsTrue(s.Lit);
            s.Set(-1,0);Assert.AreEqual(-1,s.TargetLane);
            foreach(var r in ego.GetComponentsInChildren<MeshRenderer>(true)) Assert.IsFalse(r.gameObject.activeSelf);
        }
        finally {UnityEngine.Object.DestroyImmediate(ego);}
    }

    [TestCase("scripted","same","constant",1)]
    [TestCase("idm","opposite","constant",1)]
    [TestCase("idm","same","hard_brake",1)]
    [TestCase("idm","same","constant",12)]
    public void UnsupportedWorldDynamicsAreRejectedAtActualActorInitialization(string reaction,string direction,string profile,float rate)
    {
        var go=new GameObject("invalid-response-test");
        try
        {
            var actor=go.AddComponent<LeadVehicle>();
            typeof(LeadVehicle).GetMethod("Awake",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).Invoke(actor,null);
            typeof(TrackWaypointFollower).GetMethod("Awake",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).Invoke(go.GetComponent<TrackWaypointFollower>(),null);
            var cfg=new LeadVehicleConfig {gapResponseMode="open",gapResponseDeltaSpeedMps=1.5f,
                gapResponseDelayS=.75f,gapResponseRateMps2=rate,gapResponseJerkMps3=2,gapResponseRangeM=75,
                reaction=reaction,travelDirection=direction,speedProfileType=profile};
            Assert.Throws<ArgumentException>(()=>actor.Initialise(cfg,new System.Collections.Generic.List<Vector3>{Vector3.zero,Vector3.forward*100},
                new System.Collections.Generic.List<float>{0,100},false));
        }
        finally {UnityEngine.Object.DestroyImmediate(go);}
    }

    [TestCase("open")] [TestCase("hold")] [TestCase("close")]
    public void ExperimentalResponseRoadCannotEnableLaneChangesBeforePredictionQualification(string mode)
    {
        var rgObject=new GameObject("invalid-response-road");var bridgeObject=new GameObject("bridge-test");var gtObject=new GameObject("gt-test");
        try
        {
            var rg=rgObject.AddComponent<RoadGenerator>();rg.generateOnStart=false;
            var cfg=new TrackConfig {laneChangePermitted=true};
            cfg.trafficActors.Add(new LeadVehicleConfig {enabled=true,gapResponseMode=mode});
            typeof(RoadGenerator).GetField("activeTrackConfig",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).SetValue(rg,cfg);
            var bridge=bridgeObject.AddComponent<AVBridge>();
            bridge.groundTruthReporter=gtObject.AddComponent<GroundTruthReporter>();
            var ex=Assert.Throws<System.Reflection.TargetInvocationException>(()=>typeof(AVBridge).GetMethod("SpawnLeadVehicle",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).Invoke(bridge,null));
            Assert.IsInstanceOf<ArgumentException>(ex.InnerException);
            StringAssert.Contains("lane changes disabled",ex.InnerException.Message);
            Assert.AreEqual(0,bridge.trafficActors.Count);
        }
        finally {UnityEngine.Object.DestroyImmediate(bridgeObject);UnityEngine.Object.DestroyImmediate(rgObject);UnityEngine.Object.DestroyImmediate(gtObject);}
    }

    [TestCase(0f)] [TestCase(37f)] [TestCase(-90f)]
    public void ActualScaledCarPrefabKeepsIndicatorsInsideThePhysicalFootprint(float yaw)
    {
        var prefab=UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Prefabs/CarPrefab.prefab");
        var ego=(GameObject)UnityEditor.PrefabUtility.InstantiatePrefab(prefab);
        try
        {
            ego.transform.position=Vector3.zero;ego.transform.rotation=Quaternion.Euler(0,yaw,0);
            int colliders=ego.GetComponentsInChildren<Collider>(true).Length;
            var signal=new EgoLaneSignal(ego.transform);signal.Set(2,1);
            var anchor=ego.transform.Find("EgoLaneSignalVisual");
            Assert.Less(Vector3.Distance(anchor.lossyScale,Vector3.one),1e-5f);
            float visualHalfWidth=0;
            foreach(var renderer in ego.GetComponentsInChildren<MeshRenderer>(true))
            {
                if(!renderer.enabled || renderer.transform.IsChildOf(anchor)) continue;
                var mesh=renderer.GetComponent<MeshFilter>();if(mesh==null || mesh.sharedMesh==null) continue;
                var b=mesh.sharedMesh.bounds;
                for(int k=0;k<8;k++)
                {
                    Vector3 corner=b.center+Vector3.Scale(b.extents,new Vector3((k&1)==0?-1:1,(k&2)==0?-1:1,(k&4)==0?-1:1));
                    Vector3 world=mesh.transform.TransformPoint(corner)-ego.transform.position;
                    visualHalfWidth=Mathf.Max(visualHalfWidth,Mathf.Abs(Vector3.Dot(world,ego.transform.right)));
                }
            }
            foreach(var filter in anchor.GetComponentsInChildren<MeshFilter>(true))
            {
                Vector3 rel=Quaternion.Inverse(ego.transform.rotation)*(filter.transform.position-ego.transform.position);
                Assert.AreEqual(.88f,Mathf.Abs(rel.x),1e-5f);Assert.AreEqual(.35f,rel.y,1e-5f);Assert.AreEqual(2,Mathf.Abs(rel.z),1e-5f);
                Vector3 size=filter.transform.lossyScale;
                Assert.Less(Vector3.Distance(size,new Vector3(.12f,.08f,.1f)),1e-5f);
                Assert.LessOrEqual(Mathf.Abs(rel.x)+size.x/2,.95f);
                // A target-lane observer's ray to this exterior face stays
                // outside every actual visual mesh, including front/rear views.
                Assert.Greater(Mathf.Abs(rel.x)+size.x/2,visualHalfWidth);
                Assert.LessOrEqual(Mathf.Abs(rel.z)+size.z/2,2.215f);
            }
            Assert.AreEqual(colliders,ego.GetComponentsInChildren<Collider>(true).Length);
            // Actual visual bounds are retained in NUnit output for placement review.
            foreach(var r in ego.GetComponentsInChildren<MeshRenderer>(true))
                if(r.enabled && !r.name.StartsWith("EgoLaneSignal")) Debug.Log("SignalPrefabVisualBounds "+r.name+" "+r.bounds);
        }
        finally {UnityEngine.Object.DestroyImmediate(ego);}
    }

    [TestCase(0f,-1)] [TestCase(37f,-1)] [TestCase(-90f,-1)]
    [TestCase(0f,1)] [TestCase(37f,1)] [TestCase(-90f,1)]
    public void ExteriorLensesFaceNearbyDriversAndNeverTheActualOwnCamera(float yaw,int side)
    {
        var prefab=UnityEditor.AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Prefabs/CarPrefab.prefab");
        var ego=(GameObject)UnityEditor.PrefabUtility.InstantiatePrefab(prefab);
        try
        {
            ego.transform.position=new Vector3(20,3,-18);
            ego.transform.rotation=Quaternion.Euler(0,yaw,0);
            var signal=new EgoLaneSignal(ego.transform);signal.Set(side<0?0:2,side);
            var eye=ego.GetComponentInChildren<Camera>(true).transform.position;
            var anchor=ego.transform.Find("EgoLaneSignalVisual");
            int faces=0;
            foreach(var filter in anchor.GetComponentsInChildren<MeshFilter>(true))
            {
                if(!filter.gameObject.activeSelf) continue;
                var renderer=filter.GetComponent<MeshRenderer>();
                Assert.AreEqual((float)UnityEngine.Rendering.CullMode.Back,renderer.sharedMaterial.GetFloat("_Cull"));
                var mesh=filter.sharedMesh;var vertices=mesh.vertices;var triangles=mesh.triangles;
                Assert.AreEqual(12,triangles.Length,"Two exterior lens faces only");
                float end=Mathf.Sign(Vector3.Dot(filter.transform.position-ego.transform.position,ego.transform.forward));
                var outside=ego.transform.position+ego.transform.right*(side*8)+ego.transform.forward*(end*20)+ego.transform.up;
                for(int i=0;i<triangles.Length;i+=3)
                {
                    Vector3 a=filter.transform.TransformPoint(vertices[triangles[i]]);
                    Vector3 b=filter.transform.TransformPoint(vertices[triangles[i+1]]);
                    Vector3 c=filter.transform.TransformPoint(vertices[triangles[i+2]]);
                    Vector3 normal=Vector3.Cross(b-a,c-a).normalized;var centre=(a+b+c)/3;
                    Assert.Less(Vector3.Dot(normal,eye-centre),-.1f,"Own camera must see only the culled back of each lens");
                    Assert.Greater(Vector3.Dot(normal,outside-centre),1f,"Exterior observer must see the luminous face");
                    Assert.Less(Mathf.Abs(Vector3.Dot(normal,ego.transform.up)),1e-5f,"No luminous top surface");
                    faces++;
                }
            }
            Assert.AreEqual(8,faces);
        }
        finally {UnityEngine.Object.DestroyImmediate(ego);}
    }

    [Test]
    public void InvalidSignalDirectionCannotMutateIndicationOrCreateVisuals()
    {
        var ego=new GameObject("invalid-signal");
        try
        {
            var signal=new EgoLaneSignal(ego.transform);
            Assert.Throws<ArgumentException>(()=>signal.Set(2,0));
            Assert.AreEqual(-1,signal.TargetLane);Assert.AreEqual(0,ego.transform.childCount);
        }
        finally {UnityEngine.Object.DestroyImmediate(ego);}
    }

    [Test]
    public void AuthoredThreeLaneTrafficSpawnsBeforeReporterLayoutInitialization()
    {
        var road=new GameObject("authored-startup-road");var root=new GameObject("startup-bridge");var gtObject=new GameObject("startup-gt");AVBridge bridge=null;
        try
        {
            string repo=System.IO.Path.GetFullPath(System.IO.Path.Combine(Application.dataPath,"../../.."));
            var cfg=TrackLoader.LoadFromText(System.IO.File.ReadAllText(System.IO.Path.Combine(repo,"tests/fixtures/driver_response_startup.yml")));
            var rg=road.AddComponent<RoadGenerator>();rg.generateOnStart=false;
            rg.SetConnectedReportingPath(TrackBuilder.BuildPath(cfg,Vector3.zero),cfg);
            var gt=gtObject.AddComponent<GroundTruthReporter>();Assert.AreEqual(2,gt.GetLaneCount());
            bridge=root.AddComponent<AVBridge>();bridge.groundTruthReporter=gt;
            typeof(AVBridge).GetMethod("SpawnLeadVehicle",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).Invoke(bridge,null);
            Assert.AreEqual(3,bridge.trafficActors.Count);
            Assert.AreEqual(2,(int)typeof(AVBridge).GetField("driverSignalProbeLane",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).GetValue(bridge));
            var f=bridge.trafficActors[1].GetComponent<TrackWaypointFollower>();
            Assert.AreEqual(2,f.laneIndex);Assert.AreEqual(3.6f,f.laneOffsetM,1e-5f);Assert.IsTrue(f.GapResponse.Capable);
            Assert.AreEqual(325,f.ArcDistance,1e-4f);Assert.AreEqual(3.6f,bridge.trafficActors[1].transform.position.x,1e-4f);
            Assert.AreEqual(2,gt.GetLaneCount()); // still uninitialized: the authored track alone validated the probe
        }
        finally
        {
            if(bridge!=null) foreach(var actor in bridge.trafficActors) if(actor!=null) UnityEngine.Object.DestroyImmediate(actor.gameObject);
            UnityEngine.Object.DestroyImmediate(root);UnityEngine.Object.DestroyImmediate(road);UnityEngine.Object.DestroyImmediate(gtObject);
        }
    }

    [TestCase(3,3,1000f)] [TestCase(0,0,1000f)] [TestCase(3,2,-1f)]
    [TestCase(3,2,float.NaN)] [TestCase(3,2,float.PositiveInfinity)]
    public void InvalidAuthoredProbeCannotPartiallyEnableTheSignal(int lanes,int target,float station)
    {
        var road=new GameObject("invalid-probe-road");var root=new GameObject("invalid-probe-bridge");AVBridge bridge=null;
        try
        {
            var rg=road.AddComponent<RoadGenerator>();rg.generateOnStart=false;
            typeof(RoadGenerator).GetField("activeTrackConfig",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).SetValue(rg,
                new TrackConfig {lanes=lanes,driverSignalProbeLane=target,driverSignalProbeStationM=station});
            bridge=root.AddComponent<AVBridge>();
            var ex=Assert.Throws<System.Reflection.TargetInvocationException>(()=>typeof(AVBridge).GetMethod("SpawnLeadVehicle",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).Invoke(bridge,null));
            Assert.IsInstanceOf<ArgumentException>(ex.InnerException);
            Assert.AreEqual(-1,(int)typeof(AVBridge).GetField("driverSignalProbeLane",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).GetValue(bridge));
            Assert.AreEqual(0,bridge.trafficActors.Count);
        }
        finally {UnityEngine.Object.DestroyImmediate(root);UnityEngine.Object.DestroyImmediate(road);}
    }


    [TestCase(false,false)] [TestCase(false,true)] [TestCase(true,false)] [TestCase(true,true)]
    public void DesiredSpeedReadinessRequiresTheActualFirstDynamicsStep(bool movement,bool path)
    {
        var go=new GameObject("desired-speed-readiness");
        try {
            var f=go.AddComponent<TrackWaypointFollower>();
            typeof(TrackWaypointFollower).GetMethod("Awake",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).Invoke(f,null);
            go.GetComponent<SpeedProfiler>().Initialise(new LeadVehicleConfig {speedProfileType="constant",speedMps=9});
            f.reactionIdm=true;f.loop=false;f.isMovementEnabled=movement;
            if(path) {
                f.waypoints=new System.Collections.Generic.List<Vector3>{Vector3.zero,Vector3.forward*100};
                f.SetArcDistance(0,new System.Collections.Generic.List<float>{0,100});
            }
            Assert.IsFalse(f.DesiredSpeedInitialized);Assert.AreEqual(0,f.BaseDesiredSpeed);Assert.AreEqual(0,f.CurrentSpeed);
            var step=typeof(TrackWaypointFollower).GetMethod("FixedUpdate",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance);
            step.Invoke(f,null);
            Assert.AreEqual(movement&&path,f.DesiredSpeedInitialized);
            Assert.AreEqual(movement&&path?9:0,f.BaseDesiredSpeed);Assert.AreEqual(movement&&path?9:0,f.DesiredSpeed);
            Assert.AreEqual(movement&&path?9:0,f.CurrentSpeed);Assert.AreEqual(0,f.IdmAccel);
            f.isMovementEnabled=false;step.Invoke(f,null);
            Assert.AreEqual(movement&&path,f.DesiredSpeedInitialized); // observation latch, never a movement switch
        }
        finally {UnityEngine.Object.DestroyImmediate(go);}
    }

    [Test]
    public void ActualBridgePublishesTheNativeInitializationTransitionAsBooleans()
    {
        var root=new GameObject("initialization-observation-bridge");var actorObject=new GameObject("initialization-observation-actor");
        try {
            var actor=actorObject.AddComponent<LeadVehicle>();var f=actorObject.GetComponent<TrackWaypointFollower>();
            typeof(TrackWaypointFollower).GetMethod("Awake",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).Invoke(f,null);
            actorObject.GetComponent<SpeedProfiler>().Initialise(new LeadVehicleConfig {speedProfileType="constant",speedMps=9});
            f.reactionIdm=true;f.loop=false;f.waypoints=new System.Collections.Generic.List<Vector3>{Vector3.zero,Vector3.forward*100};
            f.SetArcDistance(0,new System.Collections.Generic.List<float>{0,100});
            var bridge=root.AddComponent<AVBridge>();bridge.trafficActors.Add(actor);
            var populate=typeof(AVBridge).GetMethod("PopulateTrafficActorState",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance);
            var before=new VehicleState();populate.Invoke(bridge,new object[]{before});
            Assert.AreEqual(new[]{false},before.trafficActorDesiredSpeedInitialized);Assert.AreEqual(new[]{0f},before.trafficActorDesiredSpeedMps);
            f.isMovementEnabled=true;
            typeof(TrackWaypointFollower).GetMethod("FixedUpdate",System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Instance).Invoke(f,null);
            var after=new VehicleState();populate.Invoke(bridge,new object[]{after});
            Assert.AreEqual(new[]{true},after.trafficActorDesiredSpeedInitialized);Assert.AreEqual(new[]{9f},after.trafficActorDesiredSpeedMps);
            string first=JsonUtility.ToJson(before),second=JsonUtility.ToJson(after);
            StringAssert.Contains("\"trafficActorDesiredSpeedInitialized\":[false]",first);
            StringAssert.Contains("\"trafficActorDesiredSpeedInitialized\":[true]",second);
            string output=Environment.GetEnvironmentVariable("AV_NATIVE_INITIALIZATION_TEST_OUTPUT");
            if(!String.IsNullOrEmpty(output))System.IO.File.WriteAllText(output,"{\"before\":"+first+",\"after\":"+second+"}");
        }
        finally {UnityEngine.Object.DestroyImmediate(actorObject);UnityEngine.Object.DestroyImmediate(root);}
    }
}
