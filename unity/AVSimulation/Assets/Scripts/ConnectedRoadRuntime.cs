using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;

/// <summary>Explicit physical surface and reporting charts for connected-road experiments.
/// No body pose, velocity, steering, speed target or follower authority is written.</summary>
public sealed class ConnectedRoadRuntime : MonoBehaviour
{
    [Serializable] private class RoadSpec { public string id; public int lanes; public float lane_width_m; }
    [Serializable] private class Link { public string id, from_road, to_road; }
    [Serializable] private class Manifest {
        public string schema_version, track, track_sha256, geometry, geometry_sha256, surface, surface_sha256, specification_sha256;
        public RoadSpec[] roads; public Link[] connections;
    }
    private RoadGenerator generator;
    private Manifest manifest;
    private RoadNetworkGeometry geometry;
    private readonly Dictionary<string,TrackPath> paths = new Dictionary<string,TrackPath>();
    private readonly Dictionary<string,TrackConfig> configs = new Dictionary<string,TrackConfig>();
    public string CurrentRoadId { get; private set; }
    public string TrackSha256 => manifest.track_sha256;
    public string MapSourceSha256 => geometry.SourceFingerprint;
    public string RootRoadId => geometry.RootRoadId;
    public bool IsRootReportingChart => CurrentRoadId==geometry.RootRoadId;
    public int ReportingActorLane(int declaredRootLane,float lateralOffset,float halfWidth,float halfLength,float headingDeltaDeg) {
        // Root actor ordinals keep their established meaning. On a branch the
        // observed body footprint belongs to the current road coordinates.
        if(IsRootReportingChart && declaredRootLane>=0) return declaredRootLane;
        if(!float.IsFinite(lateralOffset) || !float.IsFinite(halfWidth) || !float.IsFinite(halfLength) ||
           !float.IsFinite(headingDeltaDeg) || halfWidth<=0 || halfLength<=0) return -1;
        var config=configs[CurrentRoadId];float w=config.laneWidthM;
        if(!IsRootReportingChart) {
            float angle=headingDeltaDeg*Mathf.Deg2Rad;
            float extent=Mathf.Abs(Mathf.Cos(angle))*halfWidth+Mathf.Abs(Mathf.Sin(angle))*halfLength;
            if(Mathf.Abs(lateralOffset)>config.roadWidth*.5f+extent) return -1;
        }
        return Mathf.Clamp(Mathf.RoundToInt(lateralOffset/w+(config.lanes-1)*.5f),0,config.lanes-1);
    }


    public static bool InstallIfRequested(RoadGenerator generator) {
        string file=Environment.GetEnvironmentVariable("AV_CONNECTED_ROAD_MANIFEST");
        if(String.IsNullOrEmpty(file) || !Application.isPlaying) return false;
        if(!String.IsNullOrEmpty(Environment.GetEnvironmentVariable("AV_JUNCTION_SHADOW_MANIFEST")))
            throw new ArgumentException("Driving and shadow surface options are mutually exclusive.");
        try { Install(generator,File.ReadAllText(file),Environment.GetCommandLineArgs()); return true; }
        catch(Exception error) { Debug.LogException(error); Application.Quit(2); throw; }
    }
    public static ConnectedRoadRuntime Install(RoadGenerator generator,string json,string[] arguments) {
        var pin=JsonUtility.FromJson<Manifest>(json);
        if(pin==null || pin.schema_version!="connected_road_driving_v1" || generator==null || generator.TrackPath==null)
            throw new ArgumentException("Explicit connected driving manifest/root required.");
        int index=Array.IndexOf(arguments,"--track-yaml");
        if(index<0 || index+1>=arguments.Length || Path.GetFullPath(arguments[index+1])!=Path.GetFullPath(pin.track) ||
           RoadJunctionSurface.Sha256(File.ReadAllBytes(pin.track))!=pin.track_sha256)
            throw new ArgumentException("Connected surface differs from the actual loaded track.");
        var geometry=RoadNetworkGeometry.LoadFile(pin.geometry,pin.geometry_sha256,pin.track_sha256);
        var surface=RoadJunctionSurface.LoadFile(pin.surface,pin.surface_sha256,pin.track_sha256,pin.specification_sha256);
        if(pin.roads==null || pin.connections==null || pin.roads.Length!=geometry.Roads.Count)
            throw new ArgumentException("Complete connected lane metadata required.");
        var paths=new Dictionary<string,TrackPath>();var configs=new Dictionary<string,TrackConfig>();
        foreach(var road in pin.roads) {
            if(road==null || !geometry.Roads.ContainsKey(road.id) || paths.ContainsKey(road.id) || road.lanes<1 ||
                !float.IsFinite(road.lane_width_m) || road.lane_width_m<2 || road.lane_width_m>6)
                throw new ArgumentException("Invalid connected lane metadata.");
            var config=JsonUtility.FromJson<TrackConfig>(JsonUtility.ToJson(generator.ActiveTrackConfig));
            if(road.id==geometry.RootRoadId) {
                if(road.lanes!=config.lanes || Mathf.Abs(road.lanes*road.lane_width_m-config.roadWidth)>.001f)
                    throw new ArgumentException("Root lane metadata differs from loaded track.");
                paths.Add(road.id,generator.TrackPath);
            } else {
                paths.Add(road.id,geometry.Roads[road.id].CreateTrackPath(config.speedLimit));
                config.lanes=road.lanes;config.laneWidthM=road.lane_width_m;config.roadWidth=road.lanes*road.lane_width_m;
                config.egoLane=0;config.laneChangePermitted=false;config.loop=false;
            }
            configs.Add(road.id,config);
        }
        foreach(var link in pin.connections)
            if(link==null || String.IsNullOrEmpty(link.id) || !paths.ContainsKey(link.from_road) || !paths.ContainsKey(link.to_road))
                throw new ArgumentException("Invalid connected reporting link.");
        if(generator.GetComponent<ConnectedRoadRuntime>()!=null) throw new ArgumentException("Connected surface already installed.");
        var renderers=generator.GetComponentsInChildren<Renderer>();var colliders=generator.GetComponentsInChildren<Collider>();
        var oldRoad=renderers.Single(x=>x.name=="TrackRoad");
        var roadCollider=oldRoad.GetComponent<MeshCollider>();
        if(roadCollider==null) throw new ArgumentException("Original road collider/material required.");
        var paint=renderers.First(x=>x.name!="TrackRoad").sharedMaterial;
        var root=surface.CreatePreview(null,oldRoad.sharedMaterial,paint);root.name="ConnectedRoadPhysicalSurface";
        var pavement=root.GetComponentsInChildren<MeshFilter>().Single(x=>x.name.EndsWith("pavement"));
        var collider=pavement.gameObject.AddComponent<MeshCollider>();collider.sharedMaterial=roadCollider.sharedMaterial;collider.sharedMesh=pavement.sharedMesh;
        foreach(var renderer in renderers) renderer.enabled=false;
        foreach(var oldCollider in colliders) oldCollider.enabled=false;
        var runtime=generator.gameObject.AddComponent<ConnectedRoadRuntime>();runtime.generator=generator;runtime.manifest=pin;runtime.geometry=geometry;
        foreach(var item in paths)runtime.paths.Add(item.Key,item.Value);
        foreach(var item in configs)runtime.configs.Add(item.Key,item.Value);
        runtime.CurrentRoadId=geometry.RootRoadId;
        Debug.Log("CONNECTED_ROAD_INSTALLED trackSha="+pin.track_sha256+" geometrySha="+pin.geometry_sha256+" surfaceSha="+pin.surface_sha256+" physicsTime="+Time.fixedTimeAsDouble.ToString("R"));
        return runtime;
    }
    public bool SelectReportingRoad(string roadId,string connectionId,string trackSha,GroundTruthReporter reporter) {
        if(trackSha!=TrackSha256 || !paths.ContainsKey(roadId)) throw new ArgumentException("Foreign or unknown reporting road.");
        if(roadId==CurrentRoadId) return false;
        if(!manifest.connections.Any(x=>x.id==connectionId && x.from_road==CurrentRoadId && x.to_road==roadId))
            throw new ArgumentException("Reporting transition lacks a matching connected route.");
        generator.SetConnectedReportingPath(paths[roadId],configs[roadId]);CurrentRoadId=roadId;
        reporter.SetSelectedLane(0);reporter.ResetTimeBasedReferenceToCar("connected reporting chart; body unchanged");
        Debug.Log("CONNECTED_REPORTING_CHART road="+roadId+" physicsTime="+Time.fixedTimeAsDouble.ToString("R")+" bodyReset=false");
        return true;
    }
}
