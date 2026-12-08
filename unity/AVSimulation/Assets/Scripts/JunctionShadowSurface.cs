using System;
using System.IO;
using System.Linq;
using UnityEngine;

/// <summary>Explicit, source-pinned junction scenery for mainline shadow drives.
/// Original root collider/path remain authoritative for the acquisition pilot.
/// No branch collider, pose reset, route action or steering authority is added.</summary>
public static class JunctionShadowSurface
{
    [Serializable] private class Manifest {
        public string schema_version, surface, surface_sha256, track, track_sha256, specification_sha256;
    }
    public static bool InstallIfRequested(RoadGenerator generator)
    {
        string file = Environment.GetEnvironmentVariable("AV_JUNCTION_SHADOW_MANIFEST");
        if(string.IsNullOrEmpty(file)) return false;
        if(!Application.isPlaying) return false;
        try {
            Install(generator, File.ReadAllText(file), Environment.GetCommandLineArgs());
            return true;
        } catch(Exception error) {
            Debug.LogException(error);
            Debug.LogError("Junction shadow: invalid source binding; terminating acquisition.");
            Application.Quit(2);
            throw;
        }
    }
    public static GameObject Install(RoadGenerator generator, string manifestJson, string[] arguments)
    {
        var pin = JsonUtility.FromJson<Manifest>(manifestJson);
        if(pin == null || pin.schema_version != "junction_mainline_shadow_v1" || generator == null || generator.TrackPath == null)
            throw new ArgumentException("Invalid mainline shadow manifest or root geometry.");
        int index = Array.IndexOf(arguments, "--track-yaml");
        if(index < 0 || index + 1 >= arguments.Length || Path.GetFullPath(arguments[index+1]) != Path.GetFullPath(pin.track) ||
            RoadJunctionSurface.Sha256(File.ReadAllBytes(pin.track)) != pin.track_sha256)
            throw new ArgumentException("Shadow surface and actual pilot track differ.");
        var surface = RoadJunctionSurface.LoadFile(pin.surface, pin.surface_sha256, pin.track_sha256, pin.specification_sha256);
        var renderers = generator.GetComponentsInChildren<Renderer>();
        var pavement = renderers.Single(r=>r.name=="TrackRoad").sharedMaterial;
        var paint = renderers.First(r=>r.name!="TrackRoad").sharedMaterial;
        var root = surface.CreatePreview(null, pavement, paint);
        foreach(var renderer in renderers) renderer.enabled=false;
        Debug.Log("JUNCTION_SHADOW_INSTALLED physicsTime="+Time.fixedTimeAsDouble.ToString("R")+
                  " surfaceSha="+pin.surface_sha256+" source=mainline_collider_pilot branchControl=false");
        return root;
    }
}
