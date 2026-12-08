using System;
using System.IO;
using System.Linq;
using NUnit.Framework;
using UnityEngine;

public class JunctionShadowSurfaceTests {
    [Serializable] private class Manifest {
        public string schema_version="junction_mainline_shadow_v1", surface, surface_sha256, track, track_sha256, specification_sha256;
    }
    private const string Hash="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private string temp, oldEnvironment;
    private GameObject road, preview;
    private Material material;
    [SetUp] public void Setup() {
        oldEnvironment=Environment.GetEnvironmentVariable("AV_JUNCTION_SHADOW_MANIFEST");
        Environment.SetEnvironmentVariable("AV_JUNCTION_SHADOW_MANIFEST",null);
        temp=Path.Combine(Path.GetTempPath(),"junction-shadow-tests-"+Guid.NewGuid().ToString("N"));Directory.CreateDirectory(temp);
    }
    [TearDown] public void Cleanup() {
        Environment.SetEnvironmentVariable("AV_JUNCTION_SHADOW_MANIFEST",oldEnvironment);
        foreach(var root in new[]{preview,road}) if(root!=null) {
            foreach(var filter in root.GetComponentsInChildren<MeshFilter>()) UnityEngine.Object.DestroyImmediate(filter.sharedMesh);
            UnityEngine.Object.DestroyImmediate(root);
        }
        if(material!=null) UnityEngine.Object.DestroyImmediate(material);
        Directory.Delete(temp,true);
    }
    private RoadGenerator Generator() {
        road=new GameObject("ShadowRootTest");var generator=road.AddComponent<RoadGenerator>();generator.generateOnStart=false;
        material=new Material(Shader.Find("Universal Render Pipeline/Unlit"));
        generator.roadMaterial=material;generator.whiteLaneMaterial=material;generator.yellowLaneMaterial=material;
        File.WriteAllText(Path.Combine(temp,"track.yml"),"name: shadow_test\nlanes: 3\nroad_width: 10.8\nsegments:\n- type: straight\n  length: 30\n");
        generator.GenerateTrackRoad(TrackLoader.LoadFromText(File.ReadAllText(Path.Combine(temp,"track.yml"))));return generator;
    }
    private Manifest Pin() {
        var m=new Manifest {track=Path.Combine(temp,"track.yml"),surface=Path.Combine(temp,"surface.json"),specification_sha256=Hash};
        m.track_sha256=RoadJunctionSurface.Sha256(File.ReadAllBytes(m.track));
        string points="{\"x\":0,\"y\":0,\"z\":0},{\"x\":0,\"y\":0,\"z\":10},{\"x\":10,\"y\":0,\"z\":0}";
        string part="{\"id\":\"KIND\",\"kind\":\"KIND\",\"area_m2\":50,\"vertices\":["+points+"],\"triangles\":[0,1,2]}";
        File.WriteAllText(m.surface,"{\"schema_version\":\"road_junction_surface_v1\",\"source_sha256\":\""+Hash+"\",\"source_file_sha256\":\""+m.track_sha256+"\",\"specification_file_sha256\":\""+Hash+"\",\"branch_control_supported\":false,\"route_completion_qualified\":false,\"meshes\":["+part.Replace("KIND","pavement")+","+part.Replace("KIND","paint")+"]}");
        m.surface_sha256=RoadJunctionSurface.Sha256(File.ReadAllBytes(m.surface));return m;
    }
    [Test] public void NoRequestedManifestLeavesExistingGeometryAlone() {
        var generator=Generator();var before=road.GetComponentsInChildren<Renderer>().Select(r=>r.enabled).ToArray();
        Assert.IsFalse(JunctionShadowSurface.InstallIfRequested(generator));
        CollectionAssert.AreEqual(before,road.GetComponentsInChildren<Renderer>().Select(r=>r.enabled).ToArray());
    }
    [Test] public void SourceBoundPreviewPreservesPilotColliderAndAddsNoBranchCollider() {
        var generator=Generator();var m=Pin();var path=generator.TrackPath;var colliders=road.GetComponentsInChildren<Collider>();
        preview=JunctionShadowSurface.Install(generator,JsonUtility.ToJson(m),new[]{"--track-yaml",m.track});
        Assert.AreSame(path,generator.TrackPath);CollectionAssert.AreEqual(colliders,road.GetComponentsInChildren<Collider>());
        Assert.IsTrue(road.GetComponentsInChildren<Renderer>().All(r=>!r.enabled));
        Assert.AreEqual(0,preview.GetComponentsInChildren<Collider>().Length);
    }
    [Test] public void WrongActualTrackRejectsBeforeHidingNativePaint() {
        var generator=Generator();var m=Pin();
        Assert.Throws<ArgumentException>(()=>JunctionShadowSurface.Install(generator,JsonUtility.ToJson(m),new[]{"--track-yaml",m.track+"wrong"}));
        Assert.IsTrue(road.GetComponentsInChildren<Renderer>().All(r=>r.enabled));
    }
}
