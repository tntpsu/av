using System;
using NUnit.Framework;
using UnityEngine;

public class RoadJunctionSurfaceTests {
    private const string Hash="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private static string Json() {
        string point="{\"x\":0,\"y\":0,\"z\":0},{\"x\":0,\"y\":0,\"z\":10},{\"x\":10,\"y\":0,\"z\":0}";
        string part="{\"id\":\"ID\",\"kind\":\"KIND\",\"area_m2\":50,\"vertices\":["+point+"],\"triangles\":[0,1,2]}";
        return "{\"schema_version\":\"road_junction_surface_v1\",\"source_sha256\":\""+Hash+"\",\"source_file_sha256\":\""+Hash+"\",\"specification_file_sha256\":\""+Hash+"\",\"branch_control_supported\":false,\"route_completion_qualified\":false,\"meshes\":["+
            part.Replace("ID","pavement").Replace("KIND","pavement")+","+part.Replace("ID","paint").Replace("KIND","paint")+"]}";
    }
    [Test] public void SurfaceIsReadOnlyAndHasNoDrivingAuthority() {
        var surface=RoadJunctionSurface.LoadJson(Json(),Hash,Hash);
        Assert.IsFalse(surface.BranchControlSupported); Assert.AreEqual(2,surface.Parts.Count);
        Assert.Throws<NotSupportedException>(()=>((System.Collections.Generic.IList<int>)surface.Parts[0].Triangles)[0]=1);
    }
    [TestCase("schema")] [TestCase("authority")] [TestCase("qualified")] [TestCase("index")] [TestCase("winding")] [TestCase("area")] [TestCase("kind")] [TestCase("track")] [TestCase("spec")]
    public void InvalidMeshOrSourceIsRejected(string defect) {
        string json=Json(),track=Hash,spec=Hash;
        if(defect=="schema") json=json.Replace("road_junction_surface_v1","future");
        if(defect=="authority") json=json.Replace("branch_control_supported\":false","branch_control_supported\":true");
        if(defect=="qualified") json=json.Replace("route_completion_qualified\":false","route_completion_qualified\":true");
        if(defect=="index") json=json.Replace("[0,1,2]","[0,1,3]");
        if(defect=="winding") json=json.Replace("[0,1,2]","[0,2,1]");
        if(defect=="area") json=json.Replace("area_m2\":50","area_m2\":40");
        if(defect=="kind") json=json.Replace("kind\":\"paint","kind\":\"pavement");
        if(defect=="track") track=new string('b',64);
        if(defect=="spec") spec=new string('b',64);
        Assert.Throws<ArgumentException>(()=>RoadJunctionSurface.LoadJson(json,track,spec));
    }
    [Test] public void PreviewCreatesNoColliderOrController() {
        var surface=RoadJunctionSurface.LoadJson(Json(),Hash,Hash);
        var material=new Material(Shader.Find("Universal Render Pipeline/Unlit"));
        var root=surface.CreatePreview(null,material,material);
        try { Assert.AreEqual(2,root.GetComponentsInChildren<MeshRenderer>().Length); Assert.AreEqual(0,root.GetComponentsInChildren<Collider>().Length); }
        finally { foreach(var filter in root.GetComponentsInChildren<MeshFilter>()) UnityEngine.Object.DestroyImmediate(filter.sharedMesh); UnityEngine.Object.DestroyImmediate(root); UnityEngine.Object.DestroyImmediate(material); }
    }
}
