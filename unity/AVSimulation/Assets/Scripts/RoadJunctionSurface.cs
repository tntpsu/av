using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Security.Cryptography;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>Opt-in source-bound preview meshes. Never installed by RoadGenerator.</summary>
public sealed class RoadJunctionSurface
{
    [Serializable] private class Point { public double x, y, z; }
    [Serializable] private class Part { public string id, kind; public Point[] vertices; public int[] triangles; public double area_m2; }
    [Serializable] private class Payload {
        public string schema_version, source_sha256, source_file_sha256, specification_file_sha256;
        public bool branch_control_supported, route_completion_qualified;
        public Part[] meshes;
    }
    public sealed class MeshPart {
        public string Id { get; private set; }
        public string Kind { get; private set; }
        public ReadOnlyCollection<Vector3> Vertices { get; private set; }
        public ReadOnlyCollection<int> Triangles { get; private set; }
        internal MeshPart(string id, string kind, Vector3[] vertices, int[] triangles) {
            Id=id; Kind=kind; Vertices=Array.AsReadOnly(vertices); Triangles=Array.AsReadOnly(triangles);
        }
    }
    public ReadOnlyCollection<MeshPart> Parts { get; private set; }
    public bool BranchControlSupported => false;
    private RoadJunctionSurface(List<MeshPart> parts) { Parts=parts.AsReadOnly(); }
    public static string Sha256(byte[] bytes) {
        using(var sha=SHA256.Create()) return BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
    }
    private static void Hash(string value) {
        if(value==null || value.Length!=64 || !System.Text.RegularExpressions.Regex.IsMatch(value,"^[0-9a-fA-F]+$"))
            throw new ArgumentException("Expected a complete SHA256 source pin.");
    }
    public static RoadJunctionSurface LoadFile(string file, string expectedArtifact, string expectedTrack, string expectedSpecification) {
        Hash(expectedArtifact);
        byte[] bytes=File.ReadAllBytes(file);
        if(!string.Equals(Sha256(bytes),expectedArtifact,StringComparison.OrdinalIgnoreCase)) throw new ArgumentException("Surface artifact hash mismatch.");
        return LoadJson(System.Text.Encoding.UTF8.GetString(bytes),expectedTrack,expectedSpecification);
    }
    public static RoadJunctionSurface LoadJson(string json, string expectedTrack, string expectedSpecification) {
        Hash(expectedTrack); Hash(expectedSpecification);
        var payload=JsonUtility.FromJson<Payload>(json);
        if(payload==null || payload.schema_version!="road_junction_surface_v1" || payload.branch_control_supported || payload.route_completion_qualified)
            throw new ArgumentException("Unsupported or control-authoritative surface.");
        Hash(payload.source_sha256);
        if(!string.Equals(payload.source_file_sha256,expectedTrack,StringComparison.OrdinalIgnoreCase) ||
           !string.Equals(payload.specification_file_sha256,expectedSpecification,StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Surface belongs to a different track/specification.");
        if(payload.meshes==null || payload.meshes.Length!=2) throw new ArgumentException("Expected pavement and paint meshes.");
        var parts=new List<MeshPart>(); var seen=new HashSet<string>(); var kinds=new HashSet<string>();
        foreach(var part in payload.meshes) {
            if(part==null || string.IsNullOrEmpty(part.id) || !seen.Add(part.id) || !kinds.Add(part.kind) || (part.kind!="paint" && part.kind!="pavement") ||
               part.vertices==null || part.vertices.Length<3 || part.vertices.Length>300000 || part.triangles==null || part.triangles.Length==0 ||
               part.triangles.Length%3!=0 || part.triangles.Length>1800000 || !double.IsFinite(part.area_m2) || part.area_m2<=0)
                throw new ArgumentException("Invalid surface mesh contract.");
            var vertices=new Vector3[part.vertices.Length];
            for(int i=0;i<vertices.Length;i++) {
                var p=part.vertices[i];
                if(p==null || !double.IsFinite(p.x) || !double.IsFinite(p.y) || !double.IsFinite(p.z) || Math.Max(Math.Abs(p.x),Math.Abs(p.z))>100000 || Math.Abs(p.y)>10000)
                    throw new ArgumentException("Invalid surface vertex.");
                vertices[i]=new Vector3((float)p.x,(float)p.y,(float)p.z);
            }
            double area=0;
            for(int i=0;i<part.triangles.Length;i+=3) {
                int a=part.triangles[i], b=part.triangles[i+1], c=part.triangles[i+2];
                if(a<0 || b<0 || c<0 || a>=vertices.Length || b>=vertices.Length || c>=vertices.Length)
                    throw new ArgumentException("Surface triangle index outside vertex array.");
                double ux=(double)vertices[b].x-vertices[a].x, uz=(double)vertices[b].z-vertices[a].z;
                double vx=(double)vertices[c].x-vertices[a].x, vz=(double)vertices[c].z-vertices[a].z;
                double up=uz*vx-ux*vz;
                if(up<=0 || vertices[b].y!=vertices[a].y || vertices[c].y!=vertices[a].y) throw new ArgumentException("Surface must have flat, upward nondegenerate triangles.");
                area+=up/2;
            }
            if(Math.Abs(area-part.area_m2)>Math.Max(.002,part.area_m2*.0001)) throw new ArgumentException("Surface area does not match its mesh.");
            parts.Add(new MeshPart(part.id,part.kind,vertices,(int[])part.triangles.Clone()));
        }
        return new RoadJunctionSurface(parts);
    }
    public GameObject CreatePreview(Transform parent, Material pavement, Material paint) {
        if(pavement==null || paint==null) throw new ArgumentException("Preview materials must be explicit.");
        var root=new GameObject("JunctionSurfacePreview_NoDrivingAuthority"); root.transform.SetParent(parent,false);
        foreach(var part in Parts) {
            var obj=new GameObject(part.Id); obj.transform.SetParent(root.transform,false);
            var mesh=new Mesh { name=part.Id, indexFormat=IndexFormat.UInt32 };
            var v=new Vector3[part.Vertices.Count]; part.Vertices.CopyTo(v,0);
            var t=new int[part.Triangles.Count]; part.Triangles.CopyTo(t,0);
            mesh.vertices=v; mesh.triangles=t;
            var normals=new Vector3[v.Length]; for(int i=0;i<normals.Length;i++) normals[i]=Vector3.up; mesh.normals=normals; mesh.RecalculateBounds();
            obj.AddComponent<MeshFilter>().sharedMesh=mesh;
            obj.AddComponent<MeshRenderer>().sharedMaterial=part.Kind=="paint"?paint:pavement;
        }
        return root;
    }
}
