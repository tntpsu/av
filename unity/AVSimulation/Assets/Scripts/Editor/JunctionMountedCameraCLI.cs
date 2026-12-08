using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using Preview = JunctionPreviewCLI;

/// <summary>Source-pinned static car-rig captures. Never starts a driving session.</summary>
public static class JunctionMountedCameraCLI
{
    private const string ScenePath="Assets/Scenes/OvalTrackScene.unity";
    private const string PrefabPath="Assets/Prefabs/CarPrefab.prefab";
    [Serializable] public class FilePin { public string path,sha256; }
    [Serializable] public class Sources { public string schema_version="junction_mounted_sources_v1",unity_version; public FilePin[] files; }
    [Serializable] private class Views { public float static_ride_height_m; public View[] views; }
    [Serializable] private class View { public string id,road_id; public double station_m; public Vector3 body_position; public float heading_right_deg; public bool legacy_root_control; }
    [Serializable] private class Fiducial { public Vector3 world; public Vector2 screen_top_left; }
    [Serializable] private class Frame {
        public string id,road_id,variant,rgb,paint,unpainted; public double station_m;
        public Vector3 body_position,camera_position,camera_forward,camera_up; public float horizontal_fov_deg,vertical_fov_deg;
        public float[] world_to_camera,projection; public Fiducial[] fiducials;
    }
    [Serializable] private class Receipt {
        public string schema_version="junction_mounted_camera_development_v1",artifact_sha256,track_sha256,specification_sha256,views_sha256,sources_sha256,unity_version;
        public bool driving_qualified=false,branch_control_supported=false;
        public int width,height,render_quality_level; public float vertical_fov_deg,static_ride_height_m,paint_width_m,dash_length_m,dash_gap_m; public Frame[] captures;
    }
    private static string Project => Path.GetFullPath(Path.Combine(Application.dataPath,".."));
    public static void VerifySources(Sources sources) {
        if(sources==null || sources.schema_version!="junction_mounted_sources_v1" || sources.unity_version!=Application.unityVersion || sources.files==null || sources.files.Length==0)
            throw new ArgumentException("Invalid mounted capture source manifest.");
        foreach(var pin in sources.files)
            if(pin==null || string.IsNullOrEmpty(pin.path) || RoadJunctionSurface.Sha256(File.ReadAllBytes(pin.path))!=pin.sha256)
                throw new ArgumentException("Mounted capture source changed: "+pin?.path);
    }
    public static void FreezeSources() {
        try {
            string output=Preview.Arg("-junctionSources");
            var paths=new HashSet<string>();
            foreach(string asset in AssetDatabase.GetDependencies(new[]{ScenePath,PrefabPath},true)) {
                string path=Path.GetFullPath(Path.Combine(Project,asset));
                if(File.Exists(path)) { paths.Add(path); if(File.Exists(path+".meta")) paths.Add(path+".meta"); }
            }
            foreach(string path in new[]{"ProjectSettings/QualitySettings.asset","ProjectSettings/GraphicsSettings.asset","ProjectSettings/EditorBuildSettings.asset","Packages/manifest.json","Packages/packages-lock.json", "Assets/Scripts/Editor/JunctionMountedCameraCLI.cs", "Assets/Scripts/Editor/JunctionPreviewCLI.cs", "Assets/Scripts/RoadJunctionSurface.cs","Assets/Scripts/JunctionShadowSurface.cs","Assets/Scripts/RoadGenerator.cs","Assets/Scripts/TrackBuilder.cs","Assets/Scripts/TrackConfig.cs","Assets/Scripts/TrackLoader.cs"}) paths.Add(Path.Combine(Project,path));
            // Static runtime dependencies added by code are absent from the
            // scene asset dependency graph. Pin all script sources and GUIDs.
            foreach(string script in Directory.GetFiles(Path.Combine(Project,"Assets"),"*.cs",SearchOption.AllDirectories)) {
                paths.Add(script); if(File.Exists(script+".meta")) paths.Add(script+".meta");
            }
            var sources=new Sources { unity_version=Application.unityVersion,files=paths.OrderBy(p=>p,StringComparer.Ordinal).Select(p=>new FilePin {path=p,sha256=RoadJunctionSurface.Sha256(File.ReadAllBytes(p))}).ToArray() };
            using(var writer=new StreamWriter(new FileStream(output,FileMode.CreateNew))) writer.Write(JsonUtility.ToJson(sources,true));
            Debug.Log("Mounted camera: froze "+sources.files.Length+" source files."); EditorApplication.Exit(0);
        } catch(Exception error) { Debug.LogException(error); EditorApplication.Exit(1); }
    }
    public static void ApplyActualOptics(CameraCapture capture) {
        if(capture==null || capture.targetCamera==null || capture.captureWidth<64 || capture.captureHeight<64)
            throw new ArgumentException("Actual prefab camera capture settings unavailable.");
        var method=typeof(CameraCapture).GetMethod("ApplyRuntimeConsistency",BindingFlags.Instance|BindingFlags.NonPublic);
        if(method==null) throw new ArgumentException("Runtime camera optics owner changed.");
        bool resolution=capture.enforceScreenResolution;
        try { capture.enforceScreenResolution=false; method.Invoke(capture,null); }
        finally { capture.enforceScreenResolution=resolution; }
        if(!float.IsFinite(capture.targetCamera.fieldOfView) || !float.IsFinite(capture.targetCamera.aspect)) throw new ArgumentException("Nonfinite prefab optics.");
    }
    private static void SetMaterial(Renderer renderer,Material material) {
        renderer.sharedMaterials=Enumerable.Repeat(material,renderer.sharedMaterials.Length).ToArray();
    }
    private static Fiducial[] Fiducials(Camera camera,Renderer[] paint,Texture2D teacher) {
        var result=new List<Fiducial>();
        foreach(var renderer in paint) {
            var filter=renderer.GetComponent<MeshFilter>(); if(filter==null || filter.sharedMesh==null) continue;
            var mesh=filter.sharedMesh; var points=mesh.vertices; var indices=mesh.triangles;
            for(int i=0;i+2<indices.Length;i+=3) {
                Vector3 world=filter.transform.TransformPoint((points[indices[i]]+points[indices[i+1]]+points[indices[i+2]])/3);
                Vector3 screen=camera.WorldToScreenPoint(world);
                if(screen.z<2 || screen.z>60 || screen.x<2 || screen.x>=teacher.width-2 || screen.y<2 || screen.y>=teacher.height-2) continue;
                if(teacher.GetPixel((int)screen.x,(int)screen.y).r<.9f) continue;
                var uv=new Vector2(screen.x,teacher.height-screen.y);
                if(result.Any(p=>Vector2.Distance(p.screen_top_left,uv)<12)) continue;
                result.Add(new Fiducial {world=world,screen_top_left=uv});
                if(result.Count>=64) return result.ToArray();
            }
        }
        if(result.Count<3) throw new ArgumentException("Insufficient visible native paint fiducials.");
        return result.ToArray();
    }
    public static void Capture() {
        bool async=ShaderUtil.allowAsyncCompilation; int previousQuality=QualitySettings.GetQualityLevel(); ShaderUtil.allowAsyncCompilation=false;
        try {
            string sourcesPath=Preview.Arg("-junctionSources"),sourcesHash=Preview.Arg("-junctionSourcesSha");
            if(RoadJunctionSurface.Sha256(File.ReadAllBytes(sourcesPath))!=sourcesHash) throw new ArgumentException("Source manifest pin mismatch.");
            var sources=JsonUtility.FromJson<Sources>(File.ReadAllText(sourcesPath));VerifySources(sources);
            string track=Preview.Arg("-junctionTrack"),spec=Preview.Arg("-junctionSpec"),viewsPath=Preview.Arg("-junctionViews"),output=Preview.Arg("-junctionOutput");
            string trackHash=Preview.Arg("-junctionTrackSha"),specHash=Preview.Arg("-junctionSpecSha"),viewsHash=Preview.Arg("-junctionViewsSha"),artifact=Preview.Arg("-junctionArtifactSha");
            if(RoadJunctionSurface.Sha256(File.ReadAllBytes(track))!=trackHash || RoadJunctionSurface.Sha256(File.ReadAllBytes(spec))!=specHash || RoadJunctionSurface.Sha256(File.ReadAllBytes(viewsPath))!=viewsHash) throw new ArgumentException("Map/style/view pin mismatch.");
            var geometry=RoadJunctionSurface.LoadFile(Preview.Arg("-junctionSurface"),artifact,trackHash,specHash);
            var views=JsonUtility.FromJson<Views>(File.ReadAllText(viewsPath));
            if(views==null || views.views==null || views.views.Length<1 || views.views.Length>1000 || !float.IsFinite(views.static_ride_height_m) || views.static_ride_height_m<=0) throw new ArgumentException("Invalid static car poses.");
            if(Directory.Exists(output)) throw new ArgumentException("Mounted output directory must be new.");Directory.CreateDirectory(output);
            EditorSceneManager.OpenScene(ScenePath,OpenSceneMode.Single);
            var style=UnityEngine.Object.FindObjectsByType<RoadGenerator>(FindObjectsInactive.Include,FindObjectsSortMode.None).Single();
            foreach(var generator in UnityEngine.Object.FindObjectsByType<RoadGenerator>(FindObjectsInactive.Include,FindObjectsSortMode.None)) { generator.generateOnStart=false; generator.enabled=false; }
            foreach(var renderer in UnityEngine.Object.FindObjectsByType<Renderer>(FindObjectsInactive.Include,FindObjectsSortMode.None)) renderer.enabled=false;
            foreach(var behaviour in UnityEngine.Object.FindObjectsByType<MonoBehaviour>(FindObjectsInactive.Include,FindObjectsSortMode.None))
                if(!(behaviour is UniversalAdditionalCameraData) && !(behaviour is Volume)) behaviour.enabled=false;
            var car=(GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath));
            foreach(var behaviour in car.GetComponentsInChildren<MonoBehaviour>(true)) if(!(behaviour is UniversalAdditionalCameraData)) behaviour.enabled=false;
            foreach(var body in car.GetComponentsInChildren<Rigidbody>()) body.isKinematic=true;
            var capture=car.GetComponentsInChildren<CameraCapture>(true).Single();ApplyActualOptics(capture);var camera=capture.targetCamera;camera.enabled=false;
            foreach(var other in UnityEngine.Object.FindObjectsByType<Camera>(FindObjectsInactive.Include,FindObjectsSortMode.None)) other.enabled=false;
            var legacy=BuildLegacy(style,track);var legacyObj=legacy.gameObject;
            var legacyRenderers=legacyObj.GetComponentsInChildren<Renderer>();var legacyPaint=legacyRenderers.Where(r=>r.name!="TrackRoad").ToArray();
            var pavement=legacyRenderers.Single(r=>r.name=="TrackRoad").sharedMaterial;
            var paintMaterial=legacyPaint.First().sharedMaterial;
            var junction=geometry.CreatePreview(null,pavement,paintMaterial);var junctionRenderers=junction.GetComponentsInChildren<Renderer>();var junctionPaint=junctionRenderers.Where(r=>r.name=="junction/paint").ToArray();
            var carRenderers=car.GetComponentsInChildren<Renderer>(true);var activeRenderers=legacyRenderers.Concat(junctionRenderers).Concat(carRenderers).ToArray();
            var materials=activeRenderers.ToDictionary(r=>r,r=>r.sharedMaterials);
            var black=Preview.Material(Color.black,false);var white=Preview.Material(Color.white,false);
            var target=new RenderTexture(capture.captureWidth,capture.captureHeight,24,RenderTextureFormat.ARGB32) {antiAliasing=1};target.Create();camera.targetTexture=target;
            var originalBackground=camera.backgroundColor; var frames=new List<Frame>();var ids=new HashSet<string>();
            foreach(var view in views.views) {
                if(view==null || string.IsNullOrEmpty(view.id) || !System.Text.RegularExpressions.Regex.IsMatch(view.id,"^[A-Za-z0-9_-]+$") || !ids.Add(view.id) || !float.IsFinite(view.body_position.x) || !float.IsFinite(view.body_position.y) || !float.IsFinite(view.body_position.z) || !float.IsFinite(view.heading_right_deg) || !double.IsFinite(view.station_m)) throw new ArgumentException("Invalid source-bound car pose.");
                car.transform.position=view.body_position;car.transform.rotation=Quaternion.Euler(0,view.heading_right_deg,0);
                legacyObj.SetActive(view.legacy_root_control);junction.SetActive(!view.legacy_root_control);
                foreach(var r in activeRenderers) r.sharedMaterials=materials[r];camera.backgroundColor=originalBackground;
                var paint=view.legacy_root_control?legacyPaint:junctionPaint;
                string rgb=view.id+"_rgb.png",unpainted=view.id+"_unpainted.png",teacher=view.id+"_paint.png";
                Preview.Render(camera,target,Path.Combine(output,rgb));
                foreach(var r in paint) SetMaterial(r,black);
                Preview.Render(camera,target,Path.Combine(output,unpainted));
                foreach(var r in activeRenderers) SetMaterial(r,black);foreach(var r in paint) SetMaterial(r,white);camera.backgroundColor=Color.black;
                Preview.Render(camera,target,Path.Combine(output,teacher));
                var texture=new Texture2D(target.width,target.height,TextureFormat.RGB24,false);texture.LoadImage(File.ReadAllBytes(Path.Combine(output,teacher)));
                var fiducials=Fiducials(camera,paint,texture);UnityEngine.Object.DestroyImmediate(texture);
                frames.Add(new Frame {id=view.id,road_id=view.road_id,station_m=view.station_m,variant=view.legacy_root_control?"legacy_root":"junction",rgb=rgb,paint=teacher,unpainted=unpainted,
                    body_position=car.transform.position,camera_position=camera.transform.position,camera_forward=camera.transform.forward,camera_up=camera.transform.up,
                    vertical_fov_deg=camera.fieldOfView,horizontal_fov_deg=2*Mathf.Atan(Mathf.Tan(camera.fieldOfView*Mathf.Deg2Rad/2)*camera.aspect)*Mathf.Rad2Deg,
                    world_to_camera=Preview.Matrix(camera.worldToCameraMatrix),projection=Preview.Matrix(camera.projectionMatrix),fiducials=fiducials});
            }
            camera.targetTexture=null;target.Release();VerifySources(sources);
            var receipt=new Receipt {artifact_sha256=artifact,track_sha256=trackHash,specification_sha256=specHash,views_sha256=viewsHash,sources_sha256=sourcesHash,unity_version=Application.unityVersion,
                width=capture.captureWidth,height=capture.captureHeight,render_quality_level=QualitySettings.GetQualityLevel(),vertical_fov_deg=camera.fieldOfView,static_ride_height_m=views.static_ride_height_m,paint_width_m=legacy.laneLineWidth,dash_length_m=legacy.dashLength,dash_gap_m=legacy.gapLength,captures=frames.ToArray()};
            using(var writer=new StreamWriter(new FileStream(Path.Combine(output,"receipt.json"),FileMode.CreateNew))) writer.Write(JsonUtility.ToJson(receipt,true));
            Debug.Log("Mounted camera: rendered "+frames.Count+" car-rig static RGB/contrast/paint frames; no driving qualification.");
            QualitySettings.SetQualityLevel(previousQuality,true);ShaderUtil.allowAsyncCompilation=async;EditorApplication.Exit(0);
        } catch(Exception error) {QualitySettings.SetQualityLevel(previousQuality,true);ShaderUtil.allowAsyncCompilation=async;Debug.LogException(error);EditorApplication.Exit(1);}
    }
    [Serializable] private class PaintPath { public Vector3[] points; }
    [Serializable] private class NativeBoundary { public int boundary_index; public PaintPath[] paths; }
    [Serializable] private class NativePaint {
        public string schema_version="native_root_rendered_paint_v1",track_file_sha256,sources_sha256,unity_version;
        public float paint_width_m,dash_length_m,dash_gap_m,paint_lift_m;public NativeBoundary[] boundaries;
    }
    private static RoadGenerator BuildLegacy(RoadGenerator style,string track) {
        var obj=new GameObject("MountedLegacyRoot");var result=obj.AddComponent<RoadGenerator>();result.generateOnStart=false;
        result.roadMaterial=style.roadMaterial;result.whiteLaneMaterial=style.whiteLaneMaterial;result.yellowLaneMaterial=style.yellowLaneMaterial;result.dashLength=style.dashLength;result.gapLength=style.gapLength;
        result.GenerateTrackRoad(TrackLoader.LoadFromText(File.ReadAllText(track)));result.enabled=false;return result;
    }
    private static int Root(int[] parent,int i) {while(parent[i]!=i) {parent[i]=parent[parent[i]];i=parent[i];}return i;}
    private static PaintPath[] DashPaths(MeshFilter filter,float width) {
        var mesh=filter.sharedMesh;var vertices=mesh.vertices;var triangles=mesh.triangles;var parent=Enumerable.Range(0,vertices.Length).ToArray();
        for(int i=0;i<triangles.Length;i+=3) {int root=Root(parent,triangles[i]);parent[Root(parent,triangles[i+1])]=root;parent[Root(parent,triangles[i+2])]=root;}
        var groups=Enumerable.Range(0,vertices.Length).GroupBy(i=>Root(parent,i)).OrderBy(g=>g.Min());var result=new List<PaintPath>();
        foreach(var group in groups) {
            var ids=group.OrderBy(i=>i).ToArray();if(ids.Length<4 || ids.Length%2!=0) throw new ArgumentException("Native dash is not a paired strip.");
            var points=new List<Vector3>();
            for(int i=0;i<ids.Length;i+=2) {
                Vector3 a=filter.transform.TransformPoint(vertices[ids[i]]),b=filter.transform.TransformPoint(vertices[ids[i+1]]);
                if(Mathf.Abs(Vector3.Distance(a,b)-width)>.001f) throw new ArgumentException("Native dash width differs from its source style.");
                points.Add((a+b)/2);
            }
            result.Add(new PaintPath {points=points.ToArray()});
        }
        return result.ToArray();
    }
    public static void ExportNativePaint() {
        try {
            string sourcePath=Preview.Arg("-junctionSources"),sourceHash=Preview.Arg("-junctionSourcesSha"),track=Preview.Arg("-junctionTrack");
            if(RoadJunctionSurface.Sha256(File.ReadAllBytes(sourcePath))!=sourceHash) throw new ArgumentException("Native paint source pin mismatch.");
            var sources=JsonUtility.FromJson<Sources>(File.ReadAllText(sourcePath));VerifySources(sources);
            EditorSceneManager.OpenScene(ScenePath,OpenSceneMode.Single);
            var style=UnityEngine.Object.FindObjectsByType<RoadGenerator>(FindObjectsInactive.Include,FindObjectsSortMode.None).Single();style.generateOnStart=false;style.enabled=false;
            var legacy=BuildLegacy(style,track);var boundaries=new List<NativeBoundary>();
            for(int k=1;k<legacy.ActiveTrackConfig.lanes;k++) {
                var filter=legacy.GetComponentsInChildren<MeshFilter>().Single(f=>f.name=="LaneDivider"+k);
                boundaries.Add(new NativeBoundary {boundary_index=k,paths=DashPaths(filter,legacy.laneLineWidth)});
            }
            var config=legacy.ActiveTrackConfig;
            var paint=new NativePaint {track_file_sha256=RoadJunctionSurface.Sha256(File.ReadAllBytes(track)),sources_sha256=sourceHash,unity_version=Application.unityVersion,
                paint_width_m=legacy.laneLineWidth,dash_length_m=legacy.dashLength,dash_gap_m=legacy.gapLength,paint_lift_m=.05f,boundaries=boundaries.ToArray()};
            VerifySources(sources);using(var w=new StreamWriter(new FileStream(Preview.Arg("-nativePaintOutput"),FileMode.CreateNew)))w.Write(JsonUtility.ToJson(paint,true));
            Debug.Log("Native paint: exported "+boundaries.Sum(b=>b.paths.Length)+" actual rendered dash paths.");EditorApplication.Exit(0);
        } catch(Exception error) {Debug.LogException(error);EditorApplication.Exit(1);}
    }
}
