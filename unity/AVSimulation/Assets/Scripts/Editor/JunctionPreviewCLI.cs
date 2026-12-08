using System;
using System.Collections.Generic;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

/// <summary>Isolated, explicit static development capture. Does not save a scene or launch a drive.</summary>
public static class JunctionPreviewCLI
{
    [Serializable] private class Views { public int width, height; public float vertical_fov_deg; public View[] views; }
    [Serializable] private class View { public string id, road_id; public double station_m; public Vector3 camera_position; public float heading_right_deg, pitch_down_deg; }
    [Serializable] private class FrameReceipt { public string id,road_id,rgb,paint; public double station_m; public Vector3 camera_position; public float[] world_to_camera,projection; }
    [Serializable] private class Receipt {
        public string schema_version="junction_static_camera_preview_v1", artifact_sha256, track_sha256, specification_sha256, views_sha256, unity_version;
        public bool driving_qualified=false, branch_control_supported=false;
        public int width,height; public float vertical_fov_deg; public FrameReceipt[] captures;
    }
    internal static string Arg(string key) {
        var args=Environment.GetCommandLineArgs();
        for(int i=0;i+1<args.Length;i++) if(args[i]==key) return args[i+1];
        throw new ArgumentException("Missing "+key);
    }
    internal static Material Material(Color color, bool lit) {
        var shader=Shader.Find(lit?"Universal Render Pipeline/Lit":"Universal Render Pipeline/Unlit");
        if(shader==null) throw new InvalidOperationException("Required URP shader unavailable.");
        var material=new Material(shader); material.SetColor("_BaseColor",color);
        if(lit) { material.SetFloat("_Smoothness",0); material.SetFloat("_Metallic",0); }
        return material;
    }
    internal static float[] Matrix(Matrix4x4 matrix) {
        var values=new float[16]; for(int r=0;r<4;r++) for(int c=0;c<4;c++) values[4*r+c]=matrix[r,c]; return values;
    }
    internal static void Render(Camera camera, RenderTexture target, string path) {
        // Editor startup can otherwise save an empty RGB while the following
        // teacher is already ready. Warm both geometry and material variants.
        for(int i=0;i<3;i++) RenderPipeline.SubmitRenderRequest(camera,new UniversalRenderPipeline.SingleCameraRequest { destination=target });
        var previous=RenderTexture.active;
        try {
            RenderTexture.active=target;
            var texture=new Texture2D(target.width,target.height,TextureFormat.RGB24,false);
            texture.ReadPixels(new Rect(0,0,target.width,target.height),0,0); texture.Apply();
            byte[] bytes=texture.EncodeToPNG();
            using(var file=new FileStream(path,FileMode.CreateNew)) file.Write(bytes,0,bytes.Length);
            UnityEngine.Object.DestroyImmediate(texture);
        } finally { RenderTexture.active=previous; }
    }
    public static void Capture() {
        bool previousAsyncCompilation=ShaderUtil.allowAsyncCompilation;
        ShaderUtil.allowAsyncCompilation=false;
        try {
            string surface=Arg("-junctionSurface"),track=Arg("-junctionTrack"),spec=Arg("-junctionSpec"),viewsPath=Arg("-junctionViews"),output=Arg("-junctionOutput");
            // Explicit pins are supplied by the caller, never inferred from a mutable selector.
            string artifact=Arg("-junctionArtifactSha"),trackHash=Arg("-junctionTrackSha"),specHash=Arg("-junctionSpecSha"),viewsHash=Arg("-junctionViewsSha");
            if(RoadJunctionSurface.Sha256(File.ReadAllBytes(track))!=trackHash || RoadJunctionSurface.Sha256(File.ReadAllBytes(spec))!=specHash ||
               RoadJunctionSurface.Sha256(File.ReadAllBytes(viewsPath))!=viewsHash) throw new ArgumentException("Capture source pin mismatch.");
            var geometry=RoadJunctionSurface.LoadFile(surface,artifact,trackHash,specHash);
            var views=JsonUtility.FromJson<Views>(File.ReadAllText(viewsPath));
            if(views==null || views.width<64 || views.width>4096 || views.height<64 || views.height>4096 || views.vertical_fov_deg<20 || views.vertical_fov_deg>100 || views.views==null || views.views.Length==0 || views.views.Length>1000)
                throw new ArgumentException("Invalid preview camera contract.");
            if(Directory.Exists(output)) throw new ArgumentException("Capture output directory must be new.");
            Directory.CreateDirectory(output);
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
            var roadMat=Material(new Color(.3f,.3f,.3f),true); var paintMat=Material(Color.white,true);
            var black=Material(Color.black,false); var white=Material(Color.white,false);
            var root=geometry.CreatePreview(null,roadMat,paintMat);
            var ground=GameObject.CreatePrimitive(PrimitiveType.Plane); ground.name="DevelopmentGround";
            ground.transform.position=new Vector3(0,geometry.Parts[0].Vertices[0].y-.1f,0); ground.transform.localScale=new Vector3(400,1,400);
            var grass=Material(new Color(.20f,.32f,.12f),true); ground.GetComponent<Renderer>().sharedMaterial=grass;
            var light=new GameObject("DevelopmentSun").AddComponent<Light>(); light.type=LightType.Directional; light.intensity=1; light.transform.rotation=Quaternion.Euler(50,-30,0);
            RenderSettings.ambientMode=AmbientMode.Flat; RenderSettings.ambientLight=new Color(.5f,.5f,.5f); RenderSettings.fog=false;
            var camera=new GameObject("DevelopmentCamera").AddComponent<Camera>(); camera.enabled=false;
            camera.clearFlags=CameraClearFlags.SolidColor; camera.nearClipPlane=.1f; camera.farClipPlane=180;
            camera.fieldOfView=views.vertical_fov_deg; camera.aspect=(float)views.width/views.height; camera.allowHDR=false; camera.allowMSAA=false;
            var data=camera.GetUniversalAdditionalCameraData(); data.renderPostProcessing=false; data.antialiasing=AntialiasingMode.None; data.renderShadows=false;
            var target=new RenderTexture(views.width,views.height,24,RenderTextureFormat.ARGB32) { antiAliasing=1 }; target.Create();
            var captures=new List<FrameReceipt>(); var ids=new HashSet<string>();
            foreach(var view in views.views) {
                if(view==null || string.IsNullOrEmpty(view.id) || !System.Text.RegularExpressions.Regex.IsMatch(view.id,"^[A-Za-z0-9_-]+$") || !ids.Add(view.id) ||
                   !float.IsFinite(view.camera_position.x) || !float.IsFinite(view.camera_position.y) || !float.IsFinite(view.camera_position.z) ||
                   !float.IsFinite(view.heading_right_deg) || !float.IsFinite(view.pitch_down_deg)) throw new ArgumentException("Invalid camera view.");
                camera.transform.position=view.camera_position; camera.transform.rotation=Quaternion.Euler(view.pitch_down_deg,view.heading_right_deg,0);
                camera.backgroundColor=new Color(.53f,.69f,.84f);
                foreach(var renderer in root.GetComponentsInChildren<MeshRenderer>()) renderer.sharedMaterial=renderer.name=="junction/paint"?paintMat:roadMat;
                ground.GetComponent<Renderer>().sharedMaterial=grass;
                string rgb=view.id+"_rgb.png", paint=view.id+"_paint.png";
                Render(camera,target,Path.Combine(output,rgb));
                camera.backgroundColor=Color.black;
                foreach(var renderer in root.GetComponentsInChildren<MeshRenderer>()) renderer.sharedMaterial=renderer.name=="junction/paint"?white:black;
                ground.GetComponent<Renderer>().sharedMaterial=black;
                Render(camera,target,Path.Combine(output,paint));
                captures.Add(new FrameReceipt { id=view.id,road_id=view.road_id,station_m=view.station_m,camera_position=view.camera_position,rgb=rgb,paint=paint,
                    world_to_camera=Matrix(camera.worldToCameraMatrix),projection=Matrix(camera.projectionMatrix) });
            }
            target.Release(); UnityEngine.Object.DestroyImmediate(target);
            var receipt=new Receipt { artifact_sha256=artifact,track_sha256=trackHash,specification_sha256=specHash,views_sha256=viewsHash,unity_version=Application.unityVersion,
                width=views.width,height=views.height,vertical_fov_deg=views.vertical_fov_deg,captures=captures.ToArray() };
            File.WriteAllText(Path.Combine(output,"receipt.json"),JsonUtility.ToJson(receipt,true));
            Debug.Log("JunctionPreviewCLI: rendered "+captures.Count+" static RGB/paint pairs. No driving qualification.");
            ShaderUtil.allowAsyncCompilation=previousAsyncCompilation; EditorApplication.Exit(0);
        } catch(Exception error) { ShaderUtil.allowAsyncCompilation=previousAsyncCompilation; Debug.LogException(error); EditorApplication.Exit(1); }
    }
}
