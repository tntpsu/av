// Editor-only script injected into a disposable project. Bake visible geometry, never a drive.
using System;
using System.IO;
using System.Linq;
using System.Reflection;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Obj = UnityEngine.Object;

public static class StandaloneCameraBuild
{
    const string Scene = "Assets/CameraLab.unity";

    static GameObject At(Transform t)
    {
        var copy = new GameObject("Static mesh");
        copy.transform.SetPositionAndRotation(t.position, t.rotation);
        copy.transform.localScale = t.lossyScale;
        copy.layer = t.gameObject.layer;
        return copy;
    }

    static Camera CopyCamera(Camera source)
    {
        var cam = At(source.transform).AddComponent<Camera>();
        cam.CopyFrom(source);
        cam.enabled = false;
        cam.targetTexture = null;
        return cam;
    }

    static void Bake(string track)
    {
        // Reuse the frozen Editor rig without adding the player component to its project.
        const BindingFlags flags = BindingFlags.Static | BindingFlags.NonPublic;
        var rig = typeof(SurroundBudgetCLI);
        rig.GetMethod("Setup", flags).Invoke(null, new object[]{ track });
        var views = (Camera[])rig.GetField("Views", flags).GetValue(null);
        var scene = SceneManager.GetActiveScene();
        var originals = scene.GetRootGameObjects();
        var lab = new GameObject("Static camera lab").AddComponent<StandaloneCameraProbe>();
        lab.display = CopyCamera(views[0]);
        lab.front = CopyCamera(views[1]);
        lab.positions = views.Skip(2).Select(v => v.transform.position).ToArray();
        lab.rotations = views.Skip(2).Select(v => v.transform.rotation).ToArray();
        lab.trackHash = RoadJunctionSurface.Sha256(File.ReadAllBytes(track));
        foreach (var light in Obj.FindObjectsByType<Light>(FindObjectsSortMode.None))
        {
            if (!light.enabled) continue;
            var copy = At(light.transform).AddComponent<Light>();
            EditorUtility.CopySerialized(light, copy);
            if (light == RenderSettings.sun) RenderSettings.sun = copy;
        }
        foreach (var renderer in Obj.FindObjectsByType<MeshRenderer>(FindObjectsSortMode.None))
        {
            if (!renderer.enabled) continue;
            var mesh = renderer.GetComponent<MeshFilter>().sharedMesh;
            if (!mesh) throw new InvalidOperationException("Missing scene mesh");
            var go = At(renderer.transform);
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            var copy = go.AddComponent<MeshRenderer>();
            copy.sharedMaterials = renderer.sharedMaterials;
            copy.shadowCastingMode = renderer.shadowCastingMode;
            copy.receiveShadows = renderer.receiveShadows;
            lab.meshCount++;
        }
        foreach (var root in originals) Obj.DestroyImmediate(root);
        if (lab.meshCount < 25 || Obj.FindObjectsByType<MonoBehaviour>(
                FindObjectsInactive.Include, FindObjectsSortMode.None).Any(b => b != lab))
            throw new InvalidOperationException("Unexpected rig contents");
        if (!EditorSceneManager.SaveScene(scene, Scene)) throw new IOException("Scene save failed");
    }

    public static void Build()
    {
        try
        {
            var output = JunctionPreviewCLI.Arg("-labOutput");
            if (!Application.isBatchMode || Directory.Exists(output) || File.Exists(Scene)
                || !File.Exists("CameraLab.private") || File.Exists("Assets/Scripts/Editor/AutoPlayScene.cs"))
                throw new InvalidOperationException("Requires a new private project and output");
            Bake(JunctionPreviewCLI.Arg("-budgetTrack"));
            PlayerSettings.companyName = "OfflineCameraLab";
            PlayerSettings.productName = "CameraBudgetLab";
            PlayerSettings.SetApplicationIdentifier(NamedBuildTarget.Standalone, "local.av.camera-budget-lab");
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions {
                scenes = new[] { Scene }, target = BuildTarget.StandaloneOSX,
                options = BuildOptions.None, locationPathName = output
            });
            if (report.summary.result != BuildResult.Succeeded)
                throw new InvalidOperationException("Standalone build failed");
            EditorApplication.Exit(0);
        }
        catch (Exception error) { Debug.LogException(error); EditorApplication.Exit(1); }
    }
}
