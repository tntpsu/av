// Graphics-only development fixtures. Inject into a private Editor copy with SurroundBudgetCLI.
// Never enter Play Mode. Render RGB and independent, depth-tested instance labels in separate passes.
using System;
using System.IO;
using System.Linq;
using System.Reflection;
using UnityEditor;
using UnityEngine;
using Obj = UnityEngine.Object;
using Preview = JunctionPreviewCLI;

public static class MovingCameraCLI
{
    static readonly string[] Names = {"", "front", "right", "left", "rear"};
    static readonly Color[] Palette = { Color.black, Color.red, Color.green, Color.yellow,
                                      Color.blue, Color.magenta, Color.cyan, Color.white };
    static readonly Texture2D[] Pixels = new Texture2D[5];
    static readonly Vector3[] Offset = new Vector3[5];
    static readonly Quaternion[] Local = new Quaternion[5];
    static readonly Transform[] Cars = new Transform[5];
    static Camera[] views;
    static Transform ego;
    static TrackPath road;
    static Renderer[] visible;
    static Material[][] rgb, labels;
    static string output;
    static int episode, tick, last, duration, warmup;
    static float bottom;
    static bool transfer;
    static Quaternion body;

    static Quaternion Heading(float s) => Quaternion.LookRotation(
        road.GetPointAtDistance(s+1) - road.GetPointAtDistance(s-1), Vector3.up);

    static void Rig()
    {
        const BindingFlags flags = BindingFlags.Static | BindingFlags.NonPublic;
        var type = typeof(SurroundBudgetCLI);
        type.GetMethod("Setup", flags).Invoke(null, new object[]{ Preview.Arg("-budgetTrack") });
        views = (Camera[])type.GetField("Views", flags).GetValue(null);
        var buffers = (RenderTexture[])type.GetField("Buffers", flags).GetValue(null);
        var surface = GameObject.Find("Static road").transform;
        road = surface.GetComponent<RoadGenerator>().TrackPath;
        ego = views[1].transform.root;
        var visual = ego.Find("CarVisual");
        var clones = Obj.FindObjectsByType<Transform>(FindObjectsSortMode.None)
            .Where(x => x.name == "CarVisual(Clone)" && x.parent == null).ToArray();
        if (!visual || clones.Length != 24) throw new InvalidOperationException("Unexpected traffic rig");
        foreach (var clone in clones) Obj.DestroyImmediate(clone.gameObject);
        var inv = Quaternion.Inverse(ego.rotation);
        for (int i = 1; i <= 4; i++)
        {
            Offset[i] = inv * (views[i].transform.position - ego.position);
            Local[i] = inv * views[i].transform.rotation;
            var rt = buffers[i];
            views[i].targetTexture = rt;
            Pixels[i] = new Texture2D(rt.width, rt.height, TextureFormat.RGB24, false);
        }
        body = inv * visual.rotation;
        for (int i = 0; i < Cars.Length; i++) Cars[i] = Obj.Instantiate(visual, ego.position, visual.rotation);
        bottom = ego.position.y - Cars[0].GetComponentsInChildren<Renderer>().Min(r => r.bounds.min.y);
        var paints = Palette.Select(c => Preview.Material(c, false)).ToArray();
        // An editor repaint can regenerate unrelated scene meshes after setup. Isolate
        // both passes so their white pixels cannot turn into false instance labels.
        const int layer = 30;
        var all = Obj.FindObjectsByType<Renderer>(FindObjectsSortMode.None);
        if (all.Any(r => r.gameObject.layer == layer)) throw new InvalidOperationException("Lab layer in use");
        visible = all.Where(r => r.enabled && (r.transform.IsChildOf(surface)
            || r.transform.IsChildOf(ego) || Cars.Any(c => r.transform.IsChildOf(c)))).ToArray();
        foreach (var renderer in visible) renderer.gameObject.layer = layer;
        for (int i=1; i<=4; i++) views[i].cullingMask = 1 << layer;
        rgb = visible.Select(r => r.sharedMaterials).ToArray();
        labels = visible.Select(r => {
            int id = r.name == "LaneDivider1" ? 1 : r.name == "LaneDivider2" ? 2 : 0;
            for (int i = 0; i < Cars.Length; i++) if (r.transform.IsChildOf(Cars[i])) id = i+3;
            return Enumerable.Repeat(paints[id], r.sharedMaterials.Length).ToArray();
        }).ToArray();
        if (!visible.Any(r => r.name == "LaneDivider1") || !visible.Any(r => r.name == "LaneDivider2"))
            throw new InvalidOperationException("Missing divider geometry");
    }

    static void Pose(int i, float s, float lateral, float yaw = 0)
    {
        var q = Heading(s);
        Cars[i].SetPositionAndRotation(road.GetPointAtDistance(s) + q * new Vector3(lateral, bottom, 0),
                                       q * Quaternion.Euler(0,yaw,0) * body);
    }

    static void Move()
    {
        float time = tick / 60f;
        bool train = episode < 4;
        int family = episode % 4;
        float speed = train ? 10 : 12;
        float s = (family == 2 ? (train ? 940 : 1004) : (train ? 162 : 417) + family*52) + speed*time;
        if (transfer)
        {
            speed = 11;
            // A different map. Include both arc directions and a straight-to-arc transition.
            s = new float[]{475, 705, 1550, 1850}[family] + speed*time;
        }
        var q = Heading(s);
        float sway = (train ? .18f : .32f) * Mathf.Sin(time * .9f);
        ego.SetPositionAndRotation(road.GetPointAtDistance(s) + q * new Vector3(sway,.797f,0), q);
        for (int i = 2; i <= 4; i++)
            views[i].transform.SetPositionAndRotation(ego.position + q * Offset[i], q * Local[i]);
        foreach (var car in Cars) car.gameObject.SetActive(family != 3);
        if (family == 3) return; // moving empty road, including the ego hood
        if (transfer)
        {
            float lane = family == 1 ? -3.6f : 3.6f;
            Pose(0, s + 18 - 7*Mathf.Sin(time*.48f), 0);
            Pose(1, s - 33 + 3*time + .18f*time*time, lane);
            Pose(2, s + 12 - 2.1f*time, -lane);
            Pose(3, s - 43 + 2.8f*time, 0);
            Pose(4, s + 61 - time, lane);
            return;
        }
        float sign = train ? 1 : -1;
        float a = sign*3.6f;
        // Brake, pull away and uncover the next lead. Keep the target lane clear ahead.
        float u = Mathf.Clamp01((time - (train ? 4 : 5))/4);
        float lateral = family == 1 ? -a * Mathf.SmoothStep(0,1,u) : 0;
        float yaw = family == 1 ? Mathf.Atan2(-a*6*u*(1-u)/4,speed) * Mathf.Rad2Deg : 0;
        Pose(0, s + (family == 1 ? 16 + 5*Mathf.Cos(time*.62f) : 12 + .7f*time), lateral, yaw);
        Pose(1, s - (train ? 19 : 26) + (train ? 4 : 5)*time, a);
        Pose(2, s + (train ? 15 : 20) - (train ? 3 : 3.5f)*time, -a);
        Pose(3, s - 31 + 1.5f*time, 0);
        Pose(4, s + (family == 1 ? 38 : 44) + sign, family == 1 ? 0 : a);
    }

    static bool Due(int i) => i == 1 ? tick%5 == 0 || tick%5 == 2 : tick%6 == 2*(i-2);

    static void Render(int i, bool label, bool warm)
    {
        var cam = views[i];
        var target = cam.targetTexture;
        var background = cam.backgroundColor;
        var clear = cam.clearFlags;
        if (label) { cam.clearFlags = CameraClearFlags.SolidColor; cam.backgroundColor = Color.black; }
        cam.Render();
        cam.backgroundColor = background;
        cam.clearFlags = clear;
        if (warm) return;
        var old = RenderTexture.active;
        RenderTexture.active = target;
        var image = Pixels[i];
        image.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0, false);
        image.Apply(false);
        RenderTexture.active = old;
        string path = Path.Combine(output, label ? "labels" : "rgb",
            $"{episode}-{tick:D4}-{Names[i]}" + (label ? ".png" : ".jpg"));
        byte[] b = label ? image.EncodeToPNG() : image.EncodeToJPG(85);
        using (var f = new FileStream(path, FileMode.CreateNew)) f.Write(b, 0, b.Length);
    }

    static void Pass(bool label, bool warm)
    {
        for (int j=0; j<visible.Length; j++) visible[j].sharedMaterials = (label ? labels : rgb)[j];
        for (int i=1; i<=4; i++) if (warm || Due(i)) Render(i, label, warm);
    }

    static void Next()
    {
        try
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode) throw new InvalidOperationException();
            if (warmup++ < 3) { Pass(false, true); Pass(true, true); return; }
            for (int n=0; n<30; n++, tick++)
            {
                if (tick%2 != 0 && !Due(1)) continue;
                Move();
                Pass(false, false);
                Pass(true, false);
            }
            if (tick < duration*60) return;
            tick = 0;
            if (++episode <= last) return;
            File.WriteAllText(Path.Combine(output, "finished.txt"), "edit-mode-only");
            EditorApplication.update -= Next;
            EditorApplication.Exit(0);
        }
        catch (Exception e) { Debug.LogException(e); EditorApplication.Exit(1); }
    }

    public static void Run()
    {
        if (!Application.isBatchMode || EditorApplication.isPlayingOrWillChangePlaymode ||
            File.Exists("Assets/Scripts/Editor/AutoPlayScene.cs")) throw new InvalidOperationException();
        output = Preview.Arg("-budgetOutput");
        if (Directory.Exists(output)) throw new ArgumentException("New output required");
        string mode = Preview.Arg("-motionCases");
        transfer = mode == "transfer";
        if (transfer && Path.GetFileName(Preview.Arg("-budgetTrack")) != "highway_3lane.yml")
            throw new ArgumentException("Use the independent development map");
        if (!transfer && mode != "smoke" && mode != "development") throw new ArgumentException(mode);
        episode = mode == "development" ? 0 : 4;
        last = mode == "smoke" ? 4 : 7;
        duration = mode == "smoke" ? 1 : 12;
        Directory.CreateDirectory(Path.Combine(output, "rgb"));
        Directory.CreateDirectory(Path.Combine(output, "labels"));
        File.WriteAllText(Path.Combine(output,"map.sha256"),
            RoadJunctionSurface.Sha256(File.ReadAllBytes(Preview.Arg("-budgetTrack"))));
        ShaderUtil.allowAsyncCompilation = false;
        QualitySettings.SetQualityLevel(0, true);
        Rig();
        Move();

        EditorApplication.update += Next;
    }
}
