// Copy into Assets/Scripts/Editor in a throwaway project only. No play mode or scene writes.
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using Unity.Collections;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using Obj = UnityEngine.Object;
using Preview = JunctionPreviewCLI;

public static class SurroundBudgetCLI
{
    const string Scene = "Assets/Scenes/OvalTrackScene.unity";
    const string Prefab = "Assets/Prefabs/CarPrefab.prefab";
    static readonly string[] Names = {"display", "front", "right", "left", "rear"};
    static readonly int[] Sequence = {0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0};
    static readonly Camera[] Views = new Camera[5];
    static readonly RenderTexture[] Buffers = new RenderTexture[8];
    // One reusable destination per sensor and size. Never reuse before Finish
    // and the worker's synchronous copy have both completed.
    static readonly NativeArray<byte>[] Readbacks = new NativeArray<byte>[8];
    static readonly AsyncGPUReadbackRequest[] Pending = new AsyncGPUReadbackRequest[5];
    static readonly Stopwatch Timer = new Stopwatch();
    static string output;
    static int seconds, trial, quality;
    static bool asyncCompilation, encode;
    static readonly Texture2D[] Pixels = new Texture2D[8];
    const int JpegQuality = 85;
    static CameraWorker native;
    static Stream packets;
    static string kind, startupToken;
    static double startupDeadline;
    static readonly byte[][] Staging = {new byte[320*240*4], new byte[640*480*4]};

    static void CloseWorker()
    {
        if (native == null) return;
        try
        {
            native.Dispose();
            File.WriteAllText(Path.Combine(output, "worker-counts.csv"), string.Join(",", native.Counts));
        }
        finally { packets.Dispose(); native = null; }
    }
    static StreamWriter log;
    static double Millis => Timer.ElapsedTicks * 1000.0 / Stopwatch.Frequency;

    static RenderTexture Texture(int w, int h)
    {
        var rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32) {antiAliasing = 1};
        if (!rt.Create()) throw new InvalidOperationException("Camera target unavailable");
        return rt;
    }

    static void Setup(string track)
    {
        EditorSceneManager.OpenScene(Scene, OpenSceneMode.Single);
        var style = Obj.FindObjectsByType<RoadGenerator>(FindObjectsInactive.Include).Single();
        foreach (var b in Obj.FindObjectsByType<MonoBehaviour>(FindObjectsInactive.Include))
            if (!(b is UniversalAdditionalCameraData) && !(b is Volume)) b.enabled = false;
        foreach (var r in Obj.FindObjectsByType<Renderer>(FindObjectsInactive.Include))
            r.enabled = false;
        var car = (GameObject)PrefabUtility.InstantiatePrefab(AssetDatabase.LoadAssetAtPath<GameObject>(Prefab));
        foreach (var b in car.GetComponentsInChildren<MonoBehaviour>(true))
            if (!(b is UniversalAdditionalCameraData)) b.enabled = false;
        foreach (var b in car.GetComponentsInChildren<Rigidbody>()) b.isKinematic = true;
        foreach (var cam in Obj.FindObjectsByType<Camera>(FindObjectsInactive.Include))
            cam.enabled = false;
        var capture = car.GetComponentsInChildren<CameraCapture>(true).Single();
        if (capture.captureWidth != 640 || capture.captureHeight != 480)
            throw new InvalidOperationException("Revisit front contract");
        JunctionMountedCameraCLI.ApplyActualOptics(capture);
        var road = new GameObject("Static road").AddComponent<RoadGenerator>();
        road.generateOnStart = false;
        road.roadMaterial = style.roadMaterial;
        road.whiteLaneMaterial = style.whiteLaneMaterial;
        road.yellowLaneMaterial = style.yellowLaneMaterial;
        road.dashLength = style.dashLength;
        road.gapLength = style.gapLength;
        road.GenerateTrackRoad(TrackLoader.LoadFromText(File.ReadAllText(track)));
        road.enabled = false;
        var origin = road.TrackPath.GetPointAtDistance(300) + Vector3.up*.797f;
        var heading = Quaternion.LookRotation(road.TrackPath.GetPointAtDistance(301) -
                                              road.TrackPath.GetPointAtDistance(299), Vector3.up);
        car.transform.SetPositionAndRotation(origin, heading);
        var visual = car.transform.Find("CarVisual");
        if (!visual || visual.GetComponentsInChildren<Renderer>().Length == 0)
            throw new InvalidOperationException("Missing car meshes");
        foreach (float z in new float[]{-62,-46,-29,-8,11,29,45,64})
            for (int lane = -1; lane <= 1; lane++)
            {
                // Include passing traffic in both flank fields of view.
                float longitudinal = (lane != 0 && z == -8) ? 1 + lane*.5f : z+lane*1.3f;
                var copy = Obj.Instantiate(visual, origin + heading*new Vector3(lane*3.6f, 0, longitudinal), visual.rotation);
                float bottom = copy.GetComponentsInChildren<Renderer>().Min(r => r.bounds.min.y);
                copy.position += Vector3.up*(origin.y-.797f-bottom);
            }
        Views[1] = capture.targetCamera;
        Buffers[0] = Texture(1280, 720);
        Buffers[1] = Texture(640, 480);
        for (int i = 0; i < Views.Length; i++)
        {
            if (i == 1) continue;
            var cam = new GameObject(Names[i]).AddComponent<Camera>();
            cam.CopyFrom(Views[1]);
            cam.enabled = false;
            var yaw = new float[]{0,0,75,-75,180};
            var x = new float[]{0,0,.9f,-.9f,0};
            cam.transform.SetPositionAndRotation(Views[1].transform.position + heading*new Vector3(x[i],0,i == 4 ? -1.8f : 0),
                                                  heading*Quaternion.Euler(0,yaw[i],0));
            cam.aspect = i == 0 ? 16f/9 : 4f/3;
            Views[i] = cam;
            if (i > 1)
            {
                Buffers[i] = Texture(320,240);
                Buffers[i+3] = Texture(640,480);
            }
        }
    }

    static void Draw(int view, int index)
    {
        var rt = Buffers[index];
        var camera = Views[view];
        camera.targetTexture = rt;
        camera.Render();
        camera.targetTexture = null;
        if (Readbacks[index].IsCreated)
        {
            Pending[view] = AsyncGPUReadback.RequestIntoNativeArray(ref Readbacks[index], rt, 0, TextureFormat.RGBA32);
            return;
        }
        // Fence one display pixel only. Sensor passes transfer their complete RGBA images.
        Pending[view] = view == 0
            ? AsyncGPUReadback.Request(rt, 0, 0, 1, 0, 1, 0, 1, TextureFormat.RGBA32)
            : AsyncGPUReadback.Request(rt, 0, TextureFormat.RGBA32);
    }

    static void Finish(int view, int index, bool sample)
    {
        var req = Pending[view];
        req.WaitForCompletion();
        var rt = Buffers[index];
        int expected = view == 0 ? 4 : rt.width*rt.height*4;
        if (req.hasError || !req.done || req.layerDataSize != expected)
            throw new InvalidOperationException("Missing or truncated readback");
        var pixels = Readbacks[index].IsCreated ? Readbacks[index] : req.GetData<byte>();
        if (pixels.Length != expected) throw new InvalidOperationException("Incorrect readback capacity");
        if (sample && view > 0)
            File.WriteAllBytes(Path.Combine(output, Names[view]+"-"+rt.width+".rgba"), pixels.ToArray());
    }

    // Exercise the production texture and codec calls on the same sensor readbacks.
    // Receipt and network handling remain outside the timed section.
    static int Encode(int view, int index)
    {
        var image = Pixels[index];
        image.LoadRawTextureData(Pending[view].GetData<byte>());
        image.Apply();
        byte[] jpeg = image.EncodeToJPG(JpegQuality);
        if (jpeg == null || jpeg.Length < 4)
            throw new InvalidOperationException("Missing encoded frame");
        return jpeg.Length;
    }

    static void OneSecond(int mode, int second)
    {
        int n = Math.Min(mode, 3);
        int extra = mode == 5 ? 3 : 0;
        long utc = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var rows = new double[60, 7];
        Timer.Restart();
        for (int tick = 0; tick < 60; tick++)
        {
            double due = tick*1000.0/60;
            int nap = (int)(due-Millis);
            if (nap > 0) Thread.Sleep(nap);
            while (Millis < due) Thread.Yield();
            int mask = 1;
            if (tick%5 == 0 || tick%5 == 2) mask |= 2; // 24 Hz average
            for (int j = 0; j < n; j++)
                if (tick%6 == (mode == 4 ? 0 : j*6/n)) mask |= 1<<(j+2);
            double start = Millis;
            long origin = native == null ? 0 : CameraWorker.Now();
            for (int i = 0; i < 5; i++) if ((mask & (1<<i)) != 0) Draw(i, i < 2 ? i : i+extra);
            double submitted = Millis;
            for (int i = 0; i < 5; i++) if ((mask & (1<<i)) != 0) Finish(i, i < 2 ? i : i+extra, false);
            double done = Millis;
            int bytes = 0;
            if (encode)
                for (int i = 1; i < 5; i++)
                    if ((mask & (1<<i)) != 0) bytes += Encode(i, i == 1 ? 1 : i+extra);
            if (native != null)
            {
                int sequence = ((seconds+1)*trial + second + 1)*60 + tick;
                for (int i = 1; i < 5; ++i)
                {
                    if ((mask & (1<<i)) == 0) continue;
                    int index = i == 1 ? 1 : i+extra;
                    int width = Buffers[index].width;
                    var scratch = Staging[width == 640 ? 1 : 0];
                    Readbacks[index].CopyTo(scratch);
                    native.Submit(i-1, sequence, origin, scratch, width);
                }
            }
            // For native trials this is handoff time. JPEG sizes are in packets.bin.
            rows[tick,5] = mask != 1 && (encode || native != null) ? Millis-done : 0;
            rows[tick,6] = bytes;
            rows[tick,0] = mask;
            rows[tick,1] = start-due;
            rows[tick,2] = submitted-start;
            rows[tick,3] = done-submitted;
            rows[tick,4] = done-start;
        }
        if (second < 0) return;
        for (int tick = 0; tick < 60; tick++)
            log.WriteLine(string.Format(CultureInfo.InvariantCulture,
                "{0},{1},{2},{3},{4},{5},{6:F6},{7:F6},{8:F6},{9:F6},{10:F6},{11}",
                trial, mode, second, utc, tick, rows[tick,0], rows[tick,1], rows[tick,2], rows[tick,3], rows[tick,4],
                rows[tick,5], rows[tick,6]));
        log.Flush();
    }

    static void Exit(int status)
    {
        EditorApplication.update -= Advance;
        log?.Dispose();
        try { CloseWorker(); }
        catch (Exception e) { UnityEngine.Debug.LogException(e); status = 1; }
        if (Readbacks[1].IsCreated) AsyncGPUReadback.WaitAllRequests();
        for (int i = 1; i < Readbacks.Length; i++)
            if (Readbacks[i].IsCreated) Readbacks[i].Dispose();
        foreach (var image in Pixels) if (image != null) Obj.DestroyImmediate(image);
        foreach (var rt in Buffers) if (rt != null) rt.Release();
        ShaderUtil.allowAsyncCompilation = asyncCompilation;
        QualitySettings.SetQualityLevel(quality, true);
        EditorApplication.Exit(status);
    }

    const string Queued = "SurroundBudgetCLI.Pending";
    static double ready;
    static int block;

    static void RequireEditMode()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode || Application.isPlaying ||
            File.Exists("Assets/Scripts/Editor/AutoPlayScene.cs"))
            throw new InvalidOperationException("Exclude AutoPlayScene from a private editor copy first");
    }

    public static void Measure()
    {
        RequireEditMode();
        if (!Application.isBatchMode || Application.isPlaying || !SystemInfo.supportsAsyncGPUReadback)
            throw new InvalidOperationException("Requires a private graphics batch editor");
        SessionState.SetBool(Queued, true);
        Schedule();
    }

    // Initial import can reload assemblies. Wait for the editor to settle
    // before the first measurement, never restart a partially acquired run.
    [InitializeOnLoadMethod]
    static void Schedule()
    {
        if (!Application.isBatchMode || !SessionState.GetBool(Queued, false)) return;
        ready = EditorApplication.timeSinceStartup+3;
        EditorApplication.update -= Begin;
        EditorApplication.update += Begin;
    }

    static void Begin()
    {
        if (EditorApplication.isCompiling || EditorApplication.isUpdating ||
            EditorApplication.timeSinceStartup < ready) return;
        EditorApplication.update -= Begin;
        SessionState.SetBool(Queued, false);
        quality = QualitySettings.GetQualityLevel();
        asyncCompilation = ShaderUtil.allowAsyncCompilation;
        try
        {
            RequireEditMode();
            output = Preview.Arg("-budgetOutput");
            seconds = int.Parse(Preview.Arg("-budgetSeconds"));
            if (Directory.Exists(output) || seconds < 1 || seconds > 10)
                throw new ArgumentException("Use a new output and 1–10 seconds per arm");
            Directory.CreateDirectory(output);
            ShaderUtil.allowAsyncCompilation = false;
            string track = Preview.Arg("-budgetTrack");
            encode = Environment.GetCommandLineArgs().Contains("-budgetEncode");
            kind = encode ? "jpeg-85" : "render-only";
            if (Environment.GetCommandLineArgs().Contains("-budgetNative"))
            {
                kind = Preview.Arg("-budgetNative");
                if (encode || (kind != "native-sync" && kind != "native-worker"))
                    throw new ArgumentException("Conflicting or invalid codec");
                packets = new FileStream(Path.Combine(output,"packets.bin"), FileMode.CreateNew,
                                         FileAccess.Write, FileShare.Read, 1);
                try { native = new CameraWorker(packets, kind == "native-worker"); }
                catch { packets.Dispose(); throw; }
            }
            Setup(track);
            for (int i = 0; i < Buffers.Length; i++)
            {
                int view = i > 4 ? i-3 : i;
                if (native != null && view > 0)
                    Readbacks[i] = new NativeArray<byte>(Buffers[i].width*Buffers[i].height*4,
                        Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
                Draw(view, i);
                Finish(view, i, true);
                if (encode && view > 0)
                {
                    Pixels[i] = new Texture2D(Buffers[i].width, Buffers[i].height, TextureFormat.RGBA32, false);
                    Encode(view, i);
                }
            }
            File.WriteAllLines(Path.Combine(output, "rig.txt"), new[] {Application.unityVersion,
                SystemInfo.graphicsDeviceName, SystemInfo.graphicsDeviceType.ToString(),
                QualitySettings.GetQualityLevel().ToString(), RoadJunctionSurface.Sha256(File.ReadAllBytes(track)),
                Views[1].fieldOfView.ToString(CultureInfo.InvariantCulture)});
            log = new StreamWriter(new FileStream(Path.Combine(output, "ticks.csv"), FileMode.CreateNew));
            log.WriteLine("trial,mode,second,utc_ms,tick,mask,start_late_ms,submit_ms,wait_ms,work_ms,encode_ms,jpeg_bytes");
            trial = 0;
            block = -1;
            if (Environment.GetCommandLineArgs().Contains("-budgetObserver"))
            {
                if (native == null) throw new ArgumentException("Observer requires a native worker");
                // Reclaim setup-only assets before the observer and model coexist with the rig.
                EditorUtility.UnloadUnusedAssetsImmediate();
                GC.Collect();
                startupToken = Preview.Arg("-budgetObserver");
                startupDeadline = EditorApplication.timeSinceStartup + 45;
                var request = Path.Combine(output, "prime-request.txt");
                File.WriteAllText(request + ".tmp", startupToken);
                File.Move(request + ".tmp", request);
            }
            EditorApplication.update += Advance;
        }
        catch (Exception e) { UnityEngine.Debug.LogException(e); Exit(1); }
    }

    static void Advance()
    {
        try
        {
            RequireEditMode();
            if (startupToken != null)
            {
                if (EditorApplication.timeSinceStartup >= startupDeadline)
                    throw new TimeoutException("Observer readiness timed out before the first exposure");
                var receipt = Path.Combine(output, "prime-ready.txt");
                if (!File.Exists(receipt)) return;
                if (File.ReadAllText(receipt) != startupToken)
                    throw new InvalidOperationException("Unexpected observer readiness receipt");
                startupToken = null;
            }
            // Return to Unity between blocks so completed requests can be
            // retired. Never retain the entire run in one editor frame.
            OneSecond(Sequence[trial], block);
            if (++block < seconds) return;
            UnityEngine.Debug.Log("Completed trial "+trial+" mode "+Sequence[trial]);
            block = -1;
            if (++trial == Sequence.Length)
            {
                CloseWorker();
                File.WriteAllText(Path.Combine(output,"finished.txt"), kind);
                Exit(0);
            }
        }
        catch (Exception e) { UnityEngine.Debug.LogException(e); Exit(1); }
    }
}
