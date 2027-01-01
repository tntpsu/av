// Compiled into the standalone lab only. There is no bridge, control channel or vehicle.
using System;
using System.Globalization;
using System.IO;
using System.Threading;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Rendering;

public sealed class StandaloneCameraProbe : MonoBehaviour
{
    public Camera display, front;
    public Vector3[] positions;
    public Quaternion[] rotations;
    public string trackHash;
    public int meshCount;

    readonly Camera[] cameras = new Camera[5];
    readonly NativeArray<byte>[] slots = new NativeArray<byte>[5];
    readonly AsyncGPUReadbackRequest[] reads = new AsyncGPUReadbackRequest[5];
    readonly byte[][] staging = new byte[2][];
    readonly string[] names = { "display", "front", "right", "left", "rear" };
    StreamWriter ticks;
    FileStream packets;
    CameraWorker worker;
    string dir, token;
    long deadline, epoch;
    int count, frames, tick;
    bool ending;

    static string Arg(string key)
    {
        string[] args = Environment.GetCommandLineArgs();
        int i = Array.IndexOf(args, key);
        if (i < 0 || i+1 >= args.Length || i != Array.LastIndexOf(args, key))
            throw new ArgumentException(key);
        return args[i+1];
    }
    string FileAt(string name) => Path.Combine(dir, name);
    static long Now() => CameraWorker.Now();

    void Setup()
    {
        string mode = Arg("-labArm");
        int seconds = int.Parse(Arg("-labDuration"));
        dir = Arg("-budgetOutput");
        token = Arg("-budgetObserver");
        if (!Application.isBatchMode || !SystemInfo.supportsAsyncGPUReadback
            || (mode != "front" && mode != "staggered") || seconds < 2 || seconds > 180
            || Directory.Exists(dir) || token.Length != 32)
            throw new ArgumentException("Invalid lab configuration");
        Directory.CreateDirectory(dir);
        QualitySettings.SetQualityLevel(0, true);
        QualitySettings.vSyncCount = 0;
        Application.targetFrameRate = -1;
        frames = seconds*60;
        count = mode == "front" ? 2 : 5;
        cameras[0] = display;
        cameras[1] = front;
        staging[0] = new byte[640*480*4];
        if (count > 2) staging[1] = new byte[320*240*4];
        for (int i = 0; i < count; i++)
        {
            if (i > 1)
            {
                var cam = new GameObject(names[i]).AddComponent<Camera>();
                cam.CopyFrom(front);
                cam.enabled = false;
                cam.transform.SetPositionAndRotation(positions[i-2], rotations[i-2]);
                cameras[i] = cam;
            }
            int w = i == 0 ? 1280 : i == 1 ? 640 : 320;
            int h = i == 0 ? 720 : w*3/4;
            var rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32) { antiAliasing = 1 };
            if (!rt.Create()) throw new InvalidOperationException("No render texture");
            cameras[i].aspect = (float)w / h;
            cameras[i].targetTexture = rt;
            if (i > 0) slots[i] = new NativeArray<byte>(w*h*4, Allocator.Persistent,
                                                         NativeArrayOptions.UninitializedMemory);
        }
        int actual = FindObjectsByType<Camera>(FindObjectsInactive.Include, FindObjectsSortMode.None).Length;
        if (actual != count || meshCount != FindObjectsByType<MeshRenderer>(FindObjectsSortMode.None).Length)
            throw new InvalidOperationException("Wrong scene or cameras");
        File.WriteAllLines(FileAt("rig.txt"), new[] { Application.unityVersion,
            SystemInfo.graphicsDeviceName, SystemInfo.graphicsDeviceType.ToString(),
            QualitySettings.GetQualityLevel().ToString(), trackHash,
            front.fieldOfView.ToString(CultureInfo.InvariantCulture), meshCount.ToString(),
            mode, actual.ToString(), seconds.ToString() });
        packets = new FileStream(FileAt("packets.bin"), FileMode.CreateNew, FileAccess.Write, FileShare.Read, 1);
        worker = new CameraWorker(packets, true);
        ticks = new StreamWriter(new FileStream(FileAt("ticks.csv"), FileMode.CreateNew));
        ticks.WriteLine("tick,mask,utc_ms,origin_ns,work_ns");
        for (int i = 0; i < count; i++)
        {
            Draw(i);
            Finish(i);
            if (i != 0) File.WriteAllBytes(FileAt(names[i]+"-"+cameras[i].targetTexture.width+".rgba"),
                                           slots[i].ToArray());
        }
        deadline = Now()+45000000000L;
        File.WriteAllText(FileAt("request.tmp"), token);
        File.Move(FileAt("request.tmp"), FileAt("prime-request.txt"));
    }

    void Draw(int i)
    {
        var cam = cameras[i];
        cam.Render();
        var rt = cam.targetTexture;
        reads[i] = i == 0
            ? AsyncGPUReadback.Request(rt, 0, 0, 1, 0, 1, 0, 1, TextureFormat.RGBA32)
            : AsyncGPUReadback.RequestIntoNativeArray(ref slots[i], rt, 0, TextureFormat.RGBA32);
    }

    void Finish(int i)
    {
        var req = reads[i];
        req.WaitForCompletion();
        if (!req.done || req.hasError || req.layerDataSize != (i == 0 ? 4 : slots[i].Length))
            throw new InvalidOperationException("Bad readback");
    }

    void Frame()
    {
        long due = epoch + tick*1000000000L/60;
        long delay = due - Now();
        if (delay > 1000000) Thread.Sleep((int)(delay/1000000));
        while (Now() < due) Thread.Yield();
        int mask = 1;
        if (tick%5 == 0 || tick%5 == 2) mask |= 2;
        if (count == 5 && tick%2 == 0) mask |= 4 << ((tick%6)/2);
        long utc = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        long start = Now();
        for (int i = 0; i < count; i++) if ((mask & (1<<i)) != 0) Draw(i);
        for (int i = 0; i < count; i++) if ((mask & (1<<i)) != 0) Finish(i);
        for (int i = 1; i < count; i++)
        {
            if ((mask & (1<<i)) == 0) continue;
            var bytes = staging[i == 1 ? 0 : 1];
            slots[i].CopyTo(bytes);
            worker.Submit(i-1, tick, start, bytes, cameras[i].targetTexture.width);
        }
        long work = Now()-start;
        ticks.WriteLine($"{tick},{mask},{utc},{start},{work}");
        if (++tick % 60 == 0) ticks.Flush();
        if (tick == frames) Exit(0);
    }

    void Start()
    {
        try { Setup(); }
        catch (Exception e) { Debug.LogException(e); Exit(1); }
    }

    void Update()
    {
        if (ending) return;
        try
        {
            if (epoch == 0)
            {
                if (Now() >= deadline) throw new TimeoutException("Observer readiness");
                if (!File.Exists(FileAt("prime-ready.txt"))) { Thread.Sleep(10); return; }
                if (File.ReadAllText(FileAt("prime-ready.txt")) != token)
                    throw new InvalidOperationException("Wrong observer");
                epoch = Now();
            }
            Frame();
        }
        catch (Exception e) { Debug.LogException(e); Exit(1); }
    }

    void Exit(int code)
    {
        ending = true;
        try
        {
            worker?.Dispose();
            if (worker != null) File.WriteAllText(FileAt("worker-counts.csv"), string.Join(",", worker.Counts));
        }
        catch (Exception e) { Debug.LogException(e); code = 1; }
        finally
        {
            ticks?.Dispose();
            packets?.Dispose();
            AsyncGPUReadback.WaitAllRequests();
            for (int i = 0; i < count; i++)
            {
                if (slots[i].IsCreated) slots[i].Dispose();
                if (cameras[i] != null && cameras[i].targetTexture != null)
                    cameras[i].targetTexture.Release();
            }
            if (code == 0) File.WriteAllText(FileAt("finished.txt"), "standalone-lab");
            Application.Quit(code);
        }
    }
}
