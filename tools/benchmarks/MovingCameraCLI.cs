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
    static bool transfer, rangeMode, rangeHighway, pairs;
    static StreamWriter stations, bodies;
    static bool paired, passing, reacquire;
    static StreamWriter motion;
    static bool alternate, isolated, scaled, balanced, follow, trio;
    static bool slowing, replacement;
    static Texture2D flankPixels;
    static RenderTexture flankTarget;
    const float BalancedAngle = 86f;
    // Same footprint as training.surround_sensor.Body and height as LeadVehicle.
    static readonly Vector3 Sedan = new Vector3(1.80f, 1.50f, 4.43f);
    const float SideAngle = 92f, SideFov = 112f;
    static Vector3 centerOffset, dimensions;
    static Texture2D largePixels;
    static RenderTexture largeTarget;
    static Quaternion body;

    static Quaternion Heading(float s) => Quaternion.LookRotation(
        road.GetPointAtDistance(s+1) - road.GetPointAtDistance(s-1), Vector3.up);

    static Bounds Measure(Transform car)
    {
        var pieces = car.GetComponentsInChildren<Renderer>();
        var bounds = pieces[0].bounds;
        foreach (var part in pieces) bounds.Encapsulate(part.bounds);
        return bounds;
    }

    // The detached CarVisual loses the parent scale. Measure in road axes
    // before applying a new parent scale, including any prefab rotation.
    static void SizeTraffic()
    {
        using var log = new StreamWriter(Path.Combine(output, "dimensions.csv"));
        log.WriteLine("instance,old_length,old_width,old_height,length,width,height");
        for (int i = 0; i < Cars.Length; i++)
        {
            var root = new GameObject("Measured traffic").transform;
            var visual = Cars[i];
            visual.SetParent(root, false);
            visual.SetLocalPositionAndRotation(Vector3.zero, body);
            var bounds = Measure(root);
            var b = bounds.size;
            if (Mathf.Min(b.x,b.y,b.z) <= 0) throw new InvalidOperationException("Empty car mesh");
            visual.localPosition = -bounds.center;
            root.localScale = new Vector3(Sedan.x/b.x, Sedan.y/b.y, Sedan.z/b.z);
            var actual = Measure(root);
            var d = actual.size;
            if ((d-Sedan).magnitude > .001f || actual.center.magnitude > .001f)
                throw new InvalidOperationException("Incorrect traffic scale or center");
            log.WriteLine(FormattableString.Invariant($"{i+3},{b.z:R},{b.x:R},{b.y:R},{d.z:R},{d.x:R},{d.y:R}"));
            Cars[i] = root;
        }
        body = Quaternion.identity;
        bottom = Sedan.y/2;
    }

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
        if (scaled) SizeTraffic();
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

    // Static calibration is public. Actor geometry is available only to sensor
    // synthesis and evaluation, never to camera or radar tracking.
    static void PreparePair()
    {
        largeTarget = new RenderTexture(640,480,24,RenderTextureFormat.ARGB32) {antiAliasing = 1};
        if (!largeTarget.Create()) throw new InvalidOperationException("Rear target unavailable");
        largePixels = new Texture2D(640,480,TextureFormat.RGB24,false);
        Directory.CreateDirectory(Path.Combine(output,"rear640","rgb"));
        Directory.CreateDirectory(Path.Combine(output,"rear640","labels"));
        using (var f = new StreamWriter(Path.Combine(output,"rig.csv")))
        {
            f.WriteLine("view,forward_m,right_m,height_m,yaw_deg,vertical_deg,aspect");
            for (int i=1; i<=4; i++)
            {
                var p = Offset[i];
                var axis = Local[i] * Vector3.forward;
                float yaw = Mathf.Rad2Deg*Mathf.Atan2(axis.x,axis.z);
                if (Mathf.Abs(axis.y) > .001f || Vector3.Dot(Local[i]*Vector3.up,Vector3.up) < .9999f)
                    throw new InvalidOperationException("Pinhole fixture requires a level camera");
                f.WriteLine(FormattableString.Invariant(
                    $"{Names[i]},{p.z:R},{p.x:R},{p.y+.797f:R},{yaw:R},{views[i].fieldOfView:R},{views[i].aspect:R}"));
            }
        }
        if (reacquire)
        {
            Directory.CreateDirectory(Path.Combine(output, "wide", "rgb"));
            Directory.CreateDirectory(Path.Combine(output, "wide", "labels"));
            Directory.CreateDirectory(Path.Combine(output, "solo", "labels"));
            motion = new StreamWriter(new FileStream(Path.Combine(output,"motion.csv"), FileMode.CreateNew));
            motion.WriteLine("episode,tick,yaw_deg");
        }
        if (scaled)
        {
            flankTarget = new RenderTexture(480,240,24,RenderTextureFormat.ARGB32) {antiAliasing = 1};
            if (!flankTarget.Create()) throw new InvalidOperationException("Flank target unavailable");
            flankPixels = new Texture2D(480,240,TextureFormat.RGB24,false);
            Directory.CreateDirectory(Path.Combine(output, "balanced", "rgb"));
            Directory.CreateDirectory(Path.Combine(output, "balanced", "labels"));
            File.WriteAllText(Path.Combine(output,"balanced","rig.csv"),
                FormattableString.Invariant($"yaw_abs_deg,vertical_deg,width,height\n{BalancedAngle:R},{SideFov:R},{flankTarget.width},{flankTarget.height}\n"));
        }
        if (!passing) return;
        // Measure the same visual geometry at zero heading in the flat road frame.
        Cars[0].SetPositionAndRotation(Vector3.up*bottom, body);
        var bounds = Measure(Cars[0]);
        centerOffset = bounds.center;
        dimensions = bounds.size;
        bodies = new StreamWriter(new FileStream(Path.Combine(output,"bodies.csv"), FileMode.CreateNew));
        bodies.WriteLine("episode,tick,instance,forward_m,right_m,length_m,width_m" + (scaled ? ",yaw_deg" : ""));
    }

    static void PassingLayout(int family, float t, float side, Action<int,float,float,float> actor)
    {
        // One approach, two opposite passes, then a faster rear car hidden by a lead.
        // Road heading and ego speed are constant for the planar radar experiment.
        if (family == 0)
        {
            actor(0, -45+8.2f*t, side, 0);
            actor(1, -67+2.4f*t, -side, 0);
            actor(2, -55+2*t, 0, 0);
            actor(3, 36-1.2f*t, 0, 0);
            actor(4, 23+1.1f*t, -side, 0);
        }
        else if (family == 1)
        {
            actor(0, -39+6.1f*t, -side, 0);
            actor(1, 26-5.2f*t, side, 0);
            actor(2, -62+1.4f*t, side, 0);
            actor(3, 19+.5f*t, 0, 0);
            actor(4, -46+1.8f*t, 0, 0);
        }
        else
        {
            actor(0, -51+7*t, side, 0);
            actor(1, -69+7.5f*t, side, 0);
            actor(2, -54+1.1f*t, -side, 0);
            actor(3, 44-2*t, 0, 0);
            actor(4, 34-1.4f*t, -side, 0);
        }
    }

    // Integral of a linear speed change. Both endpoints are continuous.
    static float SpeedShift(float elapsed, float duration, float delta)
    {
        float t = Mathf.Max(0, elapsed);
        return delta*(t < duration ? t*t/(2*duration) : t-duration/2);
    }

    // All cars are clones with the same mesh and paint. A narrow row of
    // two passing cars tests occlusion and a laterally moving blocker.
    static void ReacquisitionLayout(int family, float t, float side, float speed,
                                    Action<int,float,float,float> actor)
    {
        // Independent review: mirror the pass, change closing speed, vary
        // spacing during the maneuver and shift the lead's lane entry.
        if (follow) side = -side;
        if (trio && family == 0)
        {
            // Three parallel approaches reverse the entire longitudinal order.
            // The center-lane car stays behind ego even at the final exposure.
            actor(0, -61+8.4f*t, side, 0);
            actor(1, -48+5.5f*t, -side, 0);
            actor(2, -30+1.7f*t, 0, 0);
            return;
        }
        if (family == 0) { PassingLayout(0, t, side, actor); return; }
        float approach = family == 1 ? 7.1f : 6.6f;
        float x = (family == 1 ? -60 : -52) + approach*t;
        float u = Mathf.Clamp01((t - (family == 1 ? .6f : 1.2f))/3.6f);
        float gap = family == 1 ? 5.5f : 7f;
        float drift = 0;
        if (follow)
        {
            approach = family == 1 ? 6.8f : 7.3f;
            x = (family == 1 ? -57 : -55) + approach*t;
            drift = family == 1 ? .05f : -.06f;
            gap = (family == 1 ? 6f : 7.7f) + drift*t;
            u = Mathf.Clamp01((t - (family == 1 ? .9f : 1.0f))/3.6f);
        }
        float y = side*Mathf.SmoothStep(0, 1, u);
        float turn = Mathf.Atan2(side*6*u*(1-u)/3.6f, speed+approach+drift)*Mathf.Rad2Deg;
        if (replacement)
        {
            // The original follower moves behind ego and stays in the scene.
            // Its identical trailing neighbor takes the vacated position.
            float leave = Mathf.Clamp01((t-3.3f)/3f);
            float speedDelta = -6.4f*Mathf.Clamp01((t-4.45f)/2.15f);
            float yaw = Mathf.Atan2(-side*6*leave*(1-leave)/3f,
                                    speed+approach+speedDelta)*Mathf.Rad2Deg;
            actor(0, x+SpeedShift(t-4.45f, 2.15f, -6.4f),
                  side*(1-Mathf.SmoothStep(0, 1, leave)), yaw);
            actor(1, x+gap, y, turn);
            actor(2, x-5.65f+SpeedShift(t-5.9f, 1.5f, -1.65f), side, 0);
            return;
        }
        float adjustment = slowing ? SpeedShift(t-3.3f, 1.5f, -1.65f) : 0;
        actor(0, x+adjustment, side, 0);
        actor(1, x+gap, y, turn);
        if (trio)
        {
            // Keep the lead and hidden follower on the paired paths. The
            // third clone is overtaken on one bend and overtakes on the other.
            if (family == 1) actor(2, -38+3.6f*t, -side, 0);
            else
            {
                float v = Mathf.Clamp01((t-.5f)/3.6f);
                float yaw = Mathf.Atan2(-side*6*v*(1-v)/3.6f, speed+10.1f)*Mathf.Rad2Deg;
                actor(2, -66+10.1f*t, -side*Mathf.SmoothStep(0, 1, v), yaw);
            }
            return;
        }
        actor(2, 29-5.8f*t, -side, 0);
        actor(3, 31-.5f*t, 0, 0);
        actor(4, -65+t, -side, 0);
    }

    // Separate distance fixtures for training and final review. The estimator receives
    // only RGB. Signed road-station offsets are written to evaluator-only metadata.
    static void RangeScene(float t, int family, bool train)
    {
        float speed = train ? 10 : rangeHighway ? 12 : 11;
        float start = train ? new float[]{247, 527, 945, 792}[family]
                    : rangeHighway ? new float[]{495, 885, 1720, 1440}[family]
                    : new float[]{368, 660, 986, 208}[family];
        if (pairs) start = new float[]{131, 761, 1002, 436}[family];
        if (passing) start = rangeHighway ? 142 : 258;
        if (reacquire && family != 0)
            start = rangeHighway ? (family == 1 ? 1480 : 495) : (family == 1 ? 1050 : 943);
        float s = start + speed*t;
        var q = Heading(s);
        ego.SetPositionAndRotation(road.GetPointAtDistance(s) + q *
            new Vector3(passing ? 0 : .26f * Mathf.Sin(.7f*t + family), .797f, 0), q);
        for (int i = 2; i <= 4; i++)
            views[i].transform.SetPositionAndRotation(ego.position + q * Offset[i], q * Local[i]);
        for (int i=0; i<Cars.Length; i++)
            Cars[i].gameObject.SetActive(family != 3 && (!trio || i < 3));
        if (reacquire && tick%6 == 0 && stations != null)
            motion.WriteLine(FormattableString.Invariant($"{episode},{tick},{q.eulerAngles.y:R}"));
        if (family == 3) return;
        float side = rangeHighway ? -3.6f : 3.6f;
        void Actor(int i, float delta, float lateral, float yaw = 0)
        {
            if (s+delta < 2 || s+delta >= road.TotalLength-2) throw new ArgumentOutOfRangeException();
            Pose(i, s+delta, lateral, yaw);
            if (passing && tick%6 == 0 && stations != null)
            {
                var offset = reacquire ? Heading(s+delta) * Quaternion.Euler(0,yaw,0) * centerOffset : Vector3.zero;
                var center = Quaternion.Inverse(q) * (Cars[i].position - ego.position + offset);
                if (!reacquire) center += centerOffset;
                if (!reacquire && (Quaternion.Angle(q, Heading(s+delta)) > .1f || Mathf.Abs(center.z-delta-centerOffset.z) > .02f))
                    throw new InvalidOperationException("Radar experiment requires a straight road");
                var row = FormattableString.Invariant(
                    $"{episode},{tick},{i+3},{center.z:R},{center.x:R},{dimensions.z:R},{dimensions.x:R}");
                if (scaled)
                {
                    float angle = Vector3.SignedAngle(q * Vector3.forward, Cars[i].forward, Vector3.up);
                    row += FormattableString.Invariant($",{angle:R}");
                }
                bodies.WriteLine(row);
            }
            stations?.WriteLine(FormattableString.Invariant(
                $"{episode},{tick},{i+3},{delta:R},{lateral:R}"));
        }
        if (reacquire) { ReacquisitionLayout(family, t, family == 2 ? -side : side, speed, Actor); return; }
        if (passing) { PassingLayout(family, t, side, Actor); return; }
        // Same-lane queues on either side of ego often touch in image space.
        // Vary the apparent seam orientation, road curvature, order and spacing.
        if (pairs)
        {
            float phase = .43f*t + family;
            float left = 27 + 8*Mathf.Cos(phase);
            float right = 32 + 9*Mathf.Sin(phase);
            Actor(0, left, -side);
            Actor(1, left + 16 + 6*Mathf.Sin(phase), -side);
            Actor(2, right, side);
            Actor(3, right + 21 + 7*Mathf.Cos(phase), side);
            Actor(4, -44 - 12*Mathf.Cos(phase), 0);
            return;
        }
        if (train)
        {
            if (family == 0)
            {
                Actor(0, 18+7*Mathf.Sin(.56f*t), 0);
                Actor(1, 51+1.1f*t, 0);
                Actor(2, 74-2.8f*t, side);
                Actor(3, -48+2.8f*t, -side);
                Actor(4, -65+3.0f*t, 0);
            }
            else if (family == 1)
            {
                Actor(0, 23+1.9f*t, -side);
                Actor(1, 67-.8f*t, -side);
                Actor(2, 68-2*t, 0);
                Actor(3, -58+3.1f*t, 0);
                Actor(4, -30+4.2f*t, side);
            }
            else
            {
                Actor(0, 17+3*Mathf.Sin(.72f*t), 0);
                Actor(1, 80-2*t, side);
                Actor(2, 60-2.4f*t, -side);
                Actor(3, -46+2.6f*t, 0);
                Actor(4, -55+2.4f*t, -side);
            }
            return;
        }
        if (family == 0)
        {
            Actor(0, 49+1.35f*t, 0);
            Actor(1, -31+5.5f*t, side);
            Actor(2, 70-1.8f*t, side);
            Actor(3, -53+2.6f*t, 0);
            Actor(4, 14-2.5f*t, -side);
        }
        else if (family == 1)
        {
            // Near lead moves aside. The distant car can be partially visible first.
            float u = Mathf.Clamp01((t-3)/5);
            Actor(0, 21-.75f*t, side*Mathf.SmoothStep(0,1,u),
                  Mathf.Atan2(side*6*u*(1-u)/5,speed-.75f)*Mathf.Rad2Deg);
            Actor(1, 57-.6f*t, 0);
            Actor(2, 62-1.8f*t, -side);
            Actor(3, -63+3.7f*t, side);
            Actor(4, -42+2*t, 0);
        }
        else
        {
            Actor(0, 13+.45f*t, 0);
            Actor(1, 59+1.2f*t, side);
            Actor(2, 73-3.4f*t, -side);
            Actor(3, -52+1.6f*t, 0);
            Actor(4, -46+5*t, -side);
        }
    }

    static void Move()
    {
        float time = tick / 60f;
        bool train = episode < 4;
        int family = episode % 4;
        if (rangeMode) { RangeScene(time, family, train); return; }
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

    static void Render(int i, bool label, bool warm, bool large=false)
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
        var image = balanced ? flankPixels : large ? largePixels : Pixels[i];
        image.ReadPixels(new Rect(0, 0, target.width, target.height), 0, 0, false);
        image.Apply(false);
        RenderTexture.active = old;
        var root = balanced ? Path.Combine(output,"balanced") : isolated ? Path.Combine(output,"solo") : alternate ? Path.Combine(output,"wide")
                   : large ? Path.Combine(output,"rear640") : output;
        string path = Path.Combine(root, label ? "labels" : "rgb",
            $"{episode}-{tick:D4}-{Names[i]}" + (label ? ".png" : ".jpg"));
        byte[] b = label ? image.EncodeToPNG() : image.EncodeToJPG(85);
        using (var f = new FileStream(path, FileMode.CreateNew)) f.Write(b, 0, b.Length);
    }

    static void Pass(bool label, bool warm)
    {
        for (int j=0; j<visible.Length; j++) visible[j].sharedMaterials = (label ? labels : rgb)[j];
        for (int i=1; i<=4; i++) if (warm || Due(i)) Render(i, label, warm);
        if (reacquire)
        {
            for (int i=2; i<=3; i++)
            {
                if (!warm && !Due(i)) continue;
                var cam = views[i];
                var rotation = cam.transform.rotation;
                float vertical = cam.fieldOfView;
                float aspect = cam.aspect;
                var original = cam.targetTexture;
                try
                {
                    alternate = true;
                    cam.transform.rotation = ego.rotation * Quaternion.Euler(0, i == 2 ? SideAngle : -SideAngle, 0);
                    cam.fieldOfView = SideFov;
                    Render(i, label, warm);
                    if (scaled)
                    {
                        balanced = true;
                        cam.targetTexture = flankTarget;
                        cam.aspect = (float)flankTarget.width/flankTarget.height;
                        cam.transform.rotation = ego.rotation * Quaternion.Euler(0, i == 2 ? BalancedAngle : -BalancedAngle, 0);
                        Render(i, label, warm);
                    }
                }
                finally
                {
                    if (scaled)
                    {
                        cam.targetTexture = original;
                        cam.aspect = aspect;
                        balanced = false;
                    }
                    cam.transform.rotation = rotation;
                    cam.fieldOfView = vertical;
                    alternate = false;
                }
            }
        }
        if (paired && (warm || Due(4)))
        {
            var small = views[4].targetTexture;
            try
            {
                views[4].targetTexture = largeTarget;
                Render(4, label, warm, true);
                if (reacquire && label && !warm && episode != 7)
                {
                    // Same exposure without the other cars. Score occlusion
                    // from visible pixels, never from a detector failure.
                    try
                    {
                        isolated = true;
                        for (int k=1; k<Cars.Length; k++) Cars[k].gameObject.SetActive(false);
                        Render(4, true, false, true);
                    }
                    finally
                    {
                        for (int k=1; k<Cars.Length; k++) Cars[k].gameObject.SetActive(!trio || k < 3);
                        isolated = false;
                    }
                }
            }
            finally { views[4].targetTexture = small; }
        }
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
            stations?.Dispose();
            bodies?.Dispose();
            motion?.Dispose();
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
        slowing = mode == "slowing-exit" || mode == "slowing-highway";
        replacement = mode == "replacement-exit" || mode == "replacement-highway";
        trio = slowing || replacement || mode == "trio-exit" || mode == "trio-highway";
        follow = trio || mode == "follow-exit" || mode == "follow-highway";
        scaled = follow || mode == "scaled-exit" || mode == "scaled-highway";
        reacquire = scaled || mode == "rejoin-exit" || mode == "rejoin-highway";
        passing = reacquire || mode == "pass-exit" || mode == "pass-highway";
        paired = passing || mode == "rear-exit" || mode == "rear-highway";
        rangeHighway = mode == "range-highway" || (paired && mode.EndsWith("-highway"));
        pairs = mode == "range-pairs";
        rangeMode = paired || rangeHighway || pairs || mode == "range-train" || mode == "range-exit";
        if (rangeMode && !rangeHighway && Path.GetFileName(Preview.Arg("-budgetTrack")) != "o4_heavy_exit.yml")
            throw new ArgumentException("Expected exit development map");
        if ((transfer || rangeHighway) && Path.GetFileName(Preview.Arg("-budgetTrack")) != "highway_3lane.yml")
            throw new ArgumentException("Use the independent development map");
        if (!transfer && !rangeMode && mode != "smoke" && mode != "development") throw new ArgumentException(mode);
        episode = (pairs || mode == "development" || mode == "range-train") ? 0 : 4;
        last = mode == "smoke" ? 4 : (pairs || mode == "range-train") ? 3 : 7;
        duration = mode == "smoke" ? 1 : 12;
        Directory.CreateDirectory(Path.Combine(output, "rgb"));
        Directory.CreateDirectory(Path.Combine(output, "labels"));
        if (slowing || replacement)
            File.WriteAllText(Path.Combine(output,"follower-case.txt"), mode);
        File.WriteAllText(Path.Combine(output,"map.sha256"),
            RoadJunctionSurface.Sha256(File.ReadAllBytes(Preview.Arg("-budgetTrack"))));
        ShaderUtil.allowAsyncCompilation = false;
        QualitySettings.SetQualityLevel(0, true);
        Rig();
        if (paired) PreparePair();
        if (reacquire)
            File.WriteAllText(Path.Combine(output,"wide","rig.csv"),
                FormattableString.Invariant($"yaw_abs_deg,vertical_deg\n{SideAngle:R},{SideFov:R}\n"));
        Move();

        if (rangeMode)
        {
            stations = new StreamWriter(new FileStream(Path.Combine(output, "stations.csv"), FileMode.CreateNew));
            stations.WriteLine("episode,tick,instance,delta_s_m,lateral_m");
        }
        EditorApplication.update += Next;
    }
}
