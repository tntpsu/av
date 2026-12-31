using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Lead vehicle actor for Step 5 ACC scenarios.
///
/// Instantiated at runtime by the scene initialisation code (see GroundTruthReporter
/// or the scene manager) when track YAML includes a lead_vehicle block with enabled=true.
///
/// Architecture:
///   LeadVehicle → TrackWaypointFollower (movement) + SpeedProfiler (speed policy)
///
/// The lead vehicle is a kinematic box — no WheelCollider, no rigidbody physics.
/// A BoxCollider (trigger) is present so the forward radar SphereCast can detect it.
/// The visual is a typed car built from primitives (TrafficVehicleVisual); the collider is the same box for every type.
/// </summary>
[RequireComponent(typeof(TrackWaypointFollower))]
[RequireComponent(typeof(SpeedProfiler))]
public class LeadVehicle : MonoBehaviour
{
    // ── Visual representation ─────────────────────────────────────────────────
    [Header("Appearance")]
    [Tooltip("Physical dimensions matching a mid-size sedan (length × height × width).")]
    public Vector3 vehicleBoxSize = new Vector3(2.0f, 1.5f, 4.5f);  // W × H × L

    // 2026-11-16: true = traffic actors are drawn as typed cars; false = the legacy white box (CLI --traffic-vehicle-typed-visuals true|false).
    // Visual only — the collider, the radar target centre and every ground-truth quantity are those of vehicleBoxSize either way.
    public static bool TypedVisuals = false;
    private static bool _typedVisualsCliRead = false;
    public string VehicleType { get; private set; } = "box";

    // ── Runtime references ────────────────────────────────────────────────────
    private TrackWaypointFollower _follower;
    private SpeedProfiler         _profiler;

    /// <summary>Returns the current velocity vector (world space, m/s).</summary>
    public Vector3 Velocity => _follower != null ? _follower.Velocity : Vector3.zero;

    /// <summary>Returns the current speed (m/s).</summary>
    public float Speed => _follower != null ? _follower.CurrentSpeed : 0.0f;

    /// <summary>True after a collision with the ego car was detected this run.</summary>
    public bool CollisionDetected { get; private set; } = false;

    // ──────────────────────────────────────────────────────────────────────────

    void Awake()
    {
        _follower = GetComponent<TrackWaypointFollower>();
        _profiler = GetComponent<SpeedProfiler>();
    }

    /// <summary>
    /// Initialise from YAML config. Called by the scene initialisation after
    /// TrackBuilder has built the path waypoints.
    /// </summary>
    public void Initialise(
        LeadVehicleConfig cfg,
        List<Vector3>     waypoints,
        List<float>       cumulativeDistances,
        bool              trackLoop,
        int               actorIndex = 0)
    {
        // Public initialization is also used by native authoring checks before
        // play-mode Awake dispatch. Resolve the required components idempotently.
        if (_profiler == null || _follower == null) Awake();
        // Wire speed profiler
        _profiler.Initialise(cfg);

        // Wire follower — movement is DISABLED until AVBridge calls StartMovement()
        _follower.waypoints        = waypoints;
        _follower.loop             = trackLoop;
        _follower.laneOffsetM      = cfg.laneOffsetM;
        _follower.laneIndex        = cfg.laneIndex;
        _follower.reactionIdm      = string.Equals(cfg.reaction, "idm", System.StringComparison.OrdinalIgnoreCase);
        _follower.idmTimeHeadwayS  = cfg.idmTimeHeadwayS;
        _follower.idmMinGapM       = cfg.idmMinGapM;
        _follower.idmComfortableDecelMps2 = Mathf.Max(0.1f, cfg.idmComfortableDecelMps2);
        bool profileAccelerates = cfg.speedProfileType == "accel_at_time" || cfg.speedProfileType == "accel_on_ego_commit" || cfg.speedProfileType == "accel_away";
        _follower.idmMaxAccelMps2  = cfg.idmMaxAccelMps2 > 0.0f ? cfg.idmMaxAccelMps2 : (profileAccelerates && cfg.accelMps2 > 0.0f ? cfg.accelMps2 : 2.0f);
        var response = new DriverGapResponse(DriverGapResponse.ParseMode(cfg.gapResponseMode),
            cfg.gapResponseDeltaSpeedMps,cfg.gapResponseDelayS,cfg.gapResponseRateMps2,cfg.gapResponseJerkMps3,cfg.gapResponseRangeM);
        if (response.Capable && (!_follower.reactionIdm || cfg.travelDirection != "same" ||
            !(cfg.speedProfileType == "constant" || cfg.speedProfileType == "slower" ||
              cfg.speedProfileType == "accel_at_time" && cfg.accelAtTimeS == 0)))
            throw new System.ArgumentException("Gap responses require same-direction IDM with constant/startup preference");
        if (response.Capable && response.RateMps2 >= 4*_follower.idmComfortableDecelMps2)
            throw new System.ArgumentException("Response preference rate must be below the native braking clamp");
        _follower.GapResponse = response;
        _follower.SetTravelDirection(cfg.travelDirection);
        _follower.isMovementEnabled = false;

        // Place at start_distance_m ahead of arc origin
        _follower.SetArcDistance(cfg.startDistanceM, cumulativeDistances);

        if (!_typedVisualsCliRead)
        {
            _typedVisualsCliRead = true;
            bool? cli = GroundTruthReporter.ParseCommandLineBool(System.Environment.GetCommandLineArgs(), "--traffic-vehicle-typed-visuals");
            if (cli.HasValue) TypedVisuals = cli.Value;
        }
        VehicleType = TrafficVehicleVisual.ResolveType(TypedVisuals ? cfg.vehicleType : "box", actorIndex);
        if (VehicleType == "box")
        {
            var mf = gameObject.AddComponent<MeshFilter>();
            mf.mesh = BuildBoxMesh(vehicleBoxSize);
            var mr = gameObject.AddComponent<MeshRenderer>();
            var mat = BuildWhiteMaterial();
            if (mat != null) mr.material = mat;
        }
        else
        {
            TrafficVehicleVisual.Build(transform, VehicleType, actorIndex, vehicleBoxSize, _follower.rideHeightOffsetM);
        }

        // Trigger collider for SphereCast detection
        var bc = gameObject.AddComponent<BoxCollider>();
        bc.size      = vehicleBoxSize;
        bc.center    = new Vector3(0f, vehicleBoxSize.y * 0.5f, 0f);  // ground-plane centred
        bc.isTrigger = true;

    }

    // ── Movement control ──────────────────────────────────────────────────────

    /// <summary>
    /// Called by AVBridge when the first Python control command arrives.
    /// Until this is called the lead vehicle stays at its spawn position.
    /// </summary>
    public void StartMovement()
    {
        if (_follower != null)
            _follower.isMovementEnabled = true;
    }

    /// <summary>
    /// Immediately halts the lead vehicle (e.g. on collision).
    /// </summary>
    public void StopMovement()
    {
        if (_follower != null)
            _follower.isMovementEnabled = false;
        // CurrentSpeed is read-only; it will drop to 0 naturally on the next
        // FixedUpdate when isMovementEnabled=false gates the advance step.
    }

    // ── Collision detection ───────────────────────────────────────────────────

    /// <summary>
    /// Detects ego–lead contact via the trigger BoxCollider.
    /// Stops the lead vehicle immediately and sets CollisionDetected so
    /// AVBridge can send an emergency_stop to Python on the next frame.
    /// </summary>
    void OnTriggerEnter(Collider other)
    {
        // Only react to the ego car (tagged "Player" by CarController, or has Rigidbody).
        if (other.GetComponent<Rigidbody>() == null && !other.CompareTag("Player"))
            return;

        if (!CollisionDetected)
        {
            CollisionDetected = true;
            StopMovement();
            Debug.LogWarning("LeadVehicle: collision with ego car detected — stopping lead vehicle.");
        }
    }

    // ── Mesh helpers ──────────────────────────────────────────────────────────

    private static Mesh BuildBoxMesh(Vector3 size)
    {
        // Unity's built-in Cube primitive scaled to the desired size.
        // We clone it here to avoid shared-asset mutation.
        GameObject tmp = GameObject.CreatePrimitive(PrimitiveType.Cube);
        Mesh mesh = tmp.GetComponent<MeshFilter>().sharedMesh;
        if (Application.isPlaying) Destroy(tmp); else DestroyImmediate(tmp);

        // Scale UVs/verts to desired box dimensions
        Mesh scaled = new Mesh();
        scaled.name = "LeadVehicleBox";
        Vector3[] verts = mesh.vertices;
        for (int i = 0; i < verts.Length; i++)
        {
            verts[i] = Vector3.Scale(verts[i], size);
        }
        scaled.vertices  = verts;
        scaled.triangles = mesh.triangles;
        scaled.normals   = mesh.normals;
        scaled.uv        = mesh.uv;
        scaled.RecalculateBounds();
        return scaled;
    }

    private static Material BuildWhiteMaterial()
    {
        // Try render-pipeline shaders in priority order; the visual is purely decorative
        // so returning null is safe — the MeshRenderer will use its default error material.
        Shader s = Shader.Find("Universal Render Pipeline/Lit")
                ?? Shader.Find("Standard")
                ?? Shader.Find("Unlit/Color")
                ?? Shader.Find("Unlit/Texture");
        if (s == null)
        {
            Debug.LogWarning("LeadVehicle: no suitable shader found — using error material.");
            return null;
        }
        Material m = new Material(s);
        m.color = new Color(0.9f, 0.9f, 0.9f);
        return m;
    }
}

/// <summary>
/// A traffic actor's visual: body, glasshouse, roof, wheels and lamps from Unity primitives, children of the actor with their colliders
/// removed. Every type shares the collider's footprint (vehicleBoxSize W × L), so what the camera shows touching is what the radar and
/// the collision trigger call touching. Type and colour follow the actor index unless the track YAML names a `vehicle_type`.
/// </summary>
public static class TrafficVehicleVisual
{
    private struct Shape
    {
        public float bodyWidth, bodyHeight, clearance;
        public float cabinWidth, cabinHeight, cabinLength, cabinCentreZ;
        public float wheelRadius;
    }

    private static readonly string[] TypeCycle = { "sedan", "suv", "van", "pickup", "wagon" };

    // No white and no yellow: those are the lane-line colours the CV lane detector keys on.
    private static readonly Color[] Paint =
    {
        new Color(0.13f, 0.27f, 0.55f), new Color(0.55f, 0.11f, 0.11f), new Color(0.20f, 0.21f, 0.23f),
        new Color(0.11f, 0.33f, 0.21f), new Color(0.50f, 0.52f, 0.55f), new Color(0.36f, 0.20f, 0.12f),
    };

    public static string ResolveType(string requested, int actorIndex)
    {
        string type = string.IsNullOrEmpty(requested) ? TypeCycle[Mathf.Abs(actorIndex) % TypeCycle.Length] : requested;
        return type == "box" || System.Array.IndexOf(TypeCycle, type) >= 0 ? type : TypeCycle[0];
    }

    private static Shape ShapeOf(string type, float length)
    {
        switch (type)
        {
            case "suv":
                return new Shape { bodyWidth = 1.95f, bodyHeight = 0.75f, clearance = 0.30f, cabinWidth = 1.80f, cabinHeight = 0.62f, cabinLength = 0.64f * length, cabinCentreZ = -0.08f * length, wheelRadius = 0.38f };
            case "van":
                return new Shape { bodyWidth = 1.95f, bodyHeight = 0.85f, clearance = 0.28f, cabinWidth = 1.88f, cabinHeight = 0.90f, cabinLength = 0.80f * length, cabinCentreZ = -0.08f * length, wheelRadius = 0.35f };
            case "pickup":
                return new Shape { bodyWidth = 1.95f, bodyHeight = 0.70f, clearance = 0.32f, cabinWidth = 1.82f, cabinHeight = 0.66f, cabinLength = 0.36f * length, cabinCentreZ = 0.06f * length, wheelRadius = 0.40f };
            case "wagon":
                return new Shape { bodyWidth = 1.82f, bodyHeight = 0.58f, clearance = 0.20f, cabinWidth = 1.64f, cabinHeight = 0.52f, cabinLength = 0.62f * length, cabinCentreZ = -0.14f * length, wheelRadius = 0.32f };
            default:
                return new Shape { bodyWidth = 1.85f, bodyHeight = 0.58f, clearance = 0.20f, cabinWidth = 1.62f, cabinHeight = 0.50f, cabinLength = 0.44f * length, cabinCentreZ = -0.04f * length, wheelRadius = 0.32f };
        }
    }

    public static void Build(Transform actor, string type, int actorIndex, Vector3 footprint, float rideHeightM)
    {
        float length = footprint.z;
        Shape s = ShapeOf(type, length);
        float width = Mathf.Min(s.bodyWidth, footprint.x);
        float ground = -rideHeightM;                       // the actor's transform rides rideHeightM above the road surface
        float bodyBottom = ground + s.clearance, bodyTop = bodyBottom + s.bodyHeight, cabinTop = bodyTop + s.cabinHeight;

        Transform root = new GameObject("Visual").transform;
        root.SetParent(actor, false);
        Material paint = MakeMaterial(Paint[Mathf.Abs(actorIndex) % Paint.Length]);
        Material glass = MakeMaterial(new Color(0.07f, 0.09f, 0.12f));
        Material rubber = MakeMaterial(new Color(0.05f, 0.05f, 0.05f));
        Material tail = MakeMaterial(new Color(0.60f, 0.04f, 0.04f));
        Material head = MakeMaterial(new Color(0.78f, 0.80f, 0.74f));

        Part(root, PrimitiveType.Cube, "Body", new Vector3(0f, 0.5f * (bodyBottom + bodyTop), 0f), new Vector3(width, s.bodyHeight, length), paint);
        Part(root, PrimitiveType.Cube, "Glasshouse", new Vector3(0f, bodyTop + 0.5f * s.cabinHeight, s.cabinCentreZ), new Vector3(s.cabinWidth, s.cabinHeight, s.cabinLength), glass);
        Part(root, PrimitiveType.Cube, "Roof", new Vector3(0f, cabinTop + 0.02f, s.cabinCentreZ), new Vector3(s.cabinWidth + 0.04f, 0.05f, s.cabinLength - 0.30f), paint);
        if (type == "van")
            Part(root, PrimitiveType.Cube, "Panel", new Vector3(0f, bodyTop + 0.5f * s.cabinHeight, s.cabinCentreZ - 0.19f * s.cabinLength), new Vector3(s.cabinWidth + 0.03f, s.cabinHeight, 0.60f * s.cabinLength), paint);
        if (type == "pickup")
        {
            float bedFront = s.cabinCentreZ - 0.5f * s.cabinLength, bedRear = -0.5f * length;
            foreach (float side in new[] { -1f, 1f })
                Part(root, PrimitiveType.Cube, "BedSide", new Vector3(side * (0.5f * width - 0.04f), bodyTop + 0.14f, 0.5f * (bedFront + bedRear)), new Vector3(0.08f, 0.28f, bedFront - bedRear), paint);
            Part(root, PrimitiveType.Cube, "Tailgate", new Vector3(0f, bodyTop + 0.14f, bedRear + 0.04f), new Vector3(width, 0.28f, 0.08f), paint);
        }

        float axleZ = 0.31f * length, wheelWidth = 0.24f, lampY = bodyTop - 0.16f;
        foreach (float side in new[] { -1f, 1f })
        {
            foreach (float end in new[] { -1f, 1f })
            {
                Transform wheel = Part(root, PrimitiveType.Cylinder, "Wheel", new Vector3(side * (0.5f * width - 0.5f * wheelWidth + 0.03f), ground + s.wheelRadius, end * axleZ),
                                       new Vector3(2f * s.wheelRadius, 0.5f * wheelWidth, 2f * s.wheelRadius), rubber);
                wheel.localRotation = Quaternion.Euler(0f, 0f, 90f);
            }
            Part(root, PrimitiveType.Cube, "TailLamp", new Vector3(side * (0.5f * width - 0.22f), lampY, -0.5f * length - 0.01f), new Vector3(0.34f, 0.14f, 0.04f), tail);
            Part(root, PrimitiveType.Cube, "HeadLamp", new Vector3(side * (0.5f * width - 0.22f), lampY, 0.5f * length + 0.01f), new Vector3(0.34f, 0.12f, 0.04f), head);
        }
    }

    private static Transform Part(Transform root, PrimitiveType primitive, string name, Vector3 localPosition, Vector3 localScale, Material material)
    {
        GameObject go = GameObject.CreatePrimitive(primitive);
        go.name = name;
        // A primitive arrives with a solid collider; the radar's SphereCast and the collision trigger must see only the actor's own box.
        Collider col = go.GetComponent<Collider>();
        if (col != null) { col.enabled = false; Object.Destroy(col); }
        go.transform.SetParent(root, false);
        go.transform.localPosition = localPosition;
        go.transform.localScale = localScale;
        MeshRenderer mr = go.GetComponent<MeshRenderer>();
        if (material != null) mr.sharedMaterial = material;
        return go.transform;
    }

    private static Material MakeMaterial(Color colour)
    {
        Shader s = Shader.Find("Universal Render Pipeline/Lit") ?? Shader.Find("Standard") ?? Shader.Find("Unlit/Color");
        if (s == null) return null;
        Material m = new Material(s);
        m.color = colour;
        return m;
    }
}
