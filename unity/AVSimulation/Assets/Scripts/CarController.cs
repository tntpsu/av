// 12/21/2025 AI-Tag
// This was created with the help of Assistant, a Unity Artificial Intelligence product.

using UnityEngine;
using UnityEngine.InputSystem;
#if ENABLE_PROFILER
using UnityEngine.Profiling;
#endif

public class CarController : MonoBehaviour
{
    public float maxSteerAngle = 35f;
    [Tooltip("Wheelbase in meters (distance between front and rear axles)")]
    public float wheelbaseMeters = 2.5f;
    [Tooltip("Acceleration in m/s² (ForceMode.Acceleration ignores mass, so this is direct acceleration) - Realistic car: 3-6 m/s²")]
    public float motorForce = 6f;  // Tuned down to reduce acceleration spikes and jerk
                                   // Increased from 5f to 8f to ensure it overcomes Unity's default friction
                                   // Previous values (400f, 200f) were 50-100x too fast!
                                   // ForceMode.Acceleration ignores mass, so motorForce = acceleration in m/s²
    [Tooltip("Brake force - ONLY used for reporting brakeTorque in vehicle state, NOT for actual physics braking")]
    [System.Obsolete("brakeForce is only used for reporting, not actual braking. Actual braking uses linearDamping and velocity reduction.")]
    public float brakeForce = 5000f;  // NOTE: This is ONLY for reporting brakeTorque, NOT for physics!
    [Tooltip("Maximum allowed speed in m/s - hard limit")]
    public float maxSpeed = 13.0f;  // FIXED: Hard speed limit
    // T-UNITY-SPEED-PREVENTION-BAND (2026-11-08). The three constants below were a plant-side soft governor: throttle × 0.15
    // above 0.90 · limit and 0 above 0.98 · limit, written for a stack that never bound the posted limit. Since the Python
    // stack binds min(target, posted limit) itself (T-LONG-POSTED-LIMIT-NOT-IN-TARGET) the band fought its outer speed loop
    // and held a limit-bound car at ≈ 0.975 · limit on throttle ≈ 0 (hairpin_15 straights). The hard velocity clamp below is
    // the only plant-side limit now; speedPreventionBandEnabled = true restores the legacy band bit-exact.
    [Tooltip("Legacy soft governor near the posted limit (×speedPreventionThrottleFactor above the threshold, 0 above the cutoff). false since 2026-11-08: the stack owns the approach, the hard clamp alone bounds the car.")]
    public bool speedPreventionBandEnabled = false;
    [Tooltip("Start reducing throttle at this fraction of max speed")]
    public float speedPreventionThreshold = 0.90f;
    [Tooltip("Cut throttle completely at this fraction of max speed")]
    public float speedPreventionCutoff = 0.98f;
    [Tooltip("Throttle multiplier when near max speed")]
    public float speedPreventionThrottleFactor = 0.15f;

    
    [Header("Input")]
    public InputActionAsset inputActionAsset;

    [Header("AV Control")]
    [Tooltip("Enable AV control from Python stack")]
    public bool avControlEnabled = false;
    [Tooltip("Priority: AV control overrides manual input when enabled")]
    public bool avControlPriority = true;
    [Tooltip("Max age (seconds) of control commands before safe fallback")]
    public float maxCommandAgeSeconds = 0.2f;
    [Tooltip("Brake applied when command is stale. 1.0 since 2026-11-04: under the deceleration-request brake 1.0 = brakeDecelMax (−5 m/s²), which is what 0.3 used to deliver through the WheelCollider lock.")]
    public float staleCommandBrake = 1.0f;
    private float lastAvCommandTime = -999f;
    
    [Header("Ground Truth Mode")]
    [Tooltip("Use direct velocity/position control for precise ground truth following (bypasses physics forces)")]
    public bool groundTruthMode = false;
    [Tooltip("Speed for ground truth mode (m/s)")]
    public float groundTruthSpeed = 5.0f;
    [Tooltip("GT experiment: derive rotation (and velocity direction) from road-frame tangent at car position.")]
    public bool gtRotationFromRoadFrame = false;
    [Tooltip("GT experiment: skip MoveRotation() and leave heading unchanged.")]
    public bool gtDisableMoveRotation = false;

    [Header("Speed Limit")]
    [Tooltip("Speed limit at current reference point (m/s)")]
    public float speedLimit = 0.0f;

    private Rigidbody rb;
    private InputActionMap playerActionMap;
    private InputAction moveAction;
    private RigidbodyConstraints baseConstraints;
    private bool baseIsKinematic;
    
    // Teleportation prevention: Track last position to detect large jumps
    private Vector3 lastPosition;
    private float lastPositionTime;
    private const float MAX_TELEPORT_DISTANCE = 2.0f; // Maximum allowed teleport distance (meters)

    [Header("Diagnostics")]
    [SerializeField] private bool logProfilerOnHitch = true;
    [SerializeField] private float hitchThresholdSeconds = 0.2f;
    [SerializeField] private int periodicProfilerLogFrames = 300;
    private int lastProfilerLogFrame = -999;
    [SerializeField] private bool logFixedUpdateGapSummary = true;
    [SerializeField] private int fixedUpdateGapSummaryFrames = 300;
    [SerializeField] private bool logCollisionEvents = true;
    [SerializeField] private bool logSpeedDropEvents = true;
    [SerializeField] private float speedDropThreshold = 3.0f; // m/s drop in one FixedUpdate
    [SerializeField] private float speedDropAccelThreshold = 50.0f; // m/s^2 magnitude
    private float lastFixedUpdateRealtime = 0f;
    private float fixedUpdateGapSum = 0f;
    private float fixedUpdateGapMax = 0f;
    private int fixedUpdateGapCount = 0;
    private float lastPhysicsSpeed = 0f;
    private float lastPhysicsTime = -1f;
    private float lastCollisionTime = -1f;
    private string lastCollisionInfo = null;
    private float chassisCollisionImpulseMaxNs = 0.0f;
    [SerializeField] private float throttleSlewRatePerSecond = 0.7f; // max throttle change per second
    private float lastThrottleApplied = 0f;

    // PERFORMANCE: Cache GroundTruthReporter to avoid FindObjectOfType() every frame
    private GroundTruthReporter cachedGroundTruthReporter = null;

    public float steerInput; // [-1, 1]
    public float throttleInput; // [0, 1]
    public float brakeInput; // [0, 1]
    /// <summary>
    /// Startup parking brake — held true until AVBridge receives the first Python control command.
    /// Prevents the ~8m backward drift during the PyTorch model loading window (~29s).
    /// Released by AVBridge when driveStartTime is first set.
    /// </summary>
    public bool parkingBrakeHeld = true;
    public float steerSlewRatePerSecond = 6.0f;
    [Header("Friction (Option A)")]
    public float carStaticFriction = 0.5f;
    public float carDynamicFriction = 0.4f;
    public PhysicsMaterialCombine carFrictionCombine = PhysicsMaterialCombine.Average;
    [Header("Wheel Colliders (Option B)")]
    public bool useWheelColliders = true;
    public float wheelRadius = 0.35f;
        public float wheelSuspensionDistance = 0.35f;
        public float wheelSpring = 45000f;
    public float wheelDamper = 6000f;
    public float wheelMass = 20f;
    // T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS (2026-11-08). In GT-synced capture the physics step is 1/30 s (CameraCapture
    // gtSyncFixedDeltaSeconds); a WheelCollider integrating a 20 kg wheel against a stiff, falling friction curve once per 33 ms
    // step limit-cycles in the 5–9 m/s band (forward slip ±0.45, wheel speed ±3–6 m/s about the body, sign flipping every frame)
    // and the Python stack read that as ±2 m/s² of acceleration all autumn. Unity's remedy is to sub-step the vehicle's wheel
    // simulation inside each physics step (WheelCollider.ConfigureVehicleSubsteps). 0 below = legacy single step (kill-switch).
    [Tooltip("WheelCollider sub-steps per physics step below wheelSubstepSpeedThreshold (0 = legacy single step). Reported per frame as tyreSubsteps.")]
    public int wheelSubstepsBelowThreshold = 8;
    [Tooltip("WheelCollider sub-steps per physics step above the threshold.")]
    public int wheelSubstepsAboveThreshold = 4;
    [Tooltip("Speed (m/s) separating the two sub-step counts.")]
    public float wheelSubstepSpeedThreshold = 10f;
    public float maxMotorTorque = 1500f;
    public float maxBrakeTorque = 3000f;
    // T-ACC-BRAKE-ACTUATOR-SATURATION (2026-11-04). Measured on 23 recordings: WheelCollider.brakeTorque = brakeInput·3000
    // locked the wheels at ANY input below ~9 m/s — brake 0.005 gave −3.8 m/s² one frame after onset, the same as brake 1.0
    // (tyre friction limit ≈ −5). The longitudinal controller (brake = |a|/max_decel) and the harness plant assume a
    // proportional brake, so the smallest requests landed 20–80× too hard and close following of a slow lead limit-cycled
    // (highway_h6_close_gap, hill_g1). Brake is now a DECELERATION REQUEST applied with ForceMode.Acceleration — the same
    // convention as motorForce — so brakeInput·brakeDecelMax is the deceleration delivered. Wheel brake torque is used only
    // to hold the car at standstill. brakeAsDecelRequest=false restores the legacy wheel-torque path bit-exact.
    [Tooltip("true: brake input is a deceleration request (brakeInput·brakeDecelMax m/s² via ForceMode.Acceleration); false: legacy WheelCollider brakeTorque path (locks wheels at any input below ~9 m/s)")]
    public bool brakeAsDecelRequest = true;
    [Tooltip("Deceleration (m/s²) delivered at brakeInput = 1.0 — the measured tyre friction limit (≈5, 2026-11-04). Matches the Python harness PointMassPlant.k_brake within 10 %.")]
    public float brakeDecelMax = 5.0f;
    [Tooltip("At or below this speed (m/s) a non-zero brake input holds the car with wheel brake torque instead of the deceleration request (standstill / grade hold).")]
    public float brakeHoldSpeed = 0.3f;
    private float _brakeAccelAppliedMps2 = 0f;   // signed (≤ 0) acceleration the brake request applied this FixedUpdate; reported per frame
    private float _throttleEffectiveApplied = 0f; // throttle the wheels actually got this FixedUpdate (after band + slew); the recording's arm key for T-UNITY-SPEED-PREVENTION-BAND
    private int _speedClampActive = 0;            // 1 when the hard velocity clamp fired this FixedUpdate
    private float _speedClampCutMps = 0f;         // speed removed by the clamp this FixedUpdate (≥ 0)
    public float wheelPlacementWidthScale = 0.9f;
    public float wheelPlacementLengthScale = 0.9f;
    public bool logWheelColliderDebug = true;
    [Header("Chassis Ground Health")]
    [Tooltip("Minimum desired chassis (body collider bottom) clearance above ground in meters.")]
    public float chassisGroundMinClearanceM = 0.08f;
    [Tooltip("Warning threshold for low chassis clearance in meters.")]
    public float chassisGroundWarnClearanceM = 0.03f;
    [Tooltip("Vertical probe distance for chassis-ground sampling (meters).")]
    public float chassisGroundProbeCastDistanceM = 1.5f;
    [Tooltip("Half extents for ground overlap probes around chassis footprint.")]
    public Vector3 chassisGroundProbeHalfExtents = new Vector3(0.45f, 0.05f, 0.9f);
    [Tooltip("Ground layer mask used for chassis-ground queries.")]
    public LayerMask chassisGroundLayerMask = ~0;
    [Tooltip("Auto-lift chassis at startup to satisfy min clearance.")]
    public bool autoLiftChassisAtStartup = true;
    [Tooltip("Maximum startup lift applied when correcting chassis clearance (meters).")]
    public float maxStartupLiftM = 0.20f;
    [Tooltip("Retry window for startup chassis-ground alignment after scene initialization (seconds).")]
    public float startupAlignmentRetryWindowSeconds = 30.0f;
    [Tooltip("Retry interval for startup chassis-ground alignment (seconds).")]
    public float startupAlignmentRetryIntervalSeconds = 0.10f;
    [Tooltip("Allow fallback force-based physics when wheel colliders are unavailable.")]
    public bool allowForceFallbackIfWheelCollidersUnavailable = false;
    [Header("Debug")]
    public bool forceFreezeYForDebug = false;
    [Tooltip("Allow pitch (rotation-X) freedom so weight distributes correctly on graded roads. " +
             "When false, FreezeRotationX keeps the chassis level but causes rear-wheel unloading on hills.")]
    public bool allowPitchOnGrade = true;
    [Header("Steering Actuator")]
    [Tooltip("Max steer angle at low speed (deg)")]
    public float maxSteerAngleLowSpeed = 30f;
    [Tooltip("Max steer angle at high speed (deg)")]
    public float maxSteerAngleHighSpeed = 16f;
    [Tooltip("Speed (m/s) where max steer reaches the high-speed limit")]
    public float maxSteerAngleFullSpeed = 12f;
    [Tooltip("Steering rate limit (deg/s)")]
    public float steeringRateLimitDegPerSec = 90f;
    [Tooltip("Steering actuator time constant (s)")]
    public float steeringTimeConstant = 0.25f;
    [Tooltip("Disable steering actuator model and apply direct steering input.")]
    public bool disableSteeringActuator = false;

    // AV control inputs (set by AVBridge)
    private readonly ControlCommandTrace commandTrace = new ControlCommandTrace();
    public readonly AppliedLaneIndication AppliedIndication = new AppliedLaneIndication();
    private readonly CameraFeedbackDeadline cameraFeedbackDeadline = new CameraFeedbackDeadline();
    private double pendingCameraFeedbackDeadline = -1, copiedCameraFeedbackDeadline = -1;
    private float avSteering = 0f;
    private float avThrottle = 0f;
    private float avBrake = 0f;
    private float lastSteerInput = 0f;
    private float steeringAngleActual = 0f;
    private float desiredSteerAngle = 0f;
    private float maxSteerAtSpeedDegCurrent = 30f;  // Lerp(30,16,v/12) evaluated this physics step; reported to the stack (steer-command interface)

    private WheelCollider frontLeftWheel;
    private WheelCollider frontRightWheel;
    private WheelCollider rearLeftWheel;
    private WheelCollider rearRightWheel;
    private bool wheelCollidersReady = false;

    // Dynamic bicycle model geometry (computed from Rigidbody + WheelColliders)
    private float _dynamicModelLf = 0f;
    private float _dynamicModelLr = 0f;
    private float _dynamicModelMass = 0f;
    private float _dynamicModelIz = 0f;
    private bool _dynamicModelParamsReady = false;
    private bool wheelOrientationLogged = false;
    private Collider bodyCollider;
    private float effectiveChassisGroundMinClearanceM = 0.08f;
    private float chassisGroundClearanceM = float.NaN;
    private float chassisGroundPenetrationM = 0.0f;
    private bool chassisGroundContact = false;
    private int wheelGroundedCount = 0;
    private bool forceFallbackActive = false;
    private readonly Collider[] chassisGroundOverlapBuffer = new Collider[32];
    private readonly RaycastHit[] chassisGroundRaycastBuffer = new RaycastHit[16];
    private bool pendingStartupChassisAlignmentRetry = false;
    private float startupAlignmentRetryUntilTime = 0.0f;
    private float nextStartupAlignmentRetryTime = 0.0f;
    
    // Ground truth cache (updated in Update, applied in FixedUpdate)
    private Vector3 gtCachedReferencePosition = Vector3.zero;
    private Vector3 gtCachedReferenceDirection = Vector3.zero;
    private bool gtCachedReferenceValid = false;
    private float gtCachedReferenceTime = 0f;
    private Vector3 gtLastValidRoadFrameDirection = Vector3.forward;
    private bool gtRotationDebugValid = false;
    private bool gtRotationUsedRoadFrame = false;
    private bool gtRotationRejectedRoadFrameHop = false;
    private float gtRotationReferenceHeadingDeg = 0f;
    private float gtRotationRoadFrameHeadingDeg = 0f;
    private float gtRotationInputHeadingDeg = 0f;
    private float gtRotationRoadVsRefDeltaDeg = 0f;
    private float gtRotationAppliedDeltaDeg = 0f;

    private void Awake()
    {
        // Option B: force wheel-collider drivetrain on for tuning runs.
        useWheelColliders = true;
        logWheelColliderDebug = true;
        rb = GetComponent<Rigidbody>();
        bodyCollider = GetComponent<Collider>();
        effectiveChassisGroundMinClearanceM = Mathf.Max(0.0f, chassisGroundMinClearanceM);
        
        // FIX: Prevent car from sinking into ground due to physics settling
        // Freeze Y position to keep car at correct height (prevents 0.5m → 0.2m drop)
        if (rb != null)
        {
            if (useWheelColliders)
            {
                // Wheel-collider physics must keep Y free; debug Y-freeze is ignored in this mode.
                if (forceFreezeYForDebug)
                {
                    Debug.LogWarning(
                        "CarController: forceFreezeYForDebug requested with wheel colliders active; " +
                        "ignoring freeze-Y to avoid masking chassis ride-height issues."
                    );
                }
                // When allowPitchOnGrade is true, only freeze roll (Z), leaving
                // pitch (X) free so the chassis can tilt on graded roads.  With
                // FreezeRotationX on a grade the chassis stays level while the road
                // tilts underneath, causing the rear wheels to unload and lose
                // lateral grip — leading to yaw divergence at speed.
                if (allowPitchOnGrade)
                {
                    rb.constraints = RigidbodyConstraints.FreezeRotationZ;
                }
                else
                {
                    rb.constraints = RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;
                }
            }
            else
            {
                // Freeze Y position to prevent sinking in non-wheel-collider mode.
                rb.constraints = RigidbodyConstraints.FreezePositionY | RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;
            }
            baseConstraints = rb.constraints;
            baseIsKinematic = rb.isKinematic;
            
            // CRITICAL: Disable Rigidbody sleep threshold to prevent car from going to sleep
            // Unity puts Rigidbody to sleep when velocity < sleep threshold (0.005 m/s)
            // This prevents the car from starting to move when throttle is low
            // Setting to -1.0 disables sleep completely
            rb.sleepThreshold = -1.0f;
            
            // CRITICAL: Ensure drag is zero to prevent forces from being counteracted
            // High drag would prevent the car from accelerating from rest
            // NOTE: Unity has both 'drag' (old) and 'linearDamping' (new) - set both to 0
            rb.linearDamping = 0f;
            rb.angularDamping = 0f;

            // In GT mode we directly move the rigidbody; interpolation can cause visual bounce.
            rb.interpolation = RigidbodyInterpolation.None;
            // Also set the old 'drag' property if it exists (for compatibility)
            #if UNITY_2021_1_OR_NEWER
            // In Unity 2021+, drag is deprecated but might still exist
            #else
            rb.drag = 0f;
            rb.angularDrag = 0f;
            #endif
            
            if (!useWheelColliders)
            {
                // Ensure car starts at correct position (Y = 0.5m if car is 1m tall)
                // This ensures bottom of car is at Y=0 (ground level)
                Vector3 pos = transform.position;
                if (pos.y < 0.4f || pos.y > 0.6f)
                {
                    // Car position seems wrong - set to 0.5m (assuming 1m tall car)
                    pos.y = 0.5f;
                    transform.position = pos;
                    Debug.Log($"CarController: Fixed car Y position to {pos.y}m (was {transform.position.y}m)");
                }
            }
            
            // Initialize teleportation tracking
            lastPosition = rb.position;
            lastPositionTime = Time.time;
        }

        ApplyCarFrictionMaterial();
        if (useWheelColliders)
        {
            SetupWheelColliders();
        }
        if (useWheelColliders && autoLiftChassisAtStartup)
        {
            bool alignedAtStartup = AlignChassisClearanceAtStartup(logIfGroundUnavailable: true);
            if (!alignedAtStartup)
            {
                float retryWindow = Mathf.Max(0.0f, startupAlignmentRetryWindowSeconds);
                float retryInterval = Mathf.Max(0.01f, startupAlignmentRetryIntervalSeconds);
                pendingStartupChassisAlignmentRetry = retryWindow > 0.0f;
                startupAlignmentRetryUntilTime = Time.time + retryWindow;
                nextStartupAlignmentRetryTime = Time.time + retryInterval;
            }
        }
        UpdateChassisGroundTelemetry();
    }

    private void SetupWheelColliders()
    {
        Collider bodyCollider = GetComponent<Collider>();
        Bounds bounds = bodyCollider != null
            ? bodyCollider.bounds
            : new Bounds(transform.position, new Vector3(1.6f, 1.0f, 2.5f));
        float halfWidth = bounds.extents.x * wheelPlacementWidthScale;
        float halfLength = bounds.extents.z * wheelPlacementLengthScale;
        float wheelY = bounds.min.y + wheelRadius;

        Vector3 center = bounds.center;
        Vector3[] wheelWorldPositions = new[]
        {
            center + new Vector3(-halfWidth, wheelY - center.y, halfLength),
            center + new Vector3(halfWidth, wheelY - center.y, halfLength),
            center + new Vector3(-halfWidth, wheelY - center.y, -halfLength),
            center + new Vector3(halfWidth, wheelY - center.y, -halfLength)
        };

        frontLeftWheel = CreateWheelCollider("WheelFL", wheelWorldPositions[0]);
        frontRightWheel = CreateWheelCollider("WheelFR", wheelWorldPositions[1]);
        rearLeftWheel = CreateWheelCollider("WheelRL", wheelWorldPositions[2]);
        rearRightWheel = CreateWheelCollider("WheelRR", wheelWorldPositions[3]);

        wheelCollidersReady = frontLeftWheel != null && frontRightWheel != null
            && rearLeftWheel != null && rearRightWheel != null;
        // Sub-step the tyre integration (T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS); one call configures every wheel on this rigidbody.
        if (wheelCollidersReady && wheelSubstepsBelowThreshold > 0)
        {
            frontLeftWheel.ConfigureVehicleSubsteps(wheelSubstepSpeedThreshold, wheelSubstepsBelowThreshold, Mathf.Max(1, wheelSubstepsAboveThreshold));
            Debug.Log($"WheelColliders: substeps below {wheelSubstepSpeedThreshold:F1} m/s = {wheelSubstepsBelowThreshold}, above = {wheelSubstepsAboveThreshold}");
        }
        Debug.Log(
            $"WheelColliders: ready={wheelCollidersReady} boundsCenter={bounds.center} " +
            $"halfWidth={halfWidth:F2} halfLength={halfLength:F2} wheelRadius={wheelRadius:F2}"
        );
    }

    /// <summary>
    /// Compute dynamic bicycle model geometry from Rigidbody and WheelCollider positions.
    /// Must be called after first physics step (inertiaTensor not ready in Start/Awake).
    /// </summary>
    private void ComputeDynamicModelParams()
    {
        if (rb == null || !wheelCollidersReady) return;

        Vector3 com = rb.centerOfMass;  // local space
        Vector3 frontAxle = 0.5f * (frontLeftWheel.transform.localPosition
                                   + frontRightWheel.transform.localPosition);
        Vector3 rearAxle  = 0.5f * (rearLeftWheel.transform.localPosition
                                   + rearRightWheel.transform.localPosition);

        float wcLf = Mathf.Abs(frontAxle.z - com.z);
        float wcLr = Mathf.Abs(rearAxle.z - com.z);

        // WheelCollider positions may not match declared wheelbase (collider bounds
        // are often smaller). Use declared wheelbaseMeters with CoM offset ratio.
        float wcWheelbase = wcLf + wcLr;
        if (wcWheelbase > 0.01f)
        {
            // Scale WheelCollider-based split to match declared wheelbase
            float ratio = wcLf / wcWheelbase;
            _dynamicModelLf = ratio * wheelbaseMeters;
            _dynamicModelLr = (1.0f - ratio) * wheelbaseMeters;
        }
        else
        {
            // Fallback: split declared wheelbase 50/50
            _dynamicModelLf = wheelbaseMeters * 0.5f;
            _dynamicModelLr = wheelbaseMeters * 0.5f;
        }

        _dynamicModelMass = rb.mass;
        _dynamicModelIz = rb.inertiaTensor.y;  // yaw axis inertia

        _dynamicModelParamsReady = (_dynamicModelLf > 0.3f && _dynamicModelLr > 0.3f
                                    && _dynamicModelMass > 100f && _dynamicModelIz > 10f);

        Debug.Log(
            $"DynamicModelParams: ready={_dynamicModelParamsReady} " +
            $"lf={_dynamicModelLf:F3}m lr={_dynamicModelLr:F3}m " +
            $"(WC: lf={wcLf:F3} lr={wcLr:F3} L={wcWheelbase:F3}) " +
            $"declared_L={wheelbaseMeters:F3}m " +
            $"mass={_dynamicModelMass:F1}kg Iz={_dynamicModelIz:F1}kg*m^2 " +
            $"com={com}"
        );
    }

    private bool IsOwnCollider(Collider col)
    {
        return col != null && col.transform.IsChildOf(transform);
    }

    private bool TryGetGroundHeightFromFootprint(out float groundY)
    {
        groundY = 0.0f;
        if (bodyCollider == null)
        {
            return false;
        }

        Bounds bounds = bodyCollider.bounds;
        float castDistance = Mathf.Max(0.25f, chassisGroundProbeCastDistanceM);
        float rayStartY = bounds.max.y + castDistance;
        float sampleHalfX = Mathf.Min(bounds.extents.x * 0.95f, Mathf.Max(0.01f, chassisGroundProbeHalfExtents.x));
        float sampleHalfZ = Mathf.Min(bounds.extents.z * 0.95f, Mathf.Max(0.01f, chassisGroundProbeHalfExtents.z));
        Vector3[] samples = new[]
        {
            new Vector3(bounds.center.x, rayStartY, bounds.center.z),
            new Vector3(bounds.center.x + sampleHalfX, rayStartY, bounds.center.z + sampleHalfZ),
            new Vector3(bounds.center.x + sampleHalfX, rayStartY, bounds.center.z - sampleHalfZ),
            new Vector3(bounds.center.x - sampleHalfX, rayStartY, bounds.center.z + sampleHalfZ),
            new Vector3(bounds.center.x - sampleHalfX, rayStartY, bounds.center.z - sampleHalfZ),
        };

        bool found = false;
        float bestY = float.NegativeInfinity;
        float maxRayDistance = castDistance * 2.5f;
        foreach (Vector3 origin in samples)
        {
            int hitCount = Physics.RaycastNonAlloc(
                origin,
                Vector3.down,
                chassisGroundRaycastBuffer,
                maxRayDistance,
                chassisGroundLayerMask,
                QueryTriggerInteraction.Ignore
            );
            if (hitCount <= 0)
            {
                continue;
            }

            int bestHitIndex = -1;
            float bestHitDistance = float.PositiveInfinity;
            for (int i = 0; i < hitCount; i++)
            {
                RaycastHit hit = chassisGroundRaycastBuffer[i];
                Collider hitCollider = hit.collider;
                if (hitCollider == null || IsOwnCollider(hitCollider))
                {
                    continue;
                }
                if (hit.distance < bestHitDistance)
                {
                    bestHitDistance = hit.distance;
                    bestHitIndex = i;
                }
            }
            if (bestHitIndex < 0)
            {
                continue;
            }
            RaycastHit selectedHit = chassisGroundRaycastBuffer[bestHitIndex];
            found = true;
            if (selectedHit.point.y > bestY)
            {
                bestY = selectedHit.point.y;
            }
        }

        if (!found)
        {
            return false;
        }
        groundY = bestY;
        return true;
    }

    private float ComputeGroundPenetrationMeters()
    {
        if (bodyCollider == null)
        {
            return 0.0f;
        }

        Bounds bounds = bodyCollider.bounds;
        int hitCount = Physics.OverlapBoxNonAlloc(
            bounds.center,
            bounds.extents * 0.99f,
            chassisGroundOverlapBuffer,
            transform.rotation,
            chassisGroundLayerMask,
            QueryTriggerInteraction.Ignore
        );
        float maxPenetration = 0.0f;
        for (int i = 0; i < hitCount; i++)
        {
            Collider hit = chassisGroundOverlapBuffer[i];
            if (hit == null || IsOwnCollider(hit))
            {
                continue;
            }
            if (Physics.ComputePenetration(
                bodyCollider,
                bodyCollider.transform.position,
                bodyCollider.transform.rotation,
                hit,
                hit.transform.position,
                hit.transform.rotation,
                out _,
                out float distance
            ))
            {
                if (distance > maxPenetration)
                {
                    maxPenetration = distance;
                }
            }
        }
        return maxPenetration;
    }

    private int CountGroundedWheels()
    {
        if (!wheelCollidersReady)
        {
            return 0;
        }
        int count = 0;
        if (frontLeftWheel != null && frontLeftWheel.isGrounded) count++;
        if (frontRightWheel != null && frontRightWheel.isGrounded) count++;
        if (rearLeftWheel != null && rearLeftWheel.isGrounded) count++;
        if (rearRightWheel != null && rearRightWheel.isGrounded) count++;
        return count;
    }

    private void UpdateChassisGroundTelemetry()
    {
        effectiveChassisGroundMinClearanceM = Mathf.Max(0.0f, chassisGroundMinClearanceM);
        wheelGroundedCount = CountGroundedWheels();

        float penetrationM = ComputeGroundPenetrationMeters();
        chassisGroundPenetrationM = Mathf.Max(0.0f, penetrationM);

        bool hasGround = TryGetGroundHeightFromFootprint(out float groundY);
        if (hasGround && bodyCollider != null)
        {
            float clearanceM = bodyCollider.bounds.min.y - groundY;
            chassisGroundClearanceM = clearanceM;
            chassisGroundContact = (chassisGroundPenetrationM > 1e-4f) || (clearanceM <= 0.001f);
        }
        else
        {
            chassisGroundClearanceM = float.NaN;
            chassisGroundContact = chassisGroundPenetrationM > 1e-4f;
        }
    }

    // T-UNITY-SPAWN-ON-ARC (2026-11-22): the start pose at static ride height. The wheel-collider origins sit wheelRadius above the chassis
    // bottom (SetupWheelColliders), so at the suspension's rest point the tyre contact is wheelSuspensionDistance·(1 − target) below it.
    private const float wheelSuspensionTargetPosition = 0.15f;
    public float RestChassisClearanceM => wheelSuspensionDistance * (1.0f - wheelSuspensionTargetPosition);

    public bool PlaceAtRideHeight(Vector3 roadPoint, Quaternion rotation)
    {
        if (rb == null || bodyCollider == null || !useWheelColliders)
        {
            return false;
        }
        BoxCollider box = bodyCollider as BoxCollider;
        float bottomBelowOriginM = box != null
            ? (0.5f * box.size.y - box.center.y) * Mathf.Abs(transform.lossyScale.y)
            : rb.position.y - bodyCollider.bounds.min.y;
        rb.position = roadPoint + (rotation * Vector3.up) * (bottomBelowOriginM + RestChassisClearanceM);
        rb.rotation = rotation;
        rb.linearVelocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;
        Physics.SyncTransforms();
        UpdateChassisGroundTelemetry();
        Debug.Log(
            $"CarController: start pose at ride height (clearance={chassisGroundClearanceM:F3}m, " +
            $"rest={RestChassisClearanceM:F3}m, penetration={chassisGroundPenetrationM:F4}m)"
        );
        return true;
    }

    // T-CAP-ROLLING-START (2026-11-25): start the drive at speed. The wheels start turning at v / r — a wheel at rest under a moving body is a
    // full-slip transient — and the parking brake's torque is cleared here, not one physics step later.
    public bool StartRolling(float speedMps)
    {
        if (rb == null || speedMps <= 0f)
        {
            return false;
        }
        rb.linearVelocity = transform.forward * speedMps;
        rb.angularVelocity = Vector3.zero;
        if (useWheelColliders)
        {
            float wheelDegPerS = speedMps / Mathf.Max(wheelRadius, 0.01f) * Mathf.Rad2Deg;
            WheelCollider[] wheels = { frontLeftWheel, frontRightWheel, rearLeftWheel, rearRightWheel };
            foreach (WheelCollider wheel in wheels)
            {
                if (wheel == null)
                {
                    continue;
                }
                wheel.brakeTorque = 0f;
                wheel.rotationSpeed = wheelDegPerS;
            }
        }
        parkingBrakeHeld = false;
        rb.WakeUp();
        return true;
    }

    private bool AlignChassisClearanceAtStartup(bool logIfGroundUnavailable)
    {
        if (rb == null || bodyCollider == null)
        {
            return false;
        }
        if (!TryGetGroundHeightFromFootprint(out float groundY))
        {
            if (logIfGroundUnavailable)
            {
                Debug.LogWarning("CarController: Could not sample ground height for startup chassis alignment.");
            }
            return false;
        }

        float currentBottomY = bodyCollider.bounds.min.y;
        float requiredBottomY = groundY + effectiveChassisGroundMinClearanceM;
        float liftNeeded = requiredBottomY - currentBottomY;
        if (liftNeeded <= 0.001f)
        {
            return true;
        }

        float liftApplied = Mathf.Min(liftNeeded, Mathf.Max(0.0f, maxStartupLiftM));
        if (liftApplied <= 0.0f)
        {
            return false;
        }

        Vector3 pos = rb.position;
        pos.y += liftApplied;
        rb.position = pos;
        Physics.SyncTransforms();
        UpdateChassisGroundTelemetry();
        if (chassisGroundContact || chassisGroundPenetrationM > 0.0f)
        {
            Debug.LogWarning(
                $"CarController: Startup chassis alignment incomplete (clearance={chassisGroundClearanceM:F3}m, " +
                $"penetration={chassisGroundPenetrationM:F4}m)."
            );
        }
        return !float.IsNaN(chassisGroundClearanceM);
    }

    private void HandleStartupChassisAlignmentRetry()
    {
        if (!pendingStartupChassisAlignmentRetry || !useWheelColliders || !autoLiftChassisAtStartup)
        {
            return;
        }

        float now = Time.time;
        if (now > startupAlignmentRetryUntilTime)
        {
            pendingStartupChassisAlignmentRetry = false;
            return;
        }
        if (now < nextStartupAlignmentRetryTime)
        {
            return;
        }

        nextStartupAlignmentRetryTime = now + Mathf.Max(0.01f, startupAlignmentRetryIntervalSeconds);
        bool aligned = AlignChassisClearanceAtStartup(logIfGroundUnavailable: false);
        if (aligned)
        {
            pendingStartupChassisAlignmentRetry = false;
            Debug.Log(
                $"CarController: Startup chassis alignment recovered after initialization " +
                $"(clearance={chassisGroundClearanceM:F3}m)."
            );
        }
    }

    private void LogWheelOrientation(string label, WheelCollider wheel)
    {
        if (wheel == null)
        {
            Debug.LogWarning($"WheelOrientation: {label} is null");
            return;
        }
        Vector3 fwd = wheel.transform.forward.normalized;
        Vector3 right = wheel.transform.right.normalized;
        Vector3 up = wheel.transform.up.normalized;
        Debug.Log(
            $"WheelOrientation: {label} forward=({fwd.x:F3},{fwd.y:F3},{fwd.z:F3}) " +
            $"right=({right.x:F3},{right.y:F3},{right.z:F3}) " +
            $"up=({up.x:F3},{up.y:F3},{up.z:F3})"
        );
    }

    private WheelCollider CreateWheelCollider(string name, Vector3 worldPosition)
    {
        GameObject wheelObject = new GameObject(name);
        wheelObject.transform.SetParent(transform, true);
        wheelObject.transform.position = worldPosition;

        WheelCollider wheel = wheelObject.AddComponent<WheelCollider>();
        wheel.radius = wheelRadius;
        wheel.suspensionDistance = wheelSuspensionDistance;
        wheel.mass = wheelMass;

        JointSpring spring = wheel.suspensionSpring;
        spring.spring = wheelSpring;
        spring.damper = wheelDamper;
        // Rest at 15% compression (vs 50% default) so the body sits ~0.12 m higher,
        // giving enough clearance to avoid chassis-ground contact on 5% grades.
        spring.targetPosition = wheelSuspensionTargetPosition;
        wheel.suspensionSpring = spring;

        WheelFrictionCurve forward = wheel.forwardFriction;
        forward.extremumSlip = 0.4f;
        forward.extremumValue = 1.0f;
        forward.asymptoteSlip = 0.8f;
        forward.asymptoteValue = 0.5f;
        forward.stiffness = 1.2f;
        wheel.forwardFriction = forward;

        WheelFrictionCurve sideways = wheel.sidewaysFriction;
        sideways.extremumSlip = 0.3f;
        sideways.extremumValue = 1.0f;
        sideways.asymptoteSlip = 0.7f;
        sideways.asymptoteValue = 0.5f;
        sideways.stiffness = 1.2f;
        wheel.sidewaysFriction = sideways;

        return wheel;
    }

    private void ApplyCarFrictionMaterial()
    {
        PhysicsMaterial carMaterial = new PhysicsMaterial("CarPhysicMaterial")
        {
            staticFriction = carStaticFriction,
            dynamicFriction = carDynamicFriction,
            frictionCombine = carFrictionCombine,
            bounciness = 0.0f,
            bounceCombine = PhysicsMaterialCombine.Minimum
        };

        Collider[] colliders = GetComponentsInChildren<Collider>();
        foreach (Collider collider in colliders)
        {
            collider.material = carMaterial;
        }
    }

    private void Start()
    {
        bool? cliGtRotationFromRoadFrame = ParseCommandLineBool(
            System.Environment.GetCommandLineArgs(),
            "--gt-rotation-from-road-frame"
        );
        if (cliGtRotationFromRoadFrame.HasValue)
        {
            gtRotationFromRoadFrame = cliGtRotationFromRoadFrame.Value;
        }
        bool? cliGtDisableMoveRotation = ParseCommandLineBool(
            System.Environment.GetCommandLineArgs(),
            "--gt-disable-move-rotation"
        );
        if (cliGtDisableMoveRotation.HasValue)
        {
            gtDisableMoveRotation = cliGtDisableMoveRotation.Value;
        }

        // CRITICAL: Initialize cached GroundTruthReporter BEFORE first frame
        // This ensures it's available from frame 0, preventing null reference issues
        if (cachedGroundTruthReporter == null)
        {
            cachedGroundTruthReporter = GetComponent<GroundTruthReporter>();
            if (cachedGroundTruthReporter == null)
            {
                // Fallback: search for it in the scene (only once, then cache)
                cachedGroundTruthReporter = FindObjectOfType<GroundTruthReporter>();
            }
        }
        gtLastValidRoadFrameDirection = transform.forward.sqrMagnitude > 0.01f
            ? transform.forward.normalized
            : Vector3.forward;
        
        // Try to load the InputActionAsset if not assigned
        if (inputActionAsset == null)
        {
            inputActionAsset = UnityEngine.Resources.Load<InputActionAsset>("InputSystem_Actions");
        }
        
        // If still null, try to find it in the project
        if (inputActionAsset == null)
        {
            InputActionAsset[] allAssets = Resources.FindObjectsOfTypeAll<InputActionAsset>();
            if (allAssets.Length > 0)
            {
                inputActionAsset = allAssets[0];
            }
        }

        // ProfilerRecorder not available in this target; using legacy Profiler API when enabled.
        
        // Set up input actions
        if (inputActionAsset != null)
        {
            playerActionMap = inputActionAsset.FindActionMap("Player");
            if (playerActionMap != null)
            {
                moveAction = playerActionMap.FindAction("Move");
            }
        }
    }

    private void OnEnable()
    {
        // Ensure InputActionAsset is initialized before enabling maps
        if (inputActionAsset == null)
        {
            inputActionAsset = UnityEngine.Resources.Load<InputActionAsset>("InputSystem_Actions");
        }
        
        if (inputActionAsset == null)
        {
            InputActionAsset[] allAssets = Resources.FindObjectsOfTypeAll<InputActionAsset>();
            if (allAssets.Length > 0)
            {
                inputActionAsset = allAssets[0];
            }
        }
        
        // Initialize action map if not already done
        if (inputActionAsset != null && playerActionMap == null)
        {
            playerActionMap = inputActionAsset.FindActionMap("Player");
            if (playerActionMap != null)
            {
                moveAction = playerActionMap.FindAction("Move");
            }
        }
        
        // Enable the asset first, then the maps
        if (inputActionAsset != null)
        {
            if (!inputActionAsset.enabled)
            {
                inputActionAsset.Enable();
            }
            
            // Now safely enable the maps
            try
            {
                playerActionMap?.Enable();
                moveAction?.Enable();
            }
            catch (System.Exception e)
            {
                // Input system might not be fully initialized - this is OK for AV control mode
                Debug.LogWarning($"CarController: Could not enable input actions (this is OK if using AV control): {e.Message}");
            }
        }
    }

    private void OnDisable()
    {
        // Safely disable actions
        if (moveAction != null && moveAction.enabled)
        {
            moveAction.Disable();
        }
        if (playerActionMap != null && playerActionMap.enabled)
        {
            playerActionMap.Disable();
        }

        // No profiler recorder disposal needed.
    }

    private void Update()
    {
        HandleStartupChassisAlignmentRetry();

        // Read manual input
        Vector2 moveInput = Vector2.zero;
        
        if (moveAction != null)
        {
            // Read input from Input System
            moveInput = moveAction.ReadValue<Vector2>();
        }
        else
        {
            // Fallback: Read directly from keyboard/gamepad
            Keyboard keyboard = Keyboard.current;
            Gamepad gamepad = Gamepad.current;
            
            if (gamepad != null)
            {
                moveInput = gamepad.leftStick.ReadValue();
            }
            else if (keyboard != null)
            {
                // Read WASD or arrow keys
                float horizontal = 0f;
                float vertical = 0f;
                
                if (keyboard.wKey.isPressed || keyboard.upArrowKey.isPressed) vertical = 1f;
                if (keyboard.sKey.isPressed || keyboard.downArrowKey.isPressed) vertical = -1f;
                if (keyboard.aKey.isPressed || keyboard.leftArrowKey.isPressed) horizontal = -1f;
                if (keyboard.dKey.isPressed || keyboard.rightArrowKey.isPressed) horizontal = 1f;
                
                moveInput = new Vector2(horizontal, vertical);
            }
        }
        
        // Apply AV control or manual input based on priority
        // CRITICAL FIX: Check if AV commands are being received (non-zero values)
        // This handles the race condition where SetAVControls() is called before
        // AVBridge's coroutine sets avControlEnabled = true
        bool hasAVCommands = Mathf.Abs(avSteering) > 0.01f || Mathf.Abs(avThrottle) > 0.01f || Mathf.Abs(avBrake) > 0.01f;
        
        bool commandTraceOwnsControls = (avControlEnabled && avControlPriority) || hasAVCommands;
        if ((avControlEnabled && avControlPriority) || hasAVCommands)
        {
            // Use AV control (either explicitly enabled, or commands detected)
            // If commands detected but not enabled, auto-enable now
            if (hasAVCommands && !avControlEnabled)
            {
                Debug.Log($"[AUTO-ENABLE] CarController: Auto-enabling AV control (received commands: steering={avSteering:F3}, throttle={avThrottle:F3}, brake={avBrake:F3})");
                avControlEnabled = true;
                avControlPriority = true;
            }
            
            steerInput = avSteering;
            throttleInput = avThrottle;
            brakeInput = avBrake;
        }
        else if (!avControlEnabled)
        {
            // Use manual input
            steerInput = moveInput.x;
            throttleInput = moveInput.y;
            brakeInput = 0f; // Manual brake would need separate input
        }
        else
        {
            // AV enabled but not priority - blend or use manual
            steerInput = moveInput.x;
            throttleInput = moveInput.y;
            brakeInput = 0f;
        }

        // Steering actuator slew to reduce oscillation.
        float desiredSteerInput = steerInput;
        float maxSteerDelta = steerSlewRatePerSecond * Time.deltaTime;
        steerInput = Mathf.MoveTowards(lastSteerInput, desiredSteerInput, maxSteerDelta);
        lastSteerInput = steerInput;
        copiedCameraFeedbackDeadline = commandTraceOwnsControls ? pendingCameraFeedbackDeadline : -1;
        commandTrace.CopyInput(commandTraceOwnsControls, Time.timeAsDouble, Time.fixedTimeAsDouble,
                               Time.frameCount, Time.inFixedTimeStep, steerInput, throttleInput, brakeInput);

        if (AppliedIndication.EverRequested || responseNoRequestControl != null) AppliedIndication.CopyInput(commandTraceOwnsControls);
        UpdateGroundTruthCache();
    }

    public bool WheelPhysicsReady => useWheelColliders && wheelCollidersReady && !forceFallbackActive;

    private void FixedUpdate()
    {
        if (logFixedUpdateGapSummary && fixedUpdateGapSummaryFrames > 0)
        {
            float realtimeNow = Time.realtimeSinceStartup;
            if (lastFixedUpdateRealtime > 0f)
            {
                float gap = realtimeNow - lastFixedUpdateRealtime;
                fixedUpdateGapCount += 1;
                fixedUpdateGapSum += gap;
                if (gap > fixedUpdateGapMax)
                {
                    fixedUpdateGapMax = gap;
                }

                if (fixedUpdateGapCount >= fixedUpdateGapSummaryFrames)
                {
                    float avgGap = fixedUpdateGapSum / Mathf.Max(1, fixedUpdateGapCount);
                    Debug.Log(
                        $"[UNITY FIXED GAP] max={fixedUpdateGapMax:F4}s avg={avgGap:F4}s " +
                        $"frames={fixedUpdateGapCount} frame={Time.frameCount} time={Time.time:F3}"
                    );
                    fixedUpdateGapCount = 0;
                    fixedUpdateGapSum = 0f;
                    fixedUpdateGapMax = 0f;
                }
            }
            lastFixedUpdateRealtime = realtimeNow;
        }

        // One-shot: compute dynamic model geometry from Rigidbody after first physics step
        if (wheelCollidersReady && !_dynamicModelParamsReady)
        {
            ComputeDynamicModelParams();
        }

        // Update position tracking for teleportation detection (even in physics mode)
        if (rb != null)
        {
            Vector3 currentPosition = rb.position;
            float timeSinceLastPosition = Time.time - lastPositionTime;
            
            // Check for large position jumps in physics mode too (could indicate Unity pause/resume)
            if (timeSinceLastPosition > 0.1f && lastPositionTime > 0) // More than 100ms gap and not first frame
            {
                float positionChange = Vector3.Distance(currentPosition, lastPosition);
                if (positionChange > MAX_TELEPORT_DISTANCE)
                {
                    Debug.LogWarning($"CarController: Large position change detected in physics mode: " +
                                   $"{positionChange:F2}m over {timeSinceLastPosition:F3}s. " +
                                   $"Unity may have paused/resumed.");
                }

                if (logProfilerOnHitch && timeSinceLastPosition > hitchThresholdSeconds)
                {
                    LogProfilerSnapshot($"HITCH (dt={timeSinceLastPosition:F3}s)", positionChange);
                }
            }

            // Also log based on Unity's reported deltaTime (captures stalls even if position doesn't move)
            if (logProfilerOnHitch && Time.deltaTime > hitchThresholdSeconds)
            {
                float positionChangeForDelta = Vector3.Distance(currentPosition, lastPosition);
                LogProfilerSnapshot($"HITCH_DELTA (dt={Time.deltaTime:F3}s)", positionChangeForDelta);
            }

            if (logProfilerOnHitch && Time.frameCount - lastProfilerLogFrame >= periodicProfilerLogFrames)
            {
                lastProfilerLogFrame = Time.frameCount;
                LogProfilerSnapshot("Periodic", 0.0f);
            }
            
            // Update tracking (but don't update if we're about to teleport in GT mode)
            // GT mode will update this after checking teleport distance
            if (!groundTruthMode)
            {
                lastPosition = currentPosition;
                lastPositionTime = Time.time;
            }
        }
        
        ApplyControls();
        UpdateChassisGroundTelemetry();
    }

    private void UpdateGroundTruthCache()
    {
        if (!groundTruthMode)
        {
            gtCachedReferenceValid = false;
            return;
        }

        // Cache GroundTruthReporter reference (Update timing) for FixedUpdate application.
        if (cachedGroundTruthReporter == null)
        {
            cachedGroundTruthReporter = GetComponent<GroundTruthReporter>();
            if (cachedGroundTruthReporter == null)
            {
                cachedGroundTruthReporter = FindObjectOfType<GroundTruthReporter>();
            }
        }

        if (cachedGroundTruthReporter != null)
        {
            var (referencePosition, referenceDirection) = cachedGroundTruthReporter.GetCurrentReferencePath();
            if (referenceDirection.sqrMagnitude > 0.01f)
            {
                gtCachedReferencePosition = referencePosition;
                gtCachedReferenceDirection = referenceDirection;
                gtCachedReferenceValid = true;
                gtCachedReferenceTime = Time.time;
            }
        }
    }

    private void ApplyControls()
    {
        forceFallbackActive = false;

        // CRITICAL DEBUG: Log which mode we're using (every 60 frames = ~2 seconds)
        if (Time.frameCount % 60 == 0)
        {
            Debug.Log($"CarController: Mode={((groundTruthMode) ? "GROUND TRUTH (direct velocity)" : "PHYSICS (force-based)")}, " +
                     $"steerInput={steerInput:F3}, throttleInput={throttleInput:F3}, brakeInput={brakeInput:F3}");
        }
        
            if (groundTruthMode)
            {
                // Ground Truth Mode: Direct velocity/position control for precise path following
                // This bypasses physics forces for exact control, perfect for ground truth data collection
                
                // CRITICAL: Check for Unity pause/resume BEFORE applying ground truth controls
                // Unity pause causes Time.time to pause, but when it resumes, there's a large time gap
                // We need to detect this and prevent teleportation
                float currentTime = Time.time;
                float timeSinceLastUpdate = currentTime - lastPositionTime;
                
                // If time gap is large (>0.1s), Unity likely paused/resumed
                // In this case, we should NOT apply ground truth controls immediately
                // Instead, keep the car at its current position to prevent teleportation
                if (timeSinceLastUpdate > 0.1f && lastPositionTime > 0)
                {
                    Debug.LogWarning($"CarController: Large time gap detected ({timeSinceLastUpdate:F3}s) in ground truth mode. " +
                                   $"Unity may have paused. Skipping ground truth update to prevent teleportation.");
                    // Don't update position - keep car where it is
                    // Update lastPositionTime to current time to reset the check
                    lastPositionTime = currentTime;
                    return; // Skip ground truth controls this frame
                }
                
                ApplyGroundTruthControls();
            }
        else
        {
            // Normal Mode: Physics-based control for realistic car behavior
            // This emulates real-world car physics with forces, suitable for AV stack testing
            // If AV control is enabled but commands are stale, apply safe fallback
            if (avControlEnabled && !groundTruthMode)
            {
                float commandAge = Time.time - lastAvCommandTime;
                if (commandAge > maxCommandAgeSeconds)
                {
                    commandTrace.SuppressPhysics();
                    avSteering = 0f;
                    avThrottle = 0f;
                    avBrake = Mathf.Clamp01(staleCommandBrake);
                    steerInput = avSteering;
                    throttleInput = avThrottle;
                    brakeInput = avBrake;
                }
            }
            ApplyPhysicsControls();
        }
    }

    private void LogProfilerSnapshot(string reason, float positionChange)
    {
        long gcReserved = 0;
        long gcUsed = 0;
#if ENABLE_PROFILER
        gcReserved = Profiler.GetTotalReservedMemoryLong();
        gcUsed = Profiler.GetTotalAllocatedMemoryLong();
#endif
        long managedBytes = System.GC.GetTotalMemory(false);
        Debug.Log(
            $"[PROFILER] {reason} | frame={Time.frameCount} time={Time.time:F3}s " +
            $"posJump={positionChange:F2}m | " +
            $"gcReserved={gcReserved / (1024 * 1024)}MB gcUsed={gcUsed / (1024 * 1024)}MB " +
            $"managed={managedBytes / (1024 * 1024)}MB " +
            $"dt={Time.deltaTime:F4} sdt={Time.smoothDeltaTime:F4} udt={Time.unscaledDeltaTime:F4} " +
            $"timescale={Time.timeScale:F2}"
        );
    }
    
    private void ApplyGroundTruthControls()
    {
        // NEW APPROACH: Direct path positioning instead of control commands
        // This eliminates all control errors - car is always exactly on the path!
        // The car moves at constant speed along the path, just like the ground truth reference!
        
        // PERFORMANCE: Cache GroundTruthReporter reference to avoid FindObjectOfType() every frame
        // FindObjectOfType() is VERY expensive (searches entire scene)
        if (cachedGroundTruthReporter == null)
        {
            cachedGroundTruthReporter = GetComponent<GroundTruthReporter>();
            if (cachedGroundTruthReporter == null)
            {
                // Fallback: search for it in the scene (only once, then cache)
                cachedGroundTruthReporter = FindObjectOfType<GroundTruthReporter>();
            }
        }
        GroundTruthReporter gtReporter = cachedGroundTruthReporter;
        
        if (gtReporter != null)
        {
            // Get the current reference position and direction on the path
            Vector3 referencePosition;
            Vector3 referenceDirection;
            if (gtCachedReferenceValid && (Time.time - gtCachedReferenceTime) < 0.2f)
            {
                referencePosition = gtCachedReferencePosition;
                referenceDirection = gtCachedReferenceDirection;
            }
            else
            {
                // If cache is stale, skip this physics tick to avoid jitter from Update/FixedUpdate mismatch.
                return;
            }
            
            if (referenceDirection.sqrMagnitude > 0.01f)
            {
                // CRITICAL FIX: Prevent large teleportations (e.g., after Unity pause/resume)
                // If the car would teleport more than MAX_TELEPORT_DISTANCE, reject it and keep current position
                // This prevents the car from jumping when Unity pauses and the reference path advances
                Vector3 currentPosition = rb.position;
                float teleportDistance = Vector3.Distance(currentPosition, referencePosition);
                float timeSinceLastPosition = Time.time - lastPositionTime;
                
                // Check for large time gap FIRST (indicates Unity pause/resume)
                // This is more reliable than just checking distance, as Unity pause causes time gaps
                bool isLargeTimeGap = timeSinceLastPosition > 0.1f && lastPositionTime > 0;
                bool isLargeTeleport = teleportDistance > MAX_TELEPORT_DISTANCE;
                
                // Reject teleportation if either condition is met
                if (isLargeTimeGap || isLargeTeleport)
                {
                    // Large teleportation or time gap detected - likely due to Unity pause/resume
                    // Instead of teleporting, keep the car where it is and log a warning
                    
                    Debug.LogError($"CarController: ⚠️ LARGE TELEPORTATION REJECTED!");
                    Debug.LogError($"  Current position: {currentPosition}");
                    Debug.LogError($"  Reference position: {referencePosition}");
                    Debug.LogError($"  Teleport distance: {teleportDistance:F2}m (max allowed: {MAX_TELEPORT_DISTANCE}m)");
                    Debug.LogError($"  Time since last position: {timeSinceLastPosition:F3}s");
                    if (isLargeTimeGap)
                    {
                        Debug.LogError($"  ⚠️ LARGE TIME GAP DETECTED - Unity likely paused/resumed!");
                    }
                    Debug.LogError($"  Car will stay at current position to prevent teleportation.");
                    
                    // Keep car at current position instead of teleporting
                    // The car will continue from where it was, not jump ahead
                    // This prevents perception failures from sudden position changes
                    referencePosition = currentPosition; // Use current position instead
                    
                    // Reset lastPositionTime to current time to prevent repeated warnings
                    // But only if this is a time gap (not just a distance check)
                    if (isLargeTimeGap)
                    {
                        lastPositionTime = Time.time;
                    }
                }
                
                // In GT mode use direct position assignment for deterministic path progression.
                // Add ride height offset so camera perspective matches physics-based AV mode
                // (WheelCollider suspension lifts the chassis ~0.30m above road surface).
                rb.position = referencePosition + new Vector3(0, 0.30f, 0);
                
                // Update last position tracking
                lastPosition = rb.position;
                lastPositionTime = Time.time;
                
                Vector3 orientationDirection = referenceDirection.normalized;
                bool usedRoadFrame = false;
                bool rejectedRoadFrameHop = false;
                float roadFrameHeadingDeg = HeadingDegFromDirection(orientationDirection);
                float referenceHeadingDeg = HeadingDegFromDirection(referenceDirection);
                float roadVsRefDeltaDeg = 0f;
                if (gtRotationFromRoadFrame && gtReporter != null)
                {
                    // Use reference-progress road tangent for stable GT heading.
                    if (gtReporter.TryGetReferencePathDirection(out Vector3 roadFrameDirection))
                    {
                        Vector3 referenceDir = referenceDirection.normalized;
                        Vector3 lastDir = gtLastValidRoadFrameDirection.sqrMagnitude > 0.01f
                            ? gtLastValidRoadFrameDirection.normalized
                            : referenceDir;

                        float roadDeltaDeg = Vector3.Angle(lastDir, roadFrameDirection);
                        float refDeltaDeg = Vector3.Angle(lastDir, referenceDir);
                        roadVsRefDeltaDeg = Vector3.Angle(referenceDir, roadFrameDirection);

                        // If closest-point tangent jumps sharply while reference tangent remains smooth,
                        // treat it as a nearest-point alias and keep continuity with reference tangent.
                        bool rejectRoadFrameHop = roadDeltaDeg > 1.5f && refDeltaDeg < roadDeltaDeg;
                        rejectedRoadFrameHop = rejectRoadFrameHop;
                        usedRoadFrame = !rejectRoadFrameHop;
                        orientationDirection = rejectRoadFrameHop ? referenceDir : roadFrameDirection;
                        gtLastValidRoadFrameDirection = orientationDirection;
                        roadFrameHeadingDeg = HeadingDegFromDirection(roadFrameDirection);
                    }
                    else if (gtLastValidRoadFrameDirection.sqrMagnitude > 0.01f)
                    {
                        // Keep heading source consistent when road-frame lookup blips.
                        orientationDirection = gtLastValidRoadFrameDirection;
                        usedRoadFrame = true;
                        roadFrameHeadingDeg = HeadingDegFromDirection(gtLastValidRoadFrameDirection);
                        roadVsRefDeltaDeg = Vector3.Angle(referenceDirection.normalized, gtLastValidRoadFrameDirection.normalized);
                    }
                }

                // Set rotation to match selected orientation direction unless explicitly disabled for experiment.
                if (!gtDisableMoveRotation)
                {
                    float currentHeadingDeg = HeadingDegFromDirection(transform.forward);
                    float inputHeadingDeg = HeadingDegFromDirection(orientationDirection);
                    gtRotationAppliedDeltaDeg = Mathf.Abs(Mathf.DeltaAngle(currentHeadingDeg, inputHeadingDeg));
                    gtRotationInputHeadingDeg = inputHeadingDeg;
                    Quaternion targetRotation = Quaternion.LookRotation(orientationDirection, Vector3.up);
                    rb.rotation = targetRotation;
                }
                else
                {
                    gtRotationAppliedDeltaDeg = 0f;
                    gtRotationInputHeadingDeg = HeadingDegFromDirection(orientationDirection);
                }
                gtRotationDebugValid = true;
                gtRotationUsedRoadFrame = usedRoadFrame;
                gtRotationRejectedRoadFrameHop = rejectedRoadFrameHop;
                gtRotationReferenceHeadingDeg = referenceHeadingDeg;
                gtRotationRoadFrameHeadingDeg = roadFrameHeadingDeg;
                gtRotationRoadVsRefDeltaDeg = roadVsRefDeltaDeg;
                
                // Keep translational motion from reference path direction; rotation experiment only affects heading.
                if (!rb.isKinematic)
                {
                    rb.linearVelocity = referenceDirection.normalized * groundTruthSpeed;
                }
                else
                {
                    rb.linearVelocity = Vector3.zero;
                }
                rb.angularVelocity = Vector3.zero;
                
                return; // Success - car is now directly on the path!
            }
            else
            {
                // CRITICAL: Reference direction is zero or too small - this should not happen!
                // Log error to help diagnose issue
                if (Time.frameCount % 60 == 0) // Log every ~2 seconds to avoid spam
                {
                    Debug.LogError($"CarController: Ground truth reference direction is zero! " +
                                 $"position={referencePosition}, direction={referenceDirection}, " +
                                 $"sqrMagnitude={referenceDirection.sqrMagnitude}. " +
                                 $"Falling back to steering-based control (car will veer off!).");
                }
            }
        }
        else
        {
            // GroundTruthReporter not found - log error
            if (Time.frameCount % 60 == 0) // Log every ~2 seconds to avoid spam
            {
                Debug.LogError("CarController: GroundTruthReporter not found! Cannot apply ground truth controls.");
            }
        }
        
        // FALLBACK: Original direct velocity control if we can't access path directly
        // This maintains backward compatibility
        float steerAngle = steerInput * maxSteerAngle;
        Quaternion rotation = Quaternion.Euler(0, steerAngle * Time.fixedDeltaTime, 0);
        rb.MoveRotation(rb.rotation * rotation);
        
        float targetSpeed = throttleInput * groundTruthSpeed;
        if (brakeInput > 0.01f)
        {
            targetSpeed = 0f;
        }
        
        Vector3 forwardDirection = transform.forward;
        rb.linearVelocity = forwardDirection * targetSpeed;
        rb.angularVelocity = Vector3.zero;
    }
    
    private void ApplyPhysicsControls()
    {
        // CRITICAL: Reset drag at the START of each frame to prevent lingering drag from previous frames
        // This ensures drag is always 0 unless we explicitly set it for braking
        // Unity might have default drag values or drag might persist from previous frames
        rb.linearDamping = 0f;
        _brakeAccelAppliedMps2 = 0f;   // 0 unless the deceleration-request brake applies something below

        // Startup parking brake: hold the car stationary until AVBridge receives the first
        // Python control command (driveStartTime >= 0).  Without this, the car drifts ~8m
        // backward during the ~29s PyTorch model-loading window, enlarging the initial gap
        // and causing a large ACC transient.
        // NOTE: Only apply wheel brake torque — do NOT zero linearVelocity or set high
        // linearDamping, which prevents the suspension from settling and leaves only 2
        // wheels grounded.  The road is flat so brake torque alone holds the car.
        if (parkingBrakeHeld)
        {
            if (wheelCollidersReady)
            {
                frontLeftWheel.motorTorque  = 0f;
                frontRightWheel.motorTorque = 0f;
                rearLeftWheel.motorTorque   = 0f;
                rearRightWheel.motorTorque  = 0f;
                frontLeftWheel.brakeTorque  = maxBrakeTorque;
                frontRightWheel.brakeTorque = maxBrakeTorque;
                rearLeftWheel.brakeTorque   = maxBrakeTorque;
                rearRightWheel.brakeTorque  = maxBrakeTorque;
            }
            else
            {
                // Force-fallback path: use damping only (no velocity zeroing).
                rb.linearDamping = 5f;
            }
            return;
        }

        // CRITICAL FIX: Reduce steering when speed is very low to prevent spinning in place
        // When speed < 0.1 m/s, high steering causes car to spin instead of move forward
        // Reduce steering proportionally to allow forward movement
        Vector3 currentVelocity = rb.linearVelocity;
        float currentSpeed = currentVelocity.magnitude;
        bool wheelPathReady = useWheelColliders && wheelCollidersReady;
        bool wheelPathUnavailable = useWheelColliders && !wheelCollidersReady;
        forceFallbackActive = wheelPathUnavailable && allowForceFallbackIfWheelCollidersUnavailable;
        if (wheelPathUnavailable && !allowForceFallbackIfWheelCollidersUnavailable)
        {
            if (Time.frameCount % 30 == 0)
            {
                Debug.LogError(
                    "CarController: Wheel colliders unavailable in physics mode; entering fail-safe stop " +
                    "(force fallback disabled)."
                );
            }
            // Fail-safe behavior: hold steering neutral, no throttle, strong damping.
            desiredSteerAngle = 0.0f;
            steeringAngleActual = 0.0f;
            lastThrottleApplied = 0.0f;
            rb.linearDamping = 8.0f;
            rb.linearVelocity = Vector3.Lerp(rb.linearVelocity, Vector3.zero, 0.35f);
            return;
        }
        
        if (cameraFeedbackDeadline.Apply(copiedCameraFeedbackDeadline, Time.fixedTimeAsDouble,
                                         ref steerInput, ref throttleInput, ref brakeInput))
        {
            lastSteerInput = steerInput;
            commandTrace.MarkFeedbackExpired(Time.timeAsDouble, Time.fixedTimeAsDouble, Time.frameCount,
                                             Time.inFixedTimeStep, steerInput, throttleInput, brakeInput);
        }
        commandTrace.UsePhysics(Time.timeAsDouble, Time.fixedTimeAsDouble, Time.frameCount,
                                Time.inFixedTimeStep, steerInput, throttleInput, brakeInput);
        if (AppliedIndication.EverRequested || responseNoRequestControl != null)
            AppliedIndication.UsePhysics(commandTrace.PhysicsSourceAvailable,Time.fixedTimeAsDouble,Time.frameCount,
                observeInactiveControlSource:responseNoRequestControl != null);
        float adjustedSteerInput = steerInput;
        if (currentSpeed < 0.1f && Mathf.Abs(steerInput) > 0.3f)
        {
            // At very low speed, reduce steering to allow forward movement
            // Scale steering from 0.3 to 0.0 as speed approaches 0
            float steeringReduction = Mathf.Clamp01(currentSpeed / 0.1f); // 0 at speed=0, 1 at speed=0.1
            float maxSteeringAtLowSpeed = 0.3f; // Maximum steering when speed is very low
            float steeringScale = maxSteeringAtLowSpeed + (1.0f - maxSteeringAtLowSpeed) * steeringReduction;
            adjustedSteerInput = steerInput * steeringScale;
            
            if (Time.frameCount % 60 == 0)
            {
                Debug.Log($"CarController: Reducing steering from {steerInput:F3} to {adjustedSteerInput:F3} at low speed ({currentSpeed:F3} m/s) to allow forward movement");
            }
        }
        
        float steerAngle;
        if (disableSteeringActuator)
        {
            desiredSteerAngle = adjustedSteerInput * maxSteerAngle;
            steeringAngleActual = desiredSteerAngle;
            steerAngle = steeringAngleActual;
        }
        else
        {
            float maxSteerAtSpeed = Mathf.Lerp(
                maxSteerAngleLowSpeed,
                maxSteerAngleHighSpeed,
                Mathf.InverseLerp(0f, maxSteerAngleFullSpeed, currentSpeed)
            );
            maxSteerAtSpeedDegCurrent = maxSteerAtSpeed;
            desiredSteerAngle = adjustedSteerInput * maxSteerAtSpeed;
            float actuatorAlpha = steeringTimeConstant > 0.0f
                ? Time.fixedDeltaTime / (steeringTimeConstant + Time.fixedDeltaTime)
                : 1.0f;
            float filteredSteerAngle = Mathf.Lerp(steeringAngleActual, desiredSteerAngle, actuatorAlpha);
            float maxSteerDelta = steeringRateLimitDegPerSec * Time.fixedDeltaTime;
            steeringAngleActual = Mathf.MoveTowards(steeringAngleActual, filteredSteerAngle, maxSteerDelta);
            steerAngle = steeringAngleActual;
        }
        if (!wheelPathReady)
        {
            // Steering - rotate around Y axis only (horizontal steering)
            Quaternion rotation = Quaternion.Euler(0, steerAngle * Time.fixedDeltaTime, 0);
            rb.MoveRotation(rb.rotation * rotation);
        }
        else if (!wheelOrientationLogged)
        {
            wheelOrientationLogged = true;
            LogWheelOrientation("FrontLeft", frontLeftWheel);
            LogWheelOrientation("FrontRight", frontRightWheel);
            LogWheelOrientation("RearLeft", rearLeftWheel);
            LogWheelOrientation("RearRight", rearRightWheel);
            Vector3 carFwd = transform.forward.normalized;
            Vector3 carRight = transform.right.normalized;
            Debug.Log(
                $"CarOrientation: forward=({carFwd.x:F3},{carFwd.y:F3},{carFwd.z:F3}) " +
                $"right=({carRight.x:F3},{carRight.y:F3},{carRight.z:F3})"
            );
        }

        // Braking and friction
        // FIXED: More aggressive braking with direct velocity reduction
        // Note: currentSpeed and currentVelocity already calculated above for steering adjustment
        // No need to recalculate - they're already set
        
        // CRITICAL: Unity-side speed prevention - check BEFORE applying forces
        // This prevents overshoot when Python control loop is slower than physics timestep
        float effectiveThrottle = throttleInput;
        if (brakeInput > 0.02f)
        {
            // Avoid throttle+brake overlap to prevent jerk spikes.
            effectiveThrottle = 0f;
        }
        
        float effectiveMaxSpeed = (speedLimit > 0.0f) ? speedLimit : maxSpeed;
        if (speedPreventionBandEnabled)
        {
            // Legacy soft governor (T-UNITY-SPEED-PREVENTION-BAND) — off by default since 2026-11-08; see the field comment.
            if (currentSpeed > effectiveMaxSpeed * speedPreventionThreshold)
            {
                // Reduce throttle input to prevent further acceleration
                effectiveThrottle = throttleInput * speedPreventionThrottleFactor;
            }
            if (currentSpeed > effectiveMaxSpeed * speedPreventionCutoff)
            {
                // Almost at limit - cut throttle completely
                effectiveThrottle = 0.0f;
            }
        }

        // Apply throttle slew limiting to avoid step inputs causing jerk spikes
        float desiredThrottle = effectiveThrottle;
        float maxDelta = throttleSlewRatePerSecond * Time.fixedDeltaTime;
        float smoothedThrottle = Mathf.MoveTowards(lastThrottleApplied, desiredThrottle, maxDelta);
        lastThrottleApplied = smoothedThrottle;
        _throttleEffectiveApplied = smoothedThrottle;   // what the wheels get (band × slew); ≈ throttleInput on the 2026-11-08 player

        // DEBUG: Log throttle values to diagnose why car isn't moving
        if (Time.frameCount % 60 == 0) // Log every 60 frames (~2 seconds at 30fps)
        {
            Debug.Log($"CarController: throttleInput={throttleInput:F3}, brakeInput={brakeInput:F3}, currentSpeed={currentSpeed:F3} m/s, effectiveThrottle={effectiveThrottle:F3}, smoothedThrottle={smoothedThrottle:F3}, motorForce={motorForce:F1}");
        }
        
        if (wheelPathReady)
        {
            float motorTorque = smoothedThrottle * maxMotorTorque;
            // Legacy: brakeInput·maxBrakeTorque per wheel (locks at any input below ~9 m/s — see brakeAsDecelRequest).
            // Deceleration request: wheels run free while moving; wheel torque only holds the car at standstill.
            float brakeTorque;
            if (brakeAsDecelRequest)
            {
                brakeTorque = (brakeInput > 0f && currentSpeed <= brakeHoldSpeed) ? maxBrakeTorque : 0f;
            }
            else
            {
                brakeTorque = brakeInput * maxBrakeTorque;
            }
            frontLeftWheel.steerAngle = steerAngle;
            frontRightWheel.steerAngle = steerAngle;
            frontLeftWheel.motorTorque = motorTorque;
            frontRightWheel.motorTorque = motorTorque;
            rearLeftWheel.motorTorque = motorTorque;
            rearRightWheel.motorTorque = motorTorque;
            frontLeftWheel.brakeTorque = brakeTorque;
            frontRightWheel.brakeTorque = brakeTorque;
            rearLeftWheel.brakeTorque = brakeTorque;
            rearRightWheel.brakeTorque = brakeTorque;
            if (brakeAsDecelRequest && brakeInput > 0f && currentSpeed > brakeHoldSpeed)
            {
                // brakeInput·brakeDecelMax m/s² against the velocity, mass-independent (ForceMode.Acceleration, like
                // motorForce). Clamped so one fixed step can never reverse the car. Gravity still acts separately, so on a
                // grade a = −brakeInput·brakeDecelMax − g·sin(θ): exactly the harness plant (tests/acc_closedloop_harness.py).
                float decelRequest = Mathf.Clamp01(brakeInput) * brakeDecelMax;
                decelRequest = Mathf.Min(decelRequest, currentSpeed / Time.fixedDeltaTime);
                rb.AddForce(-currentVelocity.normalized * decelRequest, ForceMode.Acceleration);
                _brakeAccelAppliedMps2 = -decelRequest;
            }
            if (logWheelColliderDebug && Time.frameCount % 60 == 0)
            {
                Debug.Log(
                    $"WheelColliders: grounded FL={frontLeftWheel.isGrounded} FR={frontRightWheel.isGrounded} " +
                    $"RL={rearLeftWheel.isGrounded} RR={rearRightWheel.isGrounded}, " +
                    $"motorTorque={motorTorque:F1}, brakeTorque={brakeTorque:F1}"
                );
            }
        }
        else if (Mathf.Abs(smoothedThrottle) > 0.01f)
        {
            // CRITICAL: Wake up Rigidbody if it's sleeping (sleeping Rigidbody doesn't respond to forces!)
            if (rb.IsSleeping())
            {
                rb.WakeUp();
                if (Time.frameCount % 60 == 0)
                {
                    Debug.Log($"CarController: Woke up sleeping Rigidbody (throttle={smoothedThrottle:F3})");
                }
            }

            float minEffectiveThrottle = 0.6f; // Minimum throttle to overcome static friction
            float actualThrottle = smoothedThrottle;
            if (currentSpeed < 0.1f && smoothedThrottle > 0.01f && smoothedThrottle < minEffectiveThrottle)
            {
                actualThrottle = minEffectiveThrottle;
                if (Time.frameCount % 60 == 0)
                {
                    Debug.Log($"CarController: Boosting throttle from {smoothedThrottle:F3} to {actualThrottle:F3} to overcome static friction (speed={currentSpeed:F3} m/s, steering={steerInput:F3})");
                }
            }

            rb.WakeUp();

            Vector3 forwardForce = transform.forward * actualThrottle * motorForce;
            rb.AddForce(forwardForce, ForceMode.Acceleration);

            if (currentSpeed < 0.1f || Time.frameCount % 60 == 0)
            {
                Vector3 currentVel = rb.linearVelocity;
                Debug.Log($"CarController: Applied force = {forwardForce.magnitude:F2} m/s² (throttle={actualThrottle:F3} * motorForce={motorForce:F1}), " +
                         $"velocity=({currentVel.x:F3}, {currentVel.y:F3}, {currentVel.z:F3}), speed={currentVel.magnitude:F3} m/s, " +
                         $"isSleeping={rb.IsSleeping()}, drag={rb.linearDamping:F2}, constraints={rb.constraints}");
            }
        }
        
        // CRITICAL: Wake up Rigidbody if braking (might be sleeping)
        if (brakeInput > 0 && rb.IsSleeping())
        {
            rb.WakeUp();
        }
        
        if (!wheelPathReady)
        {
            if (brakeInput > 0)
            {
                // Cap brake to avoid aggressive physics spikes
                float brakeApplied = Mathf.Min(brakeInput, 0.2f);

                // Increase linear damping for braking, but keep it gentle to avoid spikes
                rb.linearDamping = brakeApplied * 5f;
            }
            else
            {
                // CRITICAL: Reset damping to 0 when not braking (allows car to coast)
                // This MUST be done every frame to prevent drag from persisting
                rb.linearDamping = 0f;
                
                // Also ensure old 'drag' property is reset (for compatibility)
            #if !UNITY_2021_1_OR_NEWER
            rb.drag = 0f;
            #endif
            }
        }
        
        // Braking safety backstop: if Python is commanding strong brake but speed is still
        // rising (WheelCollider brake torque ineffective — e.g. wheels not grounded or friction
        // saturated), apply direct velocity reduction as a last resort. Without this, the car
        // accelerates uncontrollably to the track speed limit (e.g. 29 m/s) while Python's
        // brake command has no effect.
        currentVelocity = rb.linearVelocity;
        currentSpeed = currentVelocity.magnitude;
        // Legacy path only: under brakeAsDecelRequest the request above IS the deceleration; stacking this would double it.
        if (!brakeAsDecelRequest && brakeInput > 0.3f && effectiveThrottle < 0.01f && currentSpeed > 1.0f)
        {
            // Apply direct deceleration proportional to brake input
            // At brakeInput=1.0: decelerate at ~5 m/s² (strong but not jarring)
            float decelRate = brakeInput * 5.0f * Time.fixedDeltaTime;
            float newSpeed = Mathf.Max(0.0f, currentSpeed - decelRate);
            rb.linearVelocity = currentVelocity.normalized * newSpeed;
            currentVelocity = rb.linearVelocity;
            currentSpeed = newSpeed;
        }

        // Hard speed limit - cap velocity at the END after all forces are applied.
        // This ensures the limit is enforced regardless of any forces applied earlier.
        // Recorded per frame (speedClampActive / speedClampCutMps): the clamp is the one plant-side limit and must be auditable —
        // it should fire only at a posted-limit step the stack's odometer has not reached yet (T-UNITY-SPEED-PREVENTION-BAND).
        _speedClampActive = 0;
        _speedClampCutMps = 0f;
        if (currentSpeed > effectiveMaxSpeed)
        {
            _speedClampActive = 1;
            _speedClampCutMps = currentSpeed - effectiveMaxSpeed;
            rb.linearVelocity = currentVelocity.normalized * effectiveMaxSpeed;
        }

        // Diagnostics: detect sudden speed drops (physics discontinuities/collisions)
        if (logSpeedDropEvents)
        {
            float now = Time.time;
            float dt = (lastPhysicsTime > 0f) ? (now - lastPhysicsTime) : Time.fixedDeltaTime;
            if (dt > 0f)
            {
                float speedDrop = lastPhysicsSpeed - currentSpeed;
                float accel = speedDrop / dt; // positive when slowing
                if (speedDrop >= speedDropThreshold || accel >= speedDropAccelThreshold)
                {
                    string collisionNote = (lastCollisionTime > 0f && (now - lastCollisionTime) < 0.5f)
                        ? $" recentCollision=({lastCollisionInfo})"
                        : "";
                    Debug.LogWarning(
                        $"[SPEED_DROP] frame={Time.frameCount} dt={dt:F4}s " +
                        $"speed={currentSpeed:F2}m/s drop={speedDrop:F2}m/s accel={-accel:F2}m/s^2 " +
                        $"throttle={throttleInput:F3} brake={brakeInput:F3} " +
                        $"damping={rb.linearDamping:F2}{collisionNote}"
                    );
                }
            }
            lastPhysicsSpeed = currentSpeed;
            lastPhysicsTime = now;
        }
    }

    private void OnCollisionEnter(Collision collision)
    {
        chassisCollisionImpulseMaxNs = Mathf.Max(chassisCollisionImpulseMaxNs, collision.impulse.magnitude);
        if (!logCollisionEvents)
        {
            return;
        }
        float impulseMag = collision.impulse.magnitude;
        float relVel = collision.relativeVelocity.magnitude;
        lastCollisionTime = Time.time;
        lastCollisionInfo = $"{collision.collider.name} impulse={impulseMag:F2} relVel={relVel:F2} contacts={collision.contactCount}";
        Debug.LogWarning($"[COLLISION_ENTER] frame={Time.frameCount} {lastCollisionInfo}");
    }

    private void OnCollisionStay(Collision collision)
    {
        chassisCollisionImpulseMaxNs = Mathf.Max(chassisCollisionImpulseMaxNs, collision.impulse.magnitude);
        if (!logCollisionEvents)
        {
            return;
        }
        if (Time.frameCount % 30 != 0)
        {
            return;
        }
        float impulseMag = collision.impulse.magnitude;
        float relVel = collision.relativeVelocity.magnitude;
        lastCollisionTime = Time.time;
        lastCollisionInfo = $"{collision.collider.name} impulse={impulseMag:F2} relVel={relVel:F2} contacts={collision.contactCount}";
        Debug.LogWarning($"[COLLISION_STAY] frame={Time.frameCount} {lastCollisionInfo}");
    }

    private void OnTriggerEnter(Collider other)
    {
        if (!logCollisionEvents)
        {
            return;
        }
        lastCollisionTime = Time.time;
        lastCollisionInfo = $"{other.name} trigger";
        Debug.LogWarning($"[TRIGGER_ENTER] frame={Time.frameCount} collider={other.name}");
    }

    /// <summary>
    /// Set AV control inputs (called by AVBridge)
    /// </summary>
    public bool TryReleaseCameraParkingBrake(string session, long seq)
    {
        if (!isActiveAndEnabled || !avControlEnabled || !avControlPriority ||
            !parkingBrakeHeld || throttleInput <= 0.05f || brakeInput != 0f ||
            !commandTrace.HasCameraLaunchInput(session, seq, Time.fixedTimeAsDouble + Time.fixedDeltaTime))
            return false;
        parkingBrakeHeld = false;
        return true;
    }

    public void SetReportingRoadContext(string roadId,string trackSha) { commandTrace.SetReportingRoad(roadId,trackSha); }
    public bool TryGetLastControlPhysicsSource(out string session,out long sequence,out double physicsTime)
        =>commandTrace.TryGetLastPhysicsSource(out session,out sequence,out physicsTime);

    public void BindDepartureExperiment(ResponseDepartureExperiment monitor)
    {
        commandTrace.PhysicsInput += monitor.NotePhysicsUse;
    }

    private ResponseNoRequestControl responseNoRequestControl;
    public void BindResponseNoRequestControl(ResponseNoRequestControl control)
    {
        if (control == null || responseNoRequestControl != null || AppliedIndication.EverRequested)
            throw new System.ArgumentException("Native no-request control can only be bound once before any indication");
        responseNoRequestControl = control;
    }

    public void SetAVControls(float steering, float throttle, float brake, string traceSession = "", long traceSeq = 0, double feedbackDeadlinePhysicsS = -1, bool indicationEnabled = false, int indicationTargetLane = -1, int indicationSide = 0, int indicationLaneCount = 0, bool indicationHoldApplied = false)
    {
        if (responseNoRequestControl != null)
            responseNoRequestControl.RequireIndication(indicationEnabled, indicationTargetLane, indicationSide, indicationHoldApplied);
        avSteering = Mathf.Clamp(steering, -1f, 1f);
        avThrottle = Mathf.Clamp(throttle, -1f, 1f);
        avBrake = Mathf.Clamp01(brake);
        lastAvCommandTime = Time.time;
        pendingCameraFeedbackDeadline = feedbackDeadlinePhysicsS;
        AppliedIndication.Receive(indicationEnabled,indicationTargetLane,indicationSide,traceSession,traceSeq,feedbackDeadlinePhysicsS,indicationLaneCount,indicationHoldApplied);
        commandTrace.Receive(traceSession, traceSeq, Time.timeAsDouble, Time.fixedTimeAsDouble,
                             Time.frameCount, Time.inFixedTimeStep, avSteering, avThrottle, avBrake, feedbackDeadlinePhysicsS);
    }
    
    /// <summary>
    /// Enable or disable ground truth mode (direct velocity control for precise path following)
    /// </summary>
    public void SetGroundTruthMode(bool enabled, float speed = 5.0f)
    {
        bool wasEnabled = groundTruthMode;
        groundTruthMode = enabled;
        groundTruthSpeed = speed;
        if (rb != null)
        {
            rb.constraints = enabled
                ? (baseConstraints | RigidbodyConstraints.FreezeRotationY)
                : baseConstraints;
            rb.isKinematic = enabled ? true : baseIsKinematic;
            rb.angularVelocity = Vector3.zero;
        }
        
        // Always log mode changes (not just when enabling)
        if (enabled && !wasEnabled)
        {
            if (cachedGroundTruthReporter == null)
            {
                cachedGroundTruthReporter = GetComponent<GroundTruthReporter>();
                if (cachedGroundTruthReporter == null)
                {
                    cachedGroundTruthReporter = FindObjectOfType<GroundTruthReporter>();
                }
            }
            
            if (cachedGroundTruthReporter != null)
            {
                cachedGroundTruthReporter.ResetTimeBasedReferenceToCar("Ground truth mode enabled");
            }
            else
            {
                Debug.LogWarning("CarController: GroundTruthReporter not found when enabling ground truth mode");
            }
            Debug.Log($"CarController: ✅ Ground Truth Mode ENABLED - Direct velocity control at {speed} m/s");
        }
        else if (!enabled && wasEnabled)
        {
            Debug.Log("CarController: ⚠️ Ground Truth Mode DISABLED - Using physics-based control");
        }
        else if (enabled && wasEnabled && Mathf.Abs(groundTruthSpeed - speed) > 0.1f)
        {
            Debug.Log($"CarController: Ground Truth Mode speed updated: {groundTruthSpeed} → {speed} m/s");
        }
    }

    /// <summary>
    /// Get current vehicle state (for AV stack)
    /// </summary>
    public float GetChassisGroundMinClearanceM() => effectiveChassisGroundMinClearanceM;
    public float GetChassisGroundClearanceM() => chassisGroundClearanceM;
    public float GetChassisGroundPenetrationM() => chassisGroundPenetrationM;
    public bool GetChassisGroundContact() => chassisGroundContact;
    public int GetWheelGroundedCount() => wheelGroundedCount;
    public bool GetWheelCollidersReady() => wheelCollidersReady;
    public bool GetForceFallbackActive() => forceFallbackActive;

    public VehicleState GetVehicleState()
    {
        float actualSteeringAngle = steeringAngleActual;
        if (useWheelColliders && wheelCollidersReady)
        {
            actualSteeringAngle = -(frontLeftWheel.steerAngle + frontRightWheel.steerAngle) * 0.5f;
        }

        // Per-wheel diagnostics
        WheelCollider[] wheels = { frontLeftWheel, frontRightWheel, rearLeftWheel, rearRightWheel };
        float[] _wheelSidewaysSlip = new float[4];
        float[] _wheelForwardSlip = new float[4];
        float[] _wheelContactForce = new float[4];
        float[] _wheelRpm = new float[4];
        float[] _wheelSprungMass = new float[4];
        float[] _wheelContactNormalY = new float[4];
        for (int i = 0; i < 4; i++)
        {
            WheelHit hit;
            if (wheels[i] != null && wheels[i].GetGroundHit(out hit))
            {
                _wheelSidewaysSlip[i] = hit.sidewaysSlip;
                _wheelForwardSlip[i] = hit.forwardSlip;
                _wheelContactForce[i] = hit.force;
                _wheelContactNormalY[i] = hit.normal.y;
            }
            if (wheels[i] != null)
            {
                _wheelRpm[i] = wheels[i].rpm;
                _wheelSprungMass[i] = wheels[i].sprungMass;
            }
        }
        float _wheelSteerAngleActual = -(frontLeftWheel.steerAngle + frontRightWheel.steerAngle) * 0.5f;

        return new VehicleState
        {
            position = transform.position,
            rotation = transform.rotation,
            velocity = rb.linearVelocity,
            angularVelocity = rb.angularVelocity,
            speed = groundTruthMode ? groundTruthSpeed : rb.linearVelocity.magnitude,
            steeringAngle = desiredSteerAngle,
            steeringAngleActual = actualSteeringAngle,
            maxSteerAtSpeedDeg = maxSteerAtSpeedDegCurrent,
            steeringInput = steerInput,
            desiredSteerAngle = desiredSteerAngle,
            motorTorque = throttleInput * motorForce,
            brakeTorque = brakeInput * brakeForce,
            brakeAccelAppliedMps2 = _brakeAccelAppliedMps2,
            throttleEffective = _throttleEffectiveApplied,
            speedClampActive = _speedClampActive,
            speedClampCutMps = _speedClampCutMps,
            tyreSubsteps = wheelCollidersReady ? wheelSubstepsBelowThreshold : 0,
            maxSteerAngle = maxSteerAngle,
            wheelbaseMeters = wheelbaseMeters,
            dynamicModelLf = _dynamicModelLf,
            dynamicModelLr = _dynamicModelLr,
            dynamicModelMass = _dynamicModelMass,
            dynamicModelIz = _dynamicModelIz,
            dynamicModelParamsReady = _dynamicModelParamsReady,
            fixedDeltaTime = Time.fixedDeltaTime,
            unityTime = Time.time,
            physicsClockJson = PhysicsClockTrace.Snapshot("vehicle", -1, rb, true, groundTruthMode),
            commandTraceEventsJson = commandTrace.EventsJson,
            unityFrameCount = Time.frameCount,
            unityDeltaTime = Time.deltaTime,
            unitySmoothDeltaTime = Time.smoothDeltaTime,
            unityUnscaledDeltaTime = Time.unscaledDeltaTime,
            unityTimeScale = Time.timeScale,
            gtRotationDebugValid = gtRotationDebugValid,
            gtRotationUsedRoadFrame = gtRotationUsedRoadFrame,
            gtRotationRejectedRoadFrameHop = gtRotationRejectedRoadFrameHop,
            gtRotationReferenceHeadingDeg = gtRotationReferenceHeadingDeg,
            gtRotationRoadFrameHeadingDeg = gtRotationRoadFrameHeadingDeg,
            gtRotationInputHeadingDeg = gtRotationInputHeadingDeg,
            gtRotationRoadVsRefDeltaDeg = gtRotationRoadVsRefDeltaDeg,
            gtRotationAppliedDeltaDeg = gtRotationAppliedDeltaDeg,
            chassisGroundMinClearanceM = effectiveChassisGroundMinClearanceM,
            chassisGroundEffectiveMinClearanceM = effectiveChassisGroundMinClearanceM,
            chassisGroundClearanceM = chassisGroundClearanceM,
            chassisGroundPenetrationM = chassisGroundPenetrationM,
            chassisGroundContact = chassisGroundContact,
            chassisCollisionImpulseMaxNs = chassisCollisionImpulseMaxNs,
            wheelGroundedCount = wheelGroundedCount,
            wheelCollidersReady = wheelCollidersReady,
            wheelSidewaysSlip = _wheelSidewaysSlip,
            wheelForwardSlip = _wheelForwardSlip,
            wheelContactForce = _wheelContactForce,
            wheelRpm = _wheelRpm,
            wheelSprungMass = _wheelSprungMass,
            wheelContactNormalY = _wheelContactNormalY,
            wheelSteerAngleActual = _wheelSteerAngleActual,
            forceFallbackActive = forceFallbackActive
        };
    }

    private static float HeadingDegFromDirection(Vector3 dir)
    {
        if (dir.sqrMagnitude < 1e-6f)
        {
            return 0f;
        }
        Vector3 n = dir.normalized;
        float heading = Mathf.Atan2(n.x, n.z) * Mathf.Rad2Deg;
        if (heading < 0f)
        {
            heading += 360f;
        }
        return heading;
    }

    private static bool? ParseCommandLineBool(string[] args, string name)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (args[i] == name)
            {
                string value = args[i + 1].Trim().ToLowerInvariant();
                if (value == "true" || value == "1")
                {
                    return true;
                }
                if (value == "false" || value == "0")
                {
                    return false;
                }
                return null;
            }
        }
        return null;
    }

}

/// <summary>
/// Vehicle state data structure for AV stack
/// </summary>
[System.Serializable]
public class VehicleState
{
    public Vector3 position;
    public Quaternion rotation;
    public Vector3 velocity;
    public Vector3 angularVelocity;
    public float speed;
    public float steeringAngle;
    public float steeringAngleActual;
    public float maxSteerAtSpeedDeg;  // Unity's max steer at the current speed (deg) — the plant's normalization full-scale
    public float steeringInput;
    public float desiredSteerAngle;
    public float motorTorque;
    public float brakeTorque;
    public float brakeAccelAppliedMps2;   // ≤ 0: acceleration the deceleration-request brake applied this FixedUpdate (0 on the legacy path) — the recording's arm key for T-ACC-BRAKE-ACTUATOR-SATURATION
    public float throttleEffective;       // throttle the wheels got this FixedUpdate (after the legacy band and the slew); absent on players before 2026-11-08 — the arm key for T-UNITY-SPEED-PREVENTION-BAND
    public int speedClampActive;          // 1 when the hard velocity clamp fired this FixedUpdate
    public float speedClampCutMps;        // speed removed by the clamp this FixedUpdate (≥ 0)
    public int tyreSubsteps;              // WheelCollider sub-steps per physics step below the threshold (0 = legacy single-step player) — the arm key for T-UNITY-SPEED-SIGNAL-NOISE-5-7MPS
    public float maxSteerAngle = 35f;
    public float wheelbaseMeters = 2.5f;
    // Dynamic bicycle model geometry (from Rigidbody + WheelColliders)
    public float dynamicModelLf = 0.0f;
    public float dynamicModelLr = 0.0f;
    public float dynamicModelMass = 0.0f;
    public float dynamicModelIz = 0.0f;
    public bool dynamicModelParamsReady = false;
    public float fixedDeltaTime = 0.02f;
    public float unityTime = 0.0f;
    public string physicsClockJson = "";
    public string commandTraceEventsJson = "";
    public int unityFrameCount = 0;
    public float unityDeltaTime = 0.0f;
    public float unitySmoothDeltaTime = 0.0f;
    public float unityUnscaledDeltaTime = 0.0f;
    public float unityTimeScale = 1.0f;
    // GT rotation input telemetry (exact values used to construct target rotation).
    public bool gtRotationDebugValid = false;
    public bool gtRotationUsedRoadFrame = false;
    public bool gtRotationRejectedRoadFrameHop = false;
    public float gtRotationReferenceHeadingDeg = 0.0f;
    public float gtRotationRoadFrameHeadingDeg = 0.0f;
    public float gtRotationInputHeadingDeg = 0.0f;
    public float gtRotationRoadVsRefDeltaDeg = 0.0f;
    public float gtRotationAppliedDeltaDeg = 0.0f;
    // Bridge correlation fields (set by AVBridge before send)
    public int requestId = 0;
    public float unitySendRealtime = 0.0f; // Time.realtimeSinceStartup at send time
    public long unitySendUtcMs = 0; // UTC epoch ms at send time
    public string syncPacketKey = "";
    public int syncPacketCameraFrameId = -1;
    public int syncPacketCameraUnityFrameCount = -1;
    public float syncPacketCameraTimestamp = -1.0f;
    public string syncPacketSourceBundleCloseReason = "";
    public float syncPacketSourceBundleDeadlineMs = 0.0f;
    public float syncPacketSourceBundleAgeMs = 0.0f;
    public int syncPacketSourceBundleInflightCount = 0;
    public bool syncPacketSourceVehicleStateBuilt = false;
    public bool syncPacketSourceVehicleStateEnqueued = false;
    public bool syncPacketSourceVehicleStateSent = false;
    public bool syncPacketSourceCameraRequested = false;
    public bool syncPacketSourceCameraRequestAttempted = false;
    public bool syncPacketSourceCameraRequestAccepted = false;
    public string syncPacketSourceCameraRequestRejectedReason = "";
    public string syncPacketSourceCameraRequestSkippedReason = "";
    public string syncPacketSourceCameraRequestDispositionCode = "";
    public float syncPacketSourceCameraRequestAttemptAgeMs = 0.0f;
    public float syncPacketSourceCameraRequestAcceptAgeMs = 0.0f;
    public int syncPacketSourceCameraRequestQueueDepth = 0;
    public bool syncPacketSourceCameraSent = false;
    public bool syncPacketSourceBundleAbortedBeforeVehicleSend = false;
    public string syncPacketSourceBundleAbortReason = "";
    public bool syncPacketSourceVehicleSendBlockedByCameraRequest = false;
    public bool syncPacketSourceSupersededBeforeSend = false;
    
    // Ground truth lane line positions (optional, set by GroundTruthReporter)
    // These represent the painted lane line markings, not the drivable lanes
    public float groundTruthLeftLaneLineX = 0f;  // Left lane line (painted marking) position
    public float groundTruthRightLaneLineX = 0f;  // Right lane line (painted marking) position
    public float groundTruthLaneCenterX = 0f;  // Legacy alias: selected lane center at lookahead
    public float groundTruthLaneCenterXLookahead = 0f;  // Selected lane center at GT lookahead distance
    public float groundTruthLaneCenterXAtCar = 0f;  // Selected lane center at the car's current position in vehicle frame
    public int groundTruthSelectedLaneIndex = 0;  // Selected lane index used for GT/debug geometry
    public int groundTruthEgoLaneIndex = 0;  // Explicit ego-lane index for guard/control contracts
    public int groundTruthLaneCount = 0;  // Lane count of the road (T-CAP-MULTILANE-HIGHWAY Phase 1, 2026-11-11); 0 = pre-rebuild player
    public float groundTruthLaneWidthM = 0f;  // Lane width (m)
    public bool groundTruthLaneChangePermitted = false;  // Phase 3 (2026-11-12): track YAML lane_change_permitted (the road's rule)
    public string groundTruthLaneSelectionSource = "unknown";  // How selected lane was chosen
    public string groundTruthLaneSelectionReason = "unknown";  // Why selected lane was chosen
    public bool groundTruthLaneSelectionMatchesEgo = true;  // Whether selected lane equals explicit ego lane
    public float groundTruthEgoLaneCenterXAtCar = 0f;  // Ego-lane center at car in vehicle frame
    public float groundTruthSelectedLaneCenterOffsetRoadFrame = 0f;  // Selected lane center offset from road center (m, +right)
    public float groundTruthSelectedLaneCrossTrackRoadFrameAtCar = 0f;  // Car cross-track vs selected lane center in road frame (m, +right)
    public float groundTruthEgoLaneCenterOffsetRoadFrame = 0f;  // Ego-lane center offset from road center (m, +right)
    public float groundTruthEgoLaneCrossTrackRoadFrameAtCar = 0f;  // Car cross-track vs ego-lane center in road frame (m, +right)
    // NEW: Path-based steering data
    public float groundTruthDesiredHeading = 0.0f;  // Desired heading from path (degrees)
    public float groundTruthPathCurvature = 0.0f;  // Path curvature (1/meters)
    
    // NEW: Camera calibration - actual screen y pixel where 8m appears (from Unity's WorldToScreenPoint)
    public float camera8mScreenY = -1.0f;  // -1.0 means not calculated yet
    // NEW: Camera calibration - screen y pixel where ground truth lookahead appears
    public float cameraLookaheadScreenY = -1.0f;  // -1.0 means not calculated yet
    // NEW: Ground truth lookahead distance used for calibration
    public float groundTruthLookaheadDistance = 8.0f;
    // Oracle centerline samples in vehicle frame (flattened [x0,y0,x1,y1,...]).
    public float[] oracleTrajectoryXY = new float[0];
    public float[] oracleTrajectoryWorldXYZ = new float[0];
    public float[] oracleTrajectoryScreenXY = new float[0];
    public int oraclePointCount = 0;
    public float oracleHorizonMeters = 0.0f;
    public float oraclePointSpacingMeters = 0.0f;
    public bool oracleSamplesEnabled = false;
    // Right lane-line fiducials for projection diagnostics.
    public float[] rightLaneFiducialsVehicleXY = new float[0];
    public float[] rightLaneFiducialsVehicleTrueXY = new float[0];
    public float[] rightLaneFiducialsVehicleMonotonicXY = new float[0];
    public float[] rightLaneFiducialsWorldXYZ = new float[0];
    public float[] rightLaneFiducialsScreenXY = new float[0];
    public int rightLaneFiducialsPointCount = 0;
    public float rightLaneFiducialsHorizonMeters = 0.0f;
    public float rightLaneFiducialsSpacingMeters = 0.0f;
    public bool rightLaneFiducialsEnabled = false;
    // NEW: Camera FOV information - what Unity actually uses
    public float cameraFieldOfView = 0.0f;  // Unity's Camera.fieldOfView value (always vertical FOV)
    public float cameraHorizontalFOV = 0.0f;  // Calculated horizontal FOV
    // NEW: Camera position and forward for debugging alignment
    public float cameraPosX = 0.0f;  // Camera position X (world coords)
    public float cameraPosY = 0.0f;  // Camera position Y (world coords)
    public float cameraPosZ = 0.0f;  // Camera position Z (world coords)
    public float cameraForwardX = 0.0f;  // Camera forward X (normalized)
    public float cameraForwardY = 0.0f;  // Camera forward Y (normalized)
    public float cameraForwardZ = 0.0f;  // Camera forward Z (normalized)
    // Top-down camera calibration/projection (for top-down overlay diagnostics)
    public float topDownCameraPosX = 0.0f;
    public float topDownCameraPosY = 0.0f;
    public float topDownCameraPosZ = 0.0f;
    public float topDownCameraForwardX = 0.0f;
    public float topDownCameraForwardY = 0.0f;
    public float topDownCameraForwardZ = 0.0f;
    public float topDownCameraOrthographicSize = 0.0f;
    public float topDownCameraFieldOfView = 0.0f;
    
    // NEW: Debug fields for diagnosing ground truth offset issues
    // Road center world positions (for debugging alignment)
    public float roadCenterAtCarX = 0.0f;  // Road center X at car's location (world coords)
    public float roadCenterAtCarY = 0.0f;  // Road center Y at car's location (world coords)
    public float roadCenterAtCarZ = 0.0f;  // Road center Z at car's location (world coords)
    public float roadCenterAtLookaheadX = 0.0f;  // Road center X at 8m lookahead (world coords)
    public float roadCenterAtLookaheadY = 0.0f;  // Road center Y at 8m lookahead (world coords)
    public float roadCenterAtLookaheadZ = 0.0f;  // Road center Z at 8m lookahead (world coords)
    public float roadCenterReferenceT = 0.0f;  // Parameter t on road path for reference point
    // NEW: Road-frame alignment metrics (for diagnosing outside-of-lane bias)
    public float roadFrameLateralOffset = 0.0f;  // Lateral offset from road center (m, +right)
    public float roadHeadingDeg = 0.0f;  // Road tangent heading (deg)
    public float carHeadingDeg = 0.0f;  // Car heading (deg)
    public float headingDeltaDeg = 0.0f;  // Car - road heading delta (deg, -180..180)
    public int roadHeadingCenteredTangent = 0;  // 1 = roadHeadingDeg is the centred tangent at the car's station (2026-11-10); 0 = legacy chord half a sample behind
    public int pathCurvatureHorizontalProjection = 0;  // 1 = groundTruthPathCurvature is the plan-view heading change (2026-11-13; 0/absent = legacy 3-D formula)
    public float courseDeltaDeg = 0.0f;  // course (velocity direction) − road heading, deg, + right (2026-11-10, T-GT-HEADING-IS-BODY-NOT-COURSE)
    public float bodySlipDeg = 0.0f;  // body heading − course, deg, + right
    public float roadFrameLaneCenterOffset = 0.0f;  // Road center lookahead offset in road frame (m, +right)
    public float roadFrameLaneCenterError = 0.0f;  // Car offset vs lookahead center in road frame (m, +right)
    public float vehicleFrameLookaheadOffset = 0.0f;  // Lookahead road center offset in vehicle frame (m, +right)
    public float speedLimit = 0.0f;  // Speed limit at current reference point (m/s)
    public float speedLimitPreview = 0.0f;  // Speed limit at preview distance ahead (m/s)
    public float speedLimitPreviewDistance = 0.0f;  // Preview distance used for speed limit (m)
    public float speedLimitPreviewMinDistance = 0.0f;  // Distance to min limit in preview window (m)
    public float speedLimitPreviewMid = 0.0f;  // Speed limit at mid preview distance (m/s)
    public float speedLimitPreviewMidDistance = 0.0f;  // Mid preview distance (m)
    public float speedLimitPreviewMidMinDistance = 0.0f;  // Distance to min limit in mid window (m)
    public float speedLimitPreviewLong = 0.0f;  // Speed limit at long preview distance (m/s)
    public float speedLimitPreviewLongDistance = 0.0f;  // Long preview distance (m)
    public float speedLimitPreviewLongMinDistance = 0.0f;  // Distance to min limit in long window (m)
    // Grade/pitch/roll telemetry (Step 3 — grade compensation)
    public float pitchRad = 0.0f;     // Vehicle pitch (positive = nose up)
    public float rollRad = 0.0f;      // Vehicle roll (positive = right lean)
    public float roadGrade = 0.0f;    // Local road grade (rise/run) from track profile
    // Chassis-ground health diagnostics (high-rate telemetry)
    public float chassisGroundMinClearanceM = 0.08f;
    public float chassisGroundEffectiveMinClearanceM = 0.08f;
    public float chassisGroundClearanceM = 0.0f;
    public float chassisGroundPenetrationM = 0.0f;
    public bool chassisGroundContact = false;
    public int wheelGroundedCount = 0;
    public bool wheelCollidersReady = false;
    public bool forceFallbackActive = false;

    // Per-wheel diagnostics (4 wheels: FL, FR, RL, RR)
    public float[] wheelSidewaysSlip = new float[4];    // lateral slip per wheel
    public float[] wheelForwardSlip = new float[4];      // longitudinal slip per wheel
    public float[] wheelContactForce = new float[4];     // normal force magnitude per wheel
    public float[] wheelRpm = new float[4];               // wheel rotation speed
    public float[] wheelSprungMass = new float[4];        // mass supported by each wheel
    public float[] wheelContactNormalY = new float[4];    // contact surface normal Y component
    public float wheelSteerAngleActual;                    // actual WheelCollider steer angle (after actuator)

    // Forward radar (Step 5 ACC — SphereCast + Doppler model, populated by AVBridge)
    // Field names intentionally use snake_case so JsonUtility serialises them with the
    // exact keys that ForwardRadarSensor.read_frame() expects on the Python side.
    public float radar_fwd_detected     = 0.0f;  // 1.0 = target detected, 0.0 = clear
    public float radar_fwd_distance_m   = 0.0f;  // noisy range to lead vehicle (m)
    public float radar_fwd_range_rate_mps = 0.0f; // Doppler range rate (+ = closing, m/s)
    public float radar_fwd_snr          = 0.0f;  // signal-to-noise proxy [0, 1]
    public float radar_fwd_candidate_present = 0.0f;  // 1.0 when a lead candidate exists in scene
    public string radar_fwd_reject_reason = "no_candidate";
    public float radar_fwd_target_azimuth_deg = 0.0f;
    public float radar_fwd_target_heading_delta_deg = 0.0f;
    public float radar_fwd_target_same_lane_confidence = -1.0f;
    public float radar_fwd_target_lane_offset_m = 0.0f;
    public int radar_fwd_target_lane_index = -1;  // lead actor's lane index (0 = left); −1 = none / unknown (Phase 1; populated on every candidate since Phase 3)
    public float radar_fwd_target_speed_mps = 0f;  // the candidate actor's road speed, accepted or not (Phase 3, 2026-11-12) — MOBIL's Δv
    // T-CAP-MULTILANE-HIGHWAY Phase 4 (2026-11-14): the ground-truth per-lane traffic table — nearest same-direction actor ahead / behind the ego per lane
    // (centre-to-centre arc gap m, road speed m/s; −1 = none); length = lane count. The behaviour layer's MOBIL view; the forward radar stays the ACC's sensor.
    // Current simulator IDM desired speed, paired with the exact nearest actor.
    public int gtLaneDesiredSpeedSchema = 0;
    public float[] gtLaneLeaderDesiredSpeedMps = new float[0];
    public float[] gtLaneFollowerDesiredSpeedMps = new float[0];
    public float[] gtLaneLeaderGapM = new float[0];
    public float[] gtLaneLeaderSpeedMps = new float[0];
    public float[] gtLaneFollowerGapM = new float[0];
    public float[] gtLaneFollowerSpeedMps = new float[0];
    // T-TRAFFIC-REACTIVE-ACTORS (2026-11-15): per traffic actor (index = traffic_actors order): reaction (0 scripted / 1 idm), speed, desired speed v0,
    // IDM accel, bumper gap to its leader (−1 none), leader kind (0 none / 1 actor / 2 ego)
    public string egoAppliedIndicationJson = "";
    public string responseDepartureExperimentJson = "";
    public string responseQualificationJson = "";
    public string responseOperatingSupportJson = "";
    public string trafficDriverResponseObservationJson = "";
    public string trafficDriverResponseAuditJson = "";
    public float[] trafficActorReaction = new float[0];
    public float[] trafficActorSpeedMps = new float[0];
    public float[] trafficActorDesiredSpeedMps = new float[0];
    public bool[] trafficActorDesiredSpeedInitialized = new bool[0];
    public float[] trafficActorIdmAccelMps2 = new float[0];
    public float[] trafficActorLeaderGapM = new float[0];
    public float[] trafficActorLeaderKind = new float[0];
    // T-TRAFFIC-STATION-QUANTISED-1M (2026-11-16): the ground-truth station projection per arm (1 = Frenet projection onto the path segment,
    // 0 / absent = nearest path sample), the ego's station under the ego arm, each actor's station under the traffic arm (−1 = none).
    public int gtStationProjectionTraffic = 0;
    public int gtStationProjectionEgo = 0;
    public float gtStationM = -1.0f;
    public float[] trafficActorStationM = new float[0];
    public int trafficVehicleTypedVisuals = 0;  // 1 = traffic actors are drawn as typed cars (2026-11-16); 0 / absent = the legacy box
    // T-UNITY-SPAWN-ON-ARC (2026-11-22): 1 = the start pose was written at static ride height (0 / absent = the origin on the road surface);
    // the largest chassis collision impulse since the start, N·s (the spawn's own ejection is its frame-0 value).
    public int spawnAtRideHeight = 0;
    public float chassisCollisionImpulseMaxNs = 0.0f;
    public float egoInitialSpeedMps = 0.0f;  // T-CAP-ROLLING-START (2026-11-25): the speed the rolling start applied, m/s (0 / absent = a standing start)
    public float radar_fwd_target_arc_distance_m = 0.0f;
    public float radar_fwd_association_eligible = 0.0f;
    public float radar_fwd_track_active = 0.0f;
    public string radar_fwd_track_source = "none";
    public float radar_fwd_track_age_ms = 0.0f;
    public float radar_fwd_track_confidence = 0.0f;
    public string radar_fwd_track_hold_reason = "none";
    public string radar_fwd_track_drop_reason = "none";
    public bool lead_collision_detected = false;
    public bool lead_collision_override_active = false;
}
