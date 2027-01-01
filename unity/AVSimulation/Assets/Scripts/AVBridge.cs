using System.Collections;
using UnityEngine;
using UnityEngine.Networking;
using System;
using System.Text;
using System.Collections.Generic;
#if UNITY_EDITOR
using UnityEditor;
#endif

/// <summary>
/// Bridge between Unity simulation and Python AV stack
/// Handles bidirectional communication for vehicle state and control commands
/// </summary>
public class AVBridge : MonoBehaviour
{
    /// <summary>
    /// Sets the macOS window title using Unity's built-in Screen API.
    /// On standalone macOS, modifies the PlayerSettings.productName to update the title bar.
    /// </summary>
    private static void SetWindowTitle(string title)
    {
        // Use PlayerPrefs to persist the title for the debug overlay,
        // and log it prominently so it's visible in the console.
        Debug.Log($"══════ {title} ══════");
#if UNITY_STANDALONE_OSX && !UNITY_EDITOR
        try
        {
            // Unity standalone on macOS: use native plugin-free approach
            // Set the window title via the Cocoa API using UnityEngine's internal method
            using (var process = new System.Diagnostics.Process())
            {
                process.StartInfo.FileName = "osascript";
                process.StartInfo.Arguments = $"-e 'tell application \"System Events\" to set name of first window of (first process whose unix id is {System.Diagnostics.Process.GetCurrentProcess().Id}) to \"{title}\"'";
                process.StartInfo.UseShellExecute = false;
                process.StartInfo.CreateNoWindow = true;
                process.Start();
            }
        }
        catch (Exception e)
        {
            Debug.LogWarning($"SetWindowTitle osascript failed: {e.Message}");
        }
#endif
    }

    private static int lastOverlayFrame = -1;
    [Header("Components")]
    public CarController carController;
    public CameraCapture cameraCapture;
    public TrajectoryVisualizer trajectoryVisualizer; // Optional trajectory visualizer
    public GroundTruthReporter groundTruthReporter; // Optional ground truth reporter

    [Header("Top-Down Debug Camera")]
    public bool enableTopDownCamera = true;
    public string topDownCameraName = "TopDownCamera";
    [Tooltip("Height above the car in meters.")]
    public float topDownHeight = 18f;
    [Tooltip("Orthographic size for the top-down camera.")]
    public float topDownOrthographicSize = 12f;
    [Tooltip("Viewport X position for the top-down camera (0..1).")]
    public float topDownViewportX = 0.7f;
    [Tooltip("Viewport width for the top-down camera (0..1).")]
    public float topDownViewportWidth = 0.3f;
    public int topDownCaptureWidth = 640;
    public int topDownCaptureHeight = 480;
    public int topDownTargetFps = 15;

    [Header("Oracle Trajectory Telemetry")]
    [Tooltip("Send Unity centerline samples (oracle) in vehicle frame.")]
    public bool enableOracleSamples = true;
    [Tooltip("Oracle sampling horizon in meters.")]
    public float oracleHorizonMeters = 30.0f;
    [Tooltip("Oracle sample spacing in meters.")]
    public float oraclePointSpacingMeters = 1.0f;

    [Header("Right Lane Fiducials (Projection Diagnostics)")]
    [Tooltip("Send right-lane fiducials and Unity screen projections for projection validation.")]
    public bool enableRightLaneFiducials = true;
    [Tooltip("Fiducial horizon in meters.")]
    public float rightLaneFiducialsHorizonMeters = 30.0f;
    [Tooltip("Fiducial spacing in meters.")]
    public float rightLaneFiducialsSpacingMeters = 5.0f;
    
    [Header("API Settings")]
    public string apiUrl = "http://localhost:8000";
    public string stateEndpoint = "/api/vehicle/state";
    public string controlEndpoint = "/api/vehicle/control";
    public string shutdownEndpoint = "/api/shutdown";
    public string playEndpoint = "/api/unity/play";  // NEW: Unity play request endpoint
    public string trajectoryEndpoint = "/api/trajectory";
    public string feedbackEndpoint = "/api/unity/feedback";  // NEW: Unity feedback endpoint
    public float updateRate = 30f; // Hz
    public float shutdownCheckInterval = 1.0f; // Check for shutdown every 1 second
    public float playCheckInterval = 0.5f; // Check for play request every 0.5 seconds (more frequent for responsiveness)
    public float feedbackSendInterval = 1.0f; // Send feedback every 1 second (not every frame to reduce overhead)
    
    [Header("Control")]
    [Tooltip("Enable AV control (overrides manual input)")]
    public bool enableAVControl = false;
    
    [Header("Debug")]
    public bool showDebugInfo = true;
    public bool logBridgeTimings = true;
    public float bridgeTimingWarnThreshold = 0.2f;
    public float bridgeStallLogCooldownSeconds = 1.0f;
    public bool logUpdateHitches = true;
    public float updateHitchThresholdSeconds = 0.2f;
    public float updateHitchCooldownSeconds = 1.0f;
    public bool logUpdateGapSummary = true;
    public int updateGapSummaryFrames = 120;
    public bool logFrameCountJumps = true;
    public int frameCountJumpThreshold = 1;
    public float unityTimeJumpThresholdSeconds = 0.2f;

    [Header("Forward Radar (Step 5 ACC)")]
    [Tooltip("Lead vehicle spawned from track YAML lead_vehicle: block. Null = no lead vehicle.")]
    public LeadVehicle leadVehicle;
    // T-CAP-MULTILANE-HIGHWAY Phase 4 (2026-11-14): every traffic actor (`lead_vehicle:` = actor 0 + the `traffic_actors:` list). `leadVehicle` is the
    // forward radar's CANDIDATE, chosen per frame among them (nearest ahead in the ego's physical or target lane; the one actor on a single-actor track).
    public List<LeadVehicle> trafficActors = new List<LeadVehicle>();
    private float trackTotalLengthM = 0f;
    private EgoLaneSignal egoLaneSignal;
    private bool indicationRendererBound;
    private int driverSignalProbeLane = -1;
    private float driverSignalProbeStationM = -1f;
    private bool hasGapResponseActors;
    private int lastAppliedTargetLaneIndex = -1;   // Phase 4: the planner's target lane as last applied (its change = the ego's commit)
    private bool trackIsLoop = true;
    [Tooltip("SphereCast sphere radius (m). Controls detection cone width at distance.")]
    public float radarSphereRadius = 0.8f;
    [Tooltip("Maximum radar detection range (m). Long-range FRW radar typical " +
             "(Bosch LRR4 / Continental ARS548 are 200-250m). Was 150m, which forced " +
             "ACC false-rejections at autobahn distances — A1 sweep 2026-05-03 showed leads at " +
             "35-614m arc-distance but rejected as 'wrong_lane' (actually 'out_of_range') beyond 150m.")]
    public float radarMaxRangeM = 250.0f;
    [Tooltip("Maximum off-axis angle for detection (degrees). SphereCast result clamped.")]
    public float radarHalfAngleDeg = 5.0f;
    [Tooltip("Maximum off-axis angle for same-lane associated lead capture (degrees). Only used with same-lane/same-direction gating.")]
    public float radarAssociationHalfAngleDeg = 12.0f;
    [Tooltip("Minimum same-lane confidence required for associated lead capture.")]
    public float radarAssociationSameLaneConfidenceMin = 0.40f;
    [Tooltip("Maximum absolute heading delta for same-direction lead association (degrees).")]
    public float radarAssociationHeadingDeltaMaxDeg = 60.0f;
    [Tooltip("Minimum positive arc distance ahead required for associated lead capture (m).")]
    public float radarAssociationMinArcAheadM = 1.0f;
    [Tooltip("Maximum short continuity-hold age for a same-lane lead track (seconds).")]
    public float radarContinuityHoldMaxSeconds = 0.6f;
    [Tooltip("Maximum off-axis angle allowed while using short continuity hold (degrees).")]
    public float radarContinuityHoldHalfAngleDeg = 18.0f;
    [Tooltip("Minimum continuity confidence required to keep a held same-lane lead track active.")]
    public float radarContinuityHoldMinConfidence = 0.35f;
    [Tooltip("Distance measurement Gaussian noise sigma (m).")]
    public float radarDistanceNoiseSigma = 0.15f;
    [Tooltip("Range-rate Doppler noise sigma (m/s).")]
    public float radarRateNoiseSigma = 0.05f;

    [Header("Speed Limit Preview")]
    [Tooltip("Preview distance ahead (m) for upcoming speed limit checks")]
    public float speedLimitPreviewDistance = 12.0f;
public float speedLimitPreviewDistanceMid = 0.0f;
public float speedLimitPreviewDistanceLong = 0.0f;
public bool speedLimitPreviewAllowWrap = false;
[Tooltip("Max normalized t jump allowed before preview is suppressed")]
public float speedLimitPreviewMaxTDelta = 0.15f;
    [Tooltip("Number of samples when scanning preview window for min speed limit")]
    public int speedLimitPreviewSamples = 8;
    
    private float updateInterval;
    private float lastUpdateTime;
    private bool updateInFlight = false;
    private float lastShutdownCheckTime;
    private float lastPlayCheckTime;
    private float lastFeedbackSendTime;
    private VehicleState lastVehicleState;
    private ControlCommand lastControlCommand;
    private float driveStartTime = -1f;
    private float rollingStartAppliedMps = 0f;  // T-CAP-ROLLING-START: the speed the rolling start applied (0 = a standing start); reported per frame
    private int lastRandomizeRequestId = -1;
    private bool randomStartHandled = false;
    private bool leadMovementStarted = false;  // guards the one-shot StartMovement() call
    private int updateSequence = 0;
    private int currentUpdateSequence = 0;
    private float updateStartRealtime = 0f;
    private float lastUpdateStallLogRealtime = 0f;
    private float lastUpdateRealtime = 0f;
    private float lastUpdateHitchLogRealtime = 0f;
    private int updateGapSampleCount = 0;
    private float updateGapSum = 0f;
    private float updateGapMax = 0f;
    private int lastObservedFrameCount = -1;
    private float lastSentUnityTime = -1f;
    private int lastSentUnityFrameCount = -1;
    private bool vehicleSenderActive;
    private int stateQueueHighWater;
    private int stateSuperseded;
    private int stateSendFailures;
    private float stateWaitMaxMs;
    private float statePostMaxMs;
    private readonly Queue<PendingVehicleStateSend> pendingVehicleStateSends = new Queue<PendingVehicleStateSend>();
    private readonly Dictionary<string, SyncPacketSourceBundleContext> activeSourceBundles =
        new Dictionary<string, SyncPacketSourceBundleContext>();
    private int maxPendingVehicleStateSends = 4;
    private float sourceBundleDeadlineMs = 100.0f;
    private bool controlRequestInFlight = false;
    private bool cameraFeedbackPollingActive = false;
    private float controlRequestStartRealtime = 0f;
    private float lastNonZeroSpeedLimit = 0f;
private float? lastCarT = null;
    private bool useFixedUpdateBridgeLoop = false;

    private Camera topDownCamera;
    private CameraCapture topDownCapture;

    private string BuildSourceSyncPacketKey(int updateId, int unityFrameCount)
    {
        return $"avbridge:{updateId}:{unityFrameCount}";
    }

    private class PendingVehicleStateSend
    {
        public VehicleState state;
        public int updateId;
        public SyncPacketSourceBundleContext bundle;
    }

    private class ForwardLeadTrack
    {
        public bool active;
        public float lastAcceptedRealtime;
        public float lastGapM;
        public float lastRangeRateMps;
        public float lastConfidence;
        public string source = "none";
    }

    private readonly ForwardLeadTrack forwardLeadTrack = new ForwardLeadTrack();

    private void RefreshSourceBundleInflightCounts()
    {
        int inflightCount = activeSourceBundles.Count;
        foreach (SyncPacketSourceBundleContext bundle in activeSourceBundles.Values)
        {
            if (bundle != null)
            {
                bundle.inflightCount = inflightCount;
            }
        }
    }

    private void FinalizeSourceBundle(SyncPacketSourceBundleContext bundle, string reason)
    {
        if (bundle == null)
        {
            return;
        }
        bundle.Close(reason);
        if (!string.IsNullOrEmpty(bundle.packetKey))
        {
            activeSourceBundles.Remove(bundle.packetKey);
        }
        RefreshSourceBundleInflightCounts();
    }

    private void AbortSourceBundleBeforeVehicleSend(
        SyncPacketSourceBundleContext bundle,
        string abortReason,
        string dispositionCode,
        string skippedReason = ""
    )
    {
        if (bundle == null)
        {
            return;
        }
        bundle.bundleAbortedBeforeVehicleSend = true;
        bundle.bundleAbortReason = string.IsNullOrEmpty(abortReason) ? "bundle_aborted_unknown" : abortReason;
        bundle.vehicleSendBlockedByCameraRequest = true;
        bundle.cameraRequestDispositionCode = string.IsNullOrEmpty(dispositionCode) ? "aborted" : dispositionCode;
        if (!string.IsNullOrEmpty(skippedReason))
        {
            bundle.cameraRequestSkippedReason = skippedReason;
        }
        FinalizeSourceBundle(bundle, bundle.bundleAbortReason);
    }

    private void ExpireSourceBundles()
    {
        float nowRealtime = Time.realtimeSinceStartup;
        List<string> removeKeys = null;
        foreach (KeyValuePair<string, SyncPacketSourceBundleContext> kvp in activeSourceBundles)
        {
            SyncPacketSourceBundleContext bundle = kvp.Value;
            if (bundle == null)
            {
                if (removeKeys == null) removeKeys = new List<string>();
                removeKeys.Add(kvp.Key);
                continue;
            }
            if (bundle.closed)
            {
                if (removeKeys == null) removeKeys = new List<string>();
                removeKeys.Add(kvp.Key);
                continue;
            }
            if (bundle.deadlineRealtime > 0.0f && nowRealtime > bundle.deadlineRealtime)
            {
                string reason = "source_bundle_deadline_expired";
                if (!bundle.vehicleStateBuilt)
                {
                    reason = "vehicle_not_built";
                }
                else if (!bundle.vehicleStateEnqueued)
                {
                    reason = "vehicle_not_enqueued";
                }
                else if (!bundle.vehicleStateSent)
                {
                    reason = "vehicle_not_sent";
                }
                else if (!bundle.cameraRequestAttempted)
                {
                    reason = "camera_request_not_attempted";
                }
                else if (!bundle.cameraRequestAccepted)
                {
                    reason = !string.IsNullOrEmpty(bundle.cameraRequestRejectedReason)
                        ? bundle.cameraRequestRejectedReason
                        : "camera_request_deadline_expired";
                }
                else if (!bundle.cameraCaptured || !bundle.cameraEnqueued)
                {
                    reason = "camera_capture_deadline_expired";
                }
                else if (!bundle.cameraSent)
                {
                    reason = "camera_requested_not_sent";
                }
                bundle.Close(reason);
                if (removeKeys == null) removeKeys = new List<string>();
                removeKeys.Add(kvp.Key);
            }
        }
        if (removeKeys != null)
        {
            foreach (string key in removeKeys)
            {
                activeSourceBundles.Remove(key);
            }
            RefreshSourceBundleInflightCounts();
        }
    }

    private SyncPacketSourceBundleContext CreateSourceBundleContext(
        int updateId,
        int unityFrameCount,
        float unityTime
    )
    {
        ExpireSourceBundles();
        string key = BuildSourceSyncPacketKey(updateId, unityFrameCount);
        SyncPacketSourceBundleContext bundle = new SyncPacketSourceBundleContext
        {
            packetKey = key,
            ownerUpdateId = updateId,
            ownerUnityFrameCount = unityFrameCount,
            ownerUnityTime = unityTime,
            createdRealtime = Time.realtimeSinceStartup,
            deadlineRealtime = Time.realtimeSinceStartup + (sourceBundleDeadlineMs / 1000.0f),
            closeReason = "open",
            closed = false,
        };
        activeSourceBundles[key] = bundle;
        RefreshSourceBundleInflightCounts();
        return bundle;
    }

    private void ApplySourceBundleSnapshot(VehicleState state, SyncPacketSourceBundleContext bundle)
    {
        if (state == null)
        {
            return;
        }
        if (bundle == null)
        {
            state.syncPacketSourceBundleCloseReason = "";
            state.syncPacketSourceBundleDeadlineMs = 0.0f;
            state.syncPacketSourceBundleAgeMs = 0.0f;
            state.syncPacketSourceBundleInflightCount = 0;
            state.syncPacketSourceVehicleStateBuilt = false;
            state.syncPacketSourceVehicleStateEnqueued = false;
            state.syncPacketSourceVehicleStateSent = false;
            state.syncPacketSourceCameraRequested = false;
            state.syncPacketSourceCameraRequestAttempted = false;
            state.syncPacketSourceCameraRequestAccepted = false;
            state.syncPacketSourceCameraRequestRejectedReason = "";
            state.syncPacketSourceCameraRequestSkippedReason = "";
            state.syncPacketSourceCameraRequestDispositionCode = "";
            state.syncPacketSourceCameraRequestAttemptAgeMs = 0.0f;
            state.syncPacketSourceCameraRequestAcceptAgeMs = 0.0f;
            state.syncPacketSourceCameraRequestQueueDepth = 0;
            state.syncPacketSourceCameraSent = false;
            state.syncPacketSourceBundleAbortedBeforeVehicleSend = false;
            state.syncPacketSourceBundleAbortReason = "";
            state.syncPacketSourceVehicleSendBlockedByCameraRequest = false;
            state.syncPacketSourceSupersededBeforeSend = false;
            return;
        }
        float nowRealtime = Time.realtimeSinceStartup;
        state.syncPacketSourceBundleCloseReason = bundle.closeReason ?? "";
        state.syncPacketSourceBundleDeadlineMs = bundle.DeadlineMs();
        state.syncPacketSourceBundleAgeMs = bundle.AgeMs(nowRealtime);
        state.syncPacketSourceBundleInflightCount = bundle.inflightCount;
        state.syncPacketSourceVehicleStateBuilt = bundle.vehicleStateBuilt;
        state.syncPacketSourceVehicleStateEnqueued = bundle.vehicleStateEnqueued;
        state.syncPacketSourceVehicleStateSent = bundle.vehicleStateSent;
        state.syncPacketSourceCameraRequested = bundle.cameraRequested;
        state.syncPacketSourceCameraRequestAttempted = bundle.cameraRequestAttempted;
        state.syncPacketSourceCameraRequestAccepted = bundle.cameraRequestAccepted;
        state.syncPacketSourceCameraRequestRejectedReason = bundle.cameraRequestRejectedReason ?? "";
        state.syncPacketSourceCameraRequestSkippedReason = bundle.cameraRequestSkippedReason ?? "";
        state.syncPacketSourceCameraRequestDispositionCode = bundle.cameraRequestDispositionCode ?? "";
        state.syncPacketSourceCameraRequestAttemptAgeMs = bundle.CameraRequestAttemptAgeMs(nowRealtime);
        state.syncPacketSourceCameraRequestAcceptAgeMs = bundle.CameraRequestAcceptAgeMs(nowRealtime);
        state.syncPacketSourceCameraRequestQueueDepth = bundle.cameraRequestQueueDepth;
        state.syncPacketSourceCameraSent = bundle.cameraSent;
        state.syncPacketSourceBundleAbortedBeforeVehicleSend = bundle.bundleAbortedBeforeVehicleSend;
        state.syncPacketSourceBundleAbortReason = bundle.bundleAbortReason ?? "";
        state.syncPacketSourceVehicleSendBlockedByCameraRequest = bundle.vehicleSendBlockedByCameraRequest;
        state.syncPacketSourceSupersededBeforeSend = bundle.supersededBeforeSend;
    }

    private void EnqueueVehicleStateSend(VehicleState state, int updateId, SyncPacketSourceBundleContext bundle)
    {
        if (state == null)
        {
            return;
        }
        if (bundle != null)
        {
            bundle.vehicleStateBuilt = true;
            bundle.vehicleStateEnqueued = true;
        }
        ApplySourceBundleSnapshot(state, bundle);

        while (pendingVehicleStateSends.Count >= Mathf.Max(1, maxPendingVehicleStateSends))
        {
            PendingVehicleStateSend dropped = pendingVehicleStateSends.Dequeue();
            stateSuperseded++;
            if (dropped != null && dropped.bundle != null && !dropped.bundle.vehicleStateSent)
            {
                dropped.bundle.supersededBeforeSend = true;
                FinalizeSourceBundle(dropped.bundle, "vehicle_superseded_before_send");
            }
        }

        pendingVehicleStateSends.Enqueue(
            new PendingVehicleStateSend
            {
                state = state,
                updateId = updateId,
                bundle = bundle,
            }
        );
        RefreshSourceBundleInflightCounts();
        stateQueueHighWater = Mathf.Max(stateQueueHighWater, pendingVehicleStateSends.Count);
        if (!vehicleSenderActive)
        {
            StartCoroutine(VehicleStateSendWorker());
        }
    }
    
    // PERFORMANCE: Cache camera8mScreenY calculation - only recalculate when camera moves significantly
    private float cachedCamera8mScreenY = -1.0f;
    private Vector3 lastCameraPosition = Vector3.zero;
    private Quaternion lastCameraRotation = Quaternion.identity;
    private float camera8mScreenYRecalcInterval = 0.5f; // Recalculate every 0.5 seconds instead of every frame
    private float lastCamera8mScreenYRecalcTime = 0f;
    
    #if UNITY_EDITOR
    private double lastEditorPlayCheckTime = 0.0; // Use double for EditorApplication.timeSinceStartup
    private Queue<UnityWebRequest> pendingPlayChecks = new Queue<UnityWebRequest>(); // Queue for async requests in edit mode
    #endif

    private float ComputePreviewSpeedLimit(
        float carT,
        float previewDistance,
        float pathLength,
        float fallbackLimit,
        bool baseValid,
        out float previewMinDistance
    )
    {
        previewMinDistance = Mathf.Max(0f, previewDistance);
        if (!baseValid || previewDistance <= 0.01f || pathLength <= 0.01f)
        {
            return fallbackLimit;
        }

        float previewT = carT + (previewDistance / pathLength);
        if (!speedLimitPreviewAllowWrap && previewT > 1.0f)
        {
            return fallbackLimit;
        }

        int samples = Mathf.Max(2, speedLimitPreviewSamples);
        float startDistance = carT * pathLength;
        float endDistance = startDistance + previewDistance;
        float previewSpeedLimit = fallbackLimit;

        if (speedLimitPreviewAllowWrap)
        {
            float total = pathLength;
            float window = Mathf.Min(previewDistance, total);
            for (int i = 0; i < samples; i++)
            {
                float alpha = samples > 1 ? (float)i / (samples - 1) : 0f;
                float distance = startDistance + (alpha * window);
                float tSample = Mathf.Repeat(distance / total, 1f);
                float limit = groundTruthReporter.GetSpeedLimitAtT(tSample);
                if (limit > 0f && limit < previewSpeedLimit)
                {
                    previewSpeedLimit = limit;
                    previewMinDistance = alpha * window;
                }
            }
        }
        else
        {
            float clampedEnd = Mathf.Min(endDistance, pathLength);
            float span = Mathf.Max(0.01f, clampedEnd - startDistance);
            for (int i = 0; i < samples; i++)
            {
                float alpha = samples > 1 ? (float)i / (samples - 1) : 0f;
                float distance = startDistance + (alpha * span);
                float tSample = Mathf.Clamp01(distance / pathLength);
                float limit = groundTruthReporter.GetSpeedLimitAtT(tSample);
                if (limit > 0f && limit < previewSpeedLimit)
                {
                    previewSpeedLimit = limit;
                    previewMinDistance = distance - startDistance;
                }
            }
        }

        return previewSpeedLimit;
    }
    
    void Start()
    {
        bool? cliDisableTopDown = ParseCommandLineBool(System.Environment.GetCommandLineArgs(), "--gt-disable-topdown");
        if (cliDisableTopDown.HasValue && cliDisableTopDown.Value)
        {
            enableTopDownCamera = false;
            DisableExistingTopDownCaptures();
        }

        // Force debug overlay on for player runs (prefab may have it disabled).
        showDebugInfo = true;
        // Keep sending data when the player window loses focus.
        Application.runInBackground = true;
        if (showDebugInfo)
        {
            Debug.Log($"AVBridge: runInBackground={Application.runInBackground}");
        }

        // Get components if not assigned
        if (carController == null)
        {
            carController = GetComponent<CarController>();
        }
        
        if (cameraCapture == null)
        {
            cameraCapture = FindObjectOfType<CameraCapture>();
        }

        SetupTopDownCamera();
        
        if (groundTruthReporter == null)
        {
            groundTruthReporter = FindObjectOfType<GroundTruthReporter>();
            if (groundTruthReporter != null)
            {
                if (showDebugInfo) Debug.Log($"AVBridge: Found GroundTruthReporter on '{groundTruthReporter.gameObject.name}' (enabled: {groundTruthReporter.enabled})");
            }
            else
            {
                if (showDebugInfo) Debug.LogWarning("AVBridge: GroundTruthReporter not found in scene! Ground truth data will be 0.0");
            }
        }
        if (groundTruthReporter != null && !groundTruthReporter.enabled)
        {
            groundTruthReporter.enabled = true;
            if (showDebugInfo) Debug.Log("AVBridge: GroundTruthReporter was disabled; forcing enabled for track data.");
        }
        else
        {
            if (showDebugInfo) Debug.Log($"AVBridge: GroundTruthReporter assigned in Inspector on '{groundTruthReporter.gameObject.name}' (enabled: {groundTruthReporter.enabled})");
        }
        
        if (carController == null)
        {
            Debug.LogError("AVBridge: CarController not found!");
            enabled = false;
            return;
        }
        
        if (cameraCapture != null && cameraCapture.gtSyncCapture)
        {
            // Align bridge state/control loop with GT sync cadence to reduce periodic pose jumps.
            updateRate = 1.0f / Mathf.Max(0.001f, Time.fixedDeltaTime);
            useFixedUpdateBridgeLoop = true;
        }
        updateInterval = 1.0f / Mathf.Max(1f, updateRate);
        lastVehicleState = new VehicleState();
        lastShutdownCheckTime = Time.time;
        lastPlayCheckTime = Time.time;
        // CRITICAL: Initialize lastUpdateTime to negative value to ensure UpdateAVStack() runs on first frame
        // This ensures camera calibration data is calculated and sent from frame 0
        lastUpdateTime = -updateInterval;  // Force first UpdateAVStack() call on frame 0
        
        // CRITICAL: Initialize all cached values BEFORE first frame
        // This ensures Python receives valid data from frame 0, not -1.0 or null
        InitializeCachedValues();

        lastUpdateRealtime = Time.realtimeSinceStartup;
        
        // Enable AV control on car controller
        if (enableAVControl)
        {
            carController.avControlEnabled = true;
            carController.avControlPriority = true;
        }
        
        // Start trajectory visualization update (if visualizer exists)
        if (trajectoryVisualizer != null)
        {
            // TrajectoryVisualizer will fetch data itself, no need to do anything here
            if (showDebugInfo)
            {
                Debug.Log("AVBridge: TrajectoryVisualizer found - trajectory visualization enabled");
            }
        }
        
        if (showDebugInfo) Debug.Log($"AVBridge: Initialized - Update rate: {updateRate} Hz, AV Control: {enableAVControl}");

        // ── Lead vehicle spawn (Step 5 ACC) ───────────────────────────────────
        // RoadGenerator owns both the track path and the lead_vehicle: YAML config.
        // AVBridge finds it at Start() time rather than requiring an Inspector link,
        // so the same prefab works for all tracks with no manual wiring.
        SpawnLeadVehicle();

        // Start sending Unity feedback periodically
        StartCoroutine(SendUnityFeedback());

        // ── Set window title with track/mode info ────────────────────────────
        StartCoroutine(SetWindowTitleDeferred());

        // CRITICAL FIX: Register EditorApplication.update to check for play requests even when not in play mode
        // This allows auto-play to work when Unity Editor is open but not playing
        #if UNITY_EDITOR
        EditorApplication.update += OnEditorUpdate;
        #endif
    }

    private IEnumerator SetWindowTitleDeferred()
    {
        // Wait a frame for RoadGenerator and window to be ready
        yield return null;
        yield return null;

        string trackName = "unknown";
        RoadGenerator rg = FindObjectOfType<RoadGenerator>();
        if (rg != null && rg.ActiveTrackConfig != null)
            trackName = rg.ActiveTrackConfig.name;

        string mode = (carController != null && carController.groundTruthMode) ? "GT" : "AV";
        string title = $"AV Sim — {trackName} [{mode}]";
        SetWindowTitle(title);
        Debug.Log($"AVBridge: Window title set to: {title}");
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

    private void DisableExistingTopDownCaptures()
    {
        CameraCapture[] captures = FindObjectsOfType<CameraCapture>();
        foreach (CameraCapture capture in captures)
        {
            if (capture == null)
            {
                continue;
            }
            if (!string.Equals(capture.cameraId, "top_down", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            capture.enabled = false;
            if (capture.targetCamera != null)
            {
                capture.targetCamera.enabled = false;
            }
            if (showDebugInfo)
            {
                Debug.Log($"AVBridge: Disabled existing top-down capture '{capture.name}'.");
            }
        }
    }

    private void SetupTopDownCamera()
    {
        if (!enableTopDownCamera)
        {
            return;
        }

        Camera mainCamera = null;
        if (cameraCapture != null && cameraCapture.targetCamera != null)
        {
            mainCamera = cameraCapture.targetCamera;
        }
        else
        {
            GameObject avCam = GameObject.Find("AVCamera");
            if (avCam != null)
            {
                mainCamera = avCam.GetComponent<Camera>();
            }
            if (mainCamera == null)
            {
                mainCamera = Camera.main;
            }
        }

        float clampedX = Mathf.Clamp01(topDownViewportX);
        float clampedWidth = Mathf.Clamp01(topDownViewportWidth);
        if (mainCamera != null)
        {
            float mainWidth = Mathf.Clamp01(clampedX);
            if (mainWidth <= 0.0f)
            {
                mainWidth = Mathf.Clamp01(1.0f - clampedWidth);
                clampedX = Mathf.Clamp01(1.0f - clampedWidth);
            }
            mainCamera.rect = new Rect(0f, 0f, mainWidth, 1f);
        }

        GameObject existing = GameObject.Find(topDownCameraName);
        if (existing != null)
        {
            topDownCamera = existing.GetComponent<Camera>();
        }

        if (topDownCamera == null)
        {
            GameObject topDownObj = new GameObject(topDownCameraName);
            topDownObj.transform.SetParent(transform);
            topDownObj.transform.localPosition = new Vector3(0f, topDownHeight, 0f);
            topDownObj.transform.localRotation = Quaternion.Euler(90f, 0f, 0f);
            topDownCamera = topDownObj.AddComponent<Camera>();
        }

        topDownCamera.orthographic = true;
        topDownCamera.orthographicSize = topDownOrthographicSize;
        topDownCamera.rect = new Rect(clampedX, 0f, clampedWidth, 1f);
        if (mainCamera != null)
        {
            topDownCamera.depth = mainCamera.depth + 1f;
            topDownCamera.cullingMask = mainCamera.cullingMask;
        }

        topDownCapture = topDownCamera.GetComponent<CameraCapture>();
        if (topDownCapture == null)
        {
            topDownCapture = topDownCamera.gameObject.AddComponent<CameraCapture>();
        }

        if (cameraCapture != null)
        {
            topDownCapture.apiUrl = cameraCapture.apiUrl;
            topDownCapture.cameraEndpoint = cameraCapture.cameraEndpoint;
            topDownCapture.useAsyncGPUReadback = cameraCapture.useAsyncGPUReadback;
        }
        topDownCapture.targetCamera = topDownCamera;
        topDownCapture.cameraId = "top_down";
        topDownCapture.captureWidth = topDownCaptureWidth;
        topDownCapture.captureHeight = topDownCaptureHeight;
        topDownCapture.targetFPS = topDownTargetFps;
        topDownCapture.showDebugInfo = false;
        topDownCapture.logFrameMarkers = false;
        topDownCapture.enforceCameraFov = false;
        topDownCapture.enforceCameraAspect = false;
        topDownCapture.enforceScreenResolution = false;
        topDownCapture.enforceQualityLevel = false;
    }
    
    #if UNITY_EDITOR
    private void OnEditorUpdate()
    {
        // Check for play request periodically (works even when not in play mode)
        // Use EditorApplication.timeSinceStartup instead of Time.time (which only works in play mode)
        double currentTime = EditorApplication.timeSinceStartup;
        if (currentTime - lastEditorPlayCheckTime >= playCheckInterval)
        {
            // Only check if not already playing
            if (!EditorApplication.isPlaying)
            {
                // Start async request (will be checked in next update)
                string url = $"{apiUrl}{playEndpoint}";
                UnityWebRequest request = UnityWebRequest.Get(url);
                request.timeout = 1;
                request.SendWebRequest(); // Start async request
                pendingPlayChecks.Enqueue(request);
            }
            lastEditorPlayCheckTime = currentTime;
        }
        
        // Check pending requests
        while (pendingPlayChecks.Count > 0)
        {
            UnityWebRequest request = pendingPlayChecks.Peek();
            if (request.isDone)
            {
                pendingPlayChecks.Dequeue();
                if (request.result == UnityWebRequest.Result.Success)
                {
                    try
                    {
                        string jsonResponse = request.downloadHandler.text;
                        if (jsonResponse.Contains("\"status\":\"play\"") || jsonResponse.Contains("play_requested"))
                        {
                            Debug.Log($"[COMMAND RECEIVED] AVBridge: ▶️ PLAY command received (OnEditorUpdate) - Python script requested play mode, entering play mode...");
                            Debug.Log($"[COMMAND RECEIVED] AVBridge: Play request response: {jsonResponse}");
                            EditorApplication.isPlaying = true;
                        }
                        else
                        {
                            Debug.Log($"[COMMAND RECEIVED] AVBridge: Play check response (no play request): {jsonResponse}");
                        }
                    }
                    catch (Exception e)
                    {
                        // Silently ignore errors in edit mode
                    }
                }
                request.Dispose();
            }
            else
            {
                // Request still pending, check next frame
                break;
            }
        }
    }
    
    private void OnDestroy()
    {
        if(indicationRendererBound && carController!=null)carController.AppliedIndication.Changed-=SetAppliedIndicationVisual;
        // Unregister editor update callback and clean up pending requests
        #if UNITY_EDITOR
        EditorApplication.update -= OnEditorUpdate;
        while (pendingPlayChecks.Count > 0)
        {
            UnityWebRequest request = pendingPlayChecks.Dequeue();
            if (!request.isDone)
            {
                request.Abort();
            }
            request.Dispose();
        }
        #endif
    }
    #endif
    
    // Standstill camera control has two stages: receive, then actuator copy.
    // Keep the startup brake through the intervening physics tick, including
    // the case where another receipt supersedes the first one before copy.
    void LateUpdate()
    {
        if (driveStartTime >= 0f || !enableAVControl || carController == null ||
            lastControlCommand == null || !lastControlCommand.feedback_deadline_enabled ||
            !carController.TryReleaseCameraParkingBrake(lastControlCommand.trace_session, lastControlCommand.trace_seq))
            return;
        driveStartTime = Time.time;
        StartTrafficWhenDriving();
    }

    private void StartTrafficWhenDriving()
    {
        if (!leadMovementStarted && trafficActors.Count > 0 && driveStartTime >= 0f)
        {
            leadMovementStarted = true;
            foreach (LeadVehicle a in trafficActors) if (a != null) a.StartMovement();
            Debug.Log($"AVBridge: {trafficActors.Count} traffic actor(s) started at driveStartTime={driveStartTime:F2} s.");
        }
    }

    void Update()
    {
        // CRITICAL: Don't send data when Unity is exiting play mode
        // During play mode exit, Update() may still be called but Time.time is frozen
        // This prevents sending duplicate frames with frozen timestamps
        #if UNITY_EDITOR
        if (!EditorApplication.isPlaying)
        {
            return; // Don't send data when exiting play mode
        }
        #endif

        // Lead vehicle synchronized start: fire the one-shot StartMovement() exactly when
        // Python sends its first control command (driveStartTime >= 0).  This is more
        // reliable than the old egoSpeed > 1 m/s trigger, which fired ~1 s after Python
        // connected and could false-fire on suspension settling impulses.
        // With the parking brake (CarController.parkingBrakeHeld), ego stays at its spawn
        // position (Z≈10m) until this same moment — giving a known 20m initial gap.
        // radarMaxRangeM=150m ensures detection is maintained while IDM closes the gap.
        StartTrafficWhenDriving();

        // Detect main-thread hitches (Update gaps) even if FixedUpdate doesn't log them.
        float realtimeNow = Time.realtimeSinceStartup;
        float realtimeGap = realtimeNow - lastUpdateRealtime;
        if (logFrameCountJumps && lastObservedFrameCount >= 0)
        {
            int frameDelta = Time.frameCount - lastObservedFrameCount;
            if (frameDelta > frameCountJumpThreshold)
            {
                Debug.LogWarning(
                    $"[UNITY FRAME JUMP] delta={frameDelta} frame={Time.frameCount} " +
                    $"time={Time.time:F3} unscaled={Time.unscaledTime:F3} realtimeGap={realtimeGap:F3}s"
                );
            }
        }
        lastObservedFrameCount = Time.frameCount;
        if (logUpdateHitches && realtimeGap > updateHitchThresholdSeconds)
        {
            if (realtimeNow - lastUpdateHitchLogRealtime > updateHitchCooldownSeconds)
            {
                float timeSinceStartup = Time.time;
                float unscaledTime = Time.unscaledTime;
                float fixedDelta = Time.fixedDeltaTime;
                int vSync = QualitySettings.vSyncCount;
                int targetFps = Application.targetFrameRate;
                string targetFpsText = targetFps <= 0 ? "platform default" : targetFps.ToString();
                Debug.LogWarning(
                    $"[UNITY HITCH] Update gap {realtimeGap:F3}s frame={Time.frameCount} " +
                    $"dt={Time.deltaTime:F4} sdt={Time.smoothDeltaTime:F4} " +
                    $"udt={Time.unscaledDeltaTime:F4} timescale={Time.timeScale:F2} " +
                    $"time={timeSinceStartup:F3} unscaled={unscaledTime:F3} fixedDt={fixedDelta:F3} " +
                    $"vSync={vSync} targetFps={targetFpsText}"
                );
                lastUpdateHitchLogRealtime = realtimeNow;
            }
        }
        if (logUpdateGapSummary && updateGapSummaryFrames > 0 && lastUpdateRealtime > 0f)
        {
            updateGapSampleCount += 1;
            updateGapSum += realtimeGap;
            if (realtimeGap > updateGapMax)
            {
                updateGapMax = realtimeGap;
            }

            if (updateGapSampleCount >= updateGapSummaryFrames)
            {
                float avgGap = updateGapSum / Mathf.Max(1, updateGapSampleCount);
                Debug.Log(
                    $"[UNITY UPDATE GAP] max={updateGapMax:F4}s avg={avgGap:F4}s " +
                    $"frames={updateGapSampleCount} frame={Time.frameCount} time={Time.time:F3} " +
                    $"stateQueuePeak={stateQueueHighWater} stateWaitMaxMs={stateWaitMaxMs:F2} " +
                    $"statePostMaxMs={statePostMaxMs:F2} stateSupersededTotal={stateSuperseded} " +
                    $"statePostErrorsTotal={stateSendFailures}"
                );
                stateQueueHighWater = pendingVehicleStateSends.Count;
                stateWaitMaxMs = statePostMaxMs = 0f;
                updateGapSampleCount = 0;
                updateGapSum = 0f;
                updateGapMax = 0f;
            }
        }
        lastUpdateRealtime = realtimeNow;
        
        // Update AV control state
        if (enableAVControl != carController.avControlEnabled)
        {
            carController.avControlEnabled = enableAVControl;
        }
        
        // Check for shutdown signal periodically
        if (Time.time - lastShutdownCheckTime >= shutdownCheckInterval)
        {
            StartCoroutine(CheckShutdownSignal());
            lastShutdownCheckTime = Time.time;
        }
        
        // A bounded camera command must not wait for the slower sensor-publication
        // cadence. Poll at the render cadence while that source is active, retaining
        // one in-flight request. Repeated GETs preserve the original command identity
        // and absolute physics deadline; they cannot renew observation freshness.
        if (!useFixedUpdateBridgeLoop && cameraFeedbackPollingActive && enableAVControl && !controlRequestInFlight)
        {
            StartCoroutine(RequestControlCommands(currentUpdateSequence));
        }

        // Send vehicle state and receive control commands (Update-driven when not GT sync).
        if (!useFixedUpdateBridgeLoop)
        {
            if (!updateInFlight && Time.time - lastUpdateTime >= updateInterval)
            {
                StartCoroutine(UpdateAVStack());
                lastUpdateTime = Time.time;
            }
            else if (updateInFlight && logBridgeTimings && showDebugInfo)
            {
                float inFlightDuration = Time.realtimeSinceStartup - updateStartRealtime;
                if (inFlightDuration > bridgeTimingWarnThreshold &&
                    Time.realtimeSinceStartup - lastUpdateStallLogRealtime > bridgeStallLogCooldownSeconds)
                {
                    Debug.LogWarning(
                        $"AVBridge: UpdateAVStack still in flight (id={currentUpdateSequence}, " +
                        $"elapsed={inFlightDuration:F3}s, frame={Time.frameCount}, time={Time.time:F3}s)"
                    );
                    lastUpdateStallLogRealtime = Time.realtimeSinceStartup;
                }
            }
        }
    }

    void FixedUpdate()
    {
        UpdateDriverGapResponses();
        UpdateReactiveTrafficLeaders();
        if(responseOperatingSupport!=null)responseOperatingSupport.Observe(ResponseDisplaySupport.Capture());
        ObserveDepartureExperiment();
        ObserveResponseQualification();
        if (!useFixedUpdateBridgeLoop)
        {
            return;
        }
        if (!updateInFlight)
        {
            StartCoroutine(UpdateAVStack());
            lastUpdateTime = Time.time;
        }
    }
    
    // CRITICAL: Initialize all cached values before first frame
    // This ensures Python receives valid data from frame 0, not -1.0 or null
    void InitializeCachedValues()
    {
        // Initialize camera8mScreenY cache - calculate it once before first frame
        if (cachedCamera8mScreenY < 0 && cameraCapture != null && cameraCapture.targetCamera != null && carController != null)
        {
            CalculateCamera8mScreenY();
        }
        
        // Initialize lastCameraPosition and lastCameraRotation for change detection
        if (cameraCapture != null && cameraCapture.targetCamera != null)
        {
            lastCameraPosition = cameraCapture.targetCamera.transform.position;
            lastCameraRotation = cameraCapture.targetCamera.transform.rotation;
        }
        
        // Initialize lastCamera8mScreenYRecalcTime to force first calculation
        lastCamera8mScreenYRecalcTime = -camera8mScreenYRecalcInterval; // Force calculation on first frame
        
        if (showDebugInfo)
        {
            Debug.Log($"AVBridge.InitializeCachedValues: cachedCamera8mScreenY = {cachedCamera8mScreenY:F1}px");
        }
    }
    
    // Extract camera8mScreenY calculation into separate method for reuse
    void CalculateCamera8mScreenY()
    {
        if (cameraCapture == null || cameraCapture.targetCamera == null || carController == null)
        {
            return;
        }
        
        float imageY = CalculateCameraScreenYAtDistance(8.0f);
        if (imageY > 0)
        {
            cachedCamera8mScreenY = imageY;
            lastCameraPosition = cameraCapture.targetCamera.transform.position;
            lastCameraRotation = cameraCapture.targetCamera.transform.rotation;
            lastCamera8mScreenYRecalcTime = Time.time;
            if (showDebugInfo)
            {
                Debug.Log($"AVBridge.CalculateCamera8mScreenY: Calculated camera8mScreenY = {cachedCamera8mScreenY:F1}px");
            }
        }
    }

    float CalculateCameraScreenYAtDistance(float distanceMeters)
    {
        if (cameraCapture == null || cameraCapture.targetCamera == null || carController == null)
        {
            return -1.0f;
        }
        if (distanceMeters <= 0.01f)
        {
            return -1.0f;
        }
        
        Camera avCamera = cameraCapture.targetCamera;
        Vector3 cameraPos = avCamera.transform.position;
        Vector3 cameraForward = avCamera.transform.forward;
        Vector3 pointDirection = cameraPos + cameraForward * distanceMeters;
        
        // Project point onto ground plane
        float carY = carController.transform.position.y;
        float groundHeight = (carY < 0.25f) ? 0.0f : (carY - 0.5f);
        float t = (groundHeight - cameraPos.y) / cameraForward.y;
        
        Vector3 pointOnGround;
        if (cameraForward.y >= 0)
        {
            pointOnGround = pointDirection;
            pointOnGround.y = groundHeight;
        }
        else if (t <= 0)
        {
            return -1.0f;
        }
        else
        {
            pointOnGround = cameraPos + cameraForward * t;
            float distanceToGround = Vector3.Distance(cameraPos, pointOnGround);
            if (distanceToGround > distanceMeters)
            {
                pointOnGround = pointDirection;
                pointOnGround.y = groundHeight;
            }
        }
        
        Vector3 screenPoint = avCamera.WorldToScreenPoint(pointOnGround);
        if (screenPoint.z < 0 || screenPoint.y <= 0.1f || screenPoint.y >= Screen.height - 0.1f)
        {
            return -1.0f;
        }
        
        float screenY = screenPoint.y;
        if (screenY < 1.0f || screenY > Screen.height - 1.0f)
        {
            return -1.0f;
        }
        
        float imageHeight = cameraCapture.captureHeight;
        return imageHeight - screenY;
    }
    
    IEnumerator UpdateAVStack()
    {
        updateInFlight = true;
        updateSequence += 1;
        int updateId = updateSequence;
        currentUpdateSequence = updateId;
        updateStartRealtime = Time.realtimeSinceStartup;
        try
        {
        // CRITICAL: Double-check play mode state (may have changed during coroutine wait)
        // This prevents sending data during play mode exit transition
        #if UNITY_EDITOR
        if (!EditorApplication.isPlaying)
        {
            yield break; // Don't send data when exiting play mode
        }
        #endif
        
        // Get current vehicle state
        VehicleState currentState = carController.GetVehicleState();
        currentState.requestId = updateId;
        currentState.unitySendRealtime = Time.realtimeSinceStartup;
        currentState.unitySendUtcMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        SyncPacketSourceBundleContext sourceBundle = CreateSourceBundleContext(
            updateId,
            currentState.unityFrameCount,
            currentState.unityTime
        );
        sourceBundle.vehicleStateBuilt = true;
        sourceBundle.cameraRequestDispositionCode = "pending";
        string sourcePacketKey = sourceBundle.packetKey;
        if (cameraCapture != null)
        {
            SyncPacketContextRegistrationResult registration =
                cameraCapture.RegisterSyncPacketContext(sourceBundle);
            sourceBundle.cameraRequestDispositionCode = registration.dispositionCode ?? sourceBundle.cameraRequestDispositionCode;
            if (registration.attempted && !registration.accepted)
            {
                sourceBundle.cameraRequestRejectedReason = registration.rejectedReason ?? "";
                if (string.IsNullOrEmpty(sourceBundle.cameraRequestRejectedReason))
                {
                    sourceBundle.cameraRequestRejectedReason = "camera_request_rejected";
                }
                string abortReason = "bundle_aborted_camera_request_rejected";
                if (
                    sourceBundle.cameraRequestRejectedReason == "out_of_budget" ||
                    sourceBundle.cameraRequestRejectedReason == "queue_full"
                )
                {
                    abortReason = "bundle_aborted_camera_request_budget_exceeded";
                }
                AbortSourceBundleBeforeVehicleSend(
                    sourceBundle,
                    abortReason,
                    sourceBundle.cameraRequestDispositionCode,
                    ""
                );
            }
            currentState.syncPacketKey = sourcePacketKey;
            currentState.syncPacketCameraFrameId = cameraCapture.LatestSyncPacketFrameId;
            currentState.syncPacketCameraUnityFrameCount = cameraCapture.LatestSyncPacketUnityFrameCount;
            currentState.syncPacketCameraTimestamp = cameraCapture.LatestSyncPacketTimestamp;
        }
        else
        {
            sourceBundle.cameraRequestAttempted = false;
            sourceBundle.cameraRequestAccepted = false;
            sourceBundle.cameraRequestRejectedReason = "camera_capture_missing";
            sourceBundle.cameraRequestSkippedReason = "camera_capture_missing";
            sourceBundle.cameraRequestDispositionCode = "skipped_camera_capture_missing";
            AbortSourceBundleBeforeVehicleSend(
                sourceBundle,
                "bundle_aborted_camera_request_not_attempted",
                sourceBundle.cameraRequestDispositionCode,
                sourceBundle.cameraRequestSkippedReason
            );
            currentState.syncPacketKey = sourcePacketKey;
            currentState.syncPacketCameraFrameId = -1;
            currentState.syncPacketCameraUnityFrameCount = -1;
            currentState.syncPacketCameraTimestamp = -1.0f;
        }
        if (!sourceBundle.cameraRequestAttempted && !sourceBundle.bundleAbortedBeforeVehicleSend)
        {
            sourceBundle.cameraRequestSkippedReason = "request_branch_not_reached";
            sourceBundle.cameraRequestDispositionCode = "skipped_request_branch_not_reached";
            AbortSourceBundleBeforeVehicleSend(
                sourceBundle,
                "bundle_aborted_camera_request_not_attempted",
                sourceBundle.cameraRequestDispositionCode,
                sourceBundle.cameraRequestSkippedReason
            );
        }
        ApplySourceBundleSnapshot(currentState, sourceBundle);

        if (logFrameCountJumps && lastSentUnityTime > 0f)
        {
            float unityTimeGap = currentState.unityTime - lastSentUnityTime;
            int frameGap = currentState.unityFrameCount - lastSentUnityFrameCount;
            if (unityTimeGap > unityTimeJumpThresholdSeconds)
            {
                Debug.LogWarning(
                    $"[UNITY TIME JUMP] gap={unityTimeGap:F3}s frames={frameGap} " +
                    $"frame={currentState.unityFrameCount} time={currentState.unityTime:F3}"
                );
            }
        }
        lastSentUnityTime = currentState.unityTime;
        lastSentUnityFrameCount = currentState.unityFrameCount;
        
        // CRITICAL: Initialize camera8mScreenY to cached value (or -1.0 if never calculated)
        // This ensures we use cached value when not recalculating, preventing -1.0 from being sent
        // when we have a valid cached value
        currentState.camera8mScreenY = cachedCamera8mScreenY;
        
        // Add ground truth data if available
        if (groundTruthReporter != null)
        {
            float lookaheadDistance = groundTruthReporter.groundTruthLookaheadDistance;
            if (lookaheadDistance <= 0.01f)
            {
                lookaheadDistance = 8.0f;
            }
            currentState.groundTruthLookaheadDistance = lookaheadDistance;
            float lookaheadScreenY = CalculateCameraScreenYAtDistance(lookaheadDistance);
            currentState.cameraLookaheadScreenY = lookaheadScreenY > 0 ? lookaheadScreenY : -1.0f;
            // FIXED: Calculate ground truth at 8m lookahead to match perception evaluation distance
            // This ensures green lines in visualizer align with orange/red lines at the black line (y=350px)
            var (leftLaneLineX, rightLaneLineX) = groundTruthReporter.GetLanePositionsAtLookahead(lookaheadDistance);
            currentState.groundTruthLeftLaneLineX = leftLaneLineX;
            currentState.groundTruthRightLaneLineX = rightLaneLineX;
            // Export both lookahead and at-car selected-lane-center geometry.
            // These remain useful for debug/perception alignment, but the control
            // GT cross-track should come from the dedicated road-frame field below.
            int selectedLaneIndex = groundTruthReporter.GetSelectedLaneIndex();
            int egoLaneIndex = groundTruthReporter.GetConfiguredEgoLaneIndex();
            float laneCenterAtLookahead = groundTruthReporter.GetLaneCenterAtLookahead(
                lookaheadDistance,
                selectedLaneIndex
            );
            currentState.groundTruthLaneCenterX = laneCenterAtLookahead;
            currentState.groundTruthLaneCenterXLookahead = laneCenterAtLookahead;
            currentState.groundTruthLaneCenterXAtCar = groundTruthReporter.GetLaneCenterAtCar(
                selectedLaneIndex
            );
            currentState.groundTruthSelectedLaneIndex = selectedLaneIndex;
            currentState.groundTruthEgoLaneIndex = egoLaneIndex;
            currentState.groundTruthLaneCount = groundTruthReporter.GetLaneCount();
            currentState.groundTruthLaneWidthM = groundTruthReporter.GetLaneWidthMeters();
            currentState.groundTruthLaneChangePermitted = groundTruthReporter.GetLaneChangePermitted();   // Phase 3: the road's rule, recorded as the arm
            currentState.groundTruthLaneSelectionSource = groundTruthReporter.GetLaneSelectionSource();
            currentState.groundTruthLaneSelectionReason = groundTruthReporter.GetLaneSelectionReason();
            currentState.groundTruthLaneSelectionMatchesEgo = groundTruthReporter.SelectedLaneMatchesEgoLane();
            currentState.groundTruthEgoLaneCenterXAtCar = groundTruthReporter.GetEgoLaneCenterAtCar();
            
            // NEW: Add path heading for path-based steering
            float desiredHeading = groundTruthReporter.GetDesiredHeading(5.0f);
            currentState.groundTruthDesiredHeading = desiredHeading;
            currentState.groundTruthPathCurvature = groundTruthReporter.GetPathCurvature();

            // Oracle centerline samples (instrumentation-only).
            currentState.oracleSamplesEnabled = enableOracleSamples;
            currentState.oracleHorizonMeters = Mathf.Clamp(oracleHorizonMeters, 0.5f, 30.0f);
            currentState.oraclePointSpacingMeters = Mathf.Max(0.1f, oraclePointSpacingMeters);
            if (enableOracleSamples)
            {
                float[] oracleSamples = groundTruthReporter.GetOracleTrajectorySamplesVehicle(
                    currentState.oracleHorizonMeters,
                    currentState.oraclePointSpacingMeters
                );
                float[] oracleWorldSamples = groundTruthReporter.GetOracleTrajectorySamplesWorld(
                    currentState.oracleHorizonMeters,
                    currentState.oraclePointSpacingMeters
                );
                currentState.oracleTrajectoryXY = oracleSamples ?? new float[0];
                currentState.oracleTrajectoryWorldXYZ = oracleWorldSamples ?? new float[0];
                currentState.oraclePointCount = currentState.oracleTrajectoryXY.Length / 2;
                int oracleWorldPointCount = currentState.oracleTrajectoryWorldXYZ.Length / 3;
                float[] oracleScreenSamples = new float[oracleWorldPointCount * 2];
                for (int i = 0; i < oracleScreenSamples.Length; i++)
                {
                    oracleScreenSamples[i] = -1.0f;
                }
                Camera avCamera = cameraCapture != null ? cameraCapture.targetCamera : null;
                if (avCamera != null && cameraCapture != null && oracleWorldPointCount > 0)
                {
                    float imageWidth = Mathf.Max(1.0f, cameraCapture.captureWidth);
                    float imageHeight = Mathf.Max(1.0f, cameraCapture.captureHeight);
                    float screenWidth = Mathf.Max(1.0f, avCamera.pixelWidth);
                    float screenHeight = Mathf.Max(1.0f, avCamera.pixelHeight);
                    for (int i = 0; i < oracleWorldPointCount; i++)
                    {
                        int baseIdx = 3 * i;
                        Vector3 oracleWorldPoint = new Vector3(
                            currentState.oracleTrajectoryWorldXYZ[baseIdx],
                            currentState.oracleTrajectoryWorldXYZ[baseIdx + 1],
                            currentState.oracleTrajectoryWorldXYZ[baseIdx + 2]
                        );
                        Vector3 screenPoint = avCamera.WorldToScreenPoint(oracleWorldPoint);
                        if (screenPoint.z <= 0.0f) continue;
                        if (screenPoint.x < 0.0f || screenPoint.x > screenWidth || screenPoint.y < 0.0f || screenPoint.y > screenHeight)
                        {
                            continue;
                        }
                        float imageX = (screenPoint.x / screenWidth) * imageWidth;
                        float imageY = imageHeight - ((screenPoint.y / screenHeight) * imageHeight);
                        oracleScreenSamples[2 * i] = imageX;
                        oracleScreenSamples[2 * i + 1] = imageY;
                    }
                }
                currentState.oracleTrajectoryScreenXY = oracleScreenSamples;
            }
            else
            {
                currentState.oracleTrajectoryXY = new float[0];
                currentState.oracleTrajectoryWorldXYZ = new float[0];
                currentState.oracleTrajectoryScreenXY = new float[0];
                currentState.oraclePointCount = 0;
            }

            // Right-lane fiducials for projection diagnostics.
            currentState.rightLaneFiducialsEnabled = enableRightLaneFiducials;
            currentState.rightLaneFiducialsHorizonMeters = Mathf.Clamp(rightLaneFiducialsHorizonMeters, 1.0f, 40.0f);
            currentState.rightLaneFiducialsSpacingMeters = Mathf.Clamp(rightLaneFiducialsSpacingMeters, 1.0f, 10.0f);
            if (enableRightLaneFiducials)
            {
                Vector3[] fiducialWorldPoints;
                float[] fiducialsVehicleMonotonic;
                float[] fiducialsVehicleTrue = groundTruthReporter.GetRightLaneLineFiducialsVehicle(
                    currentState.rightLaneFiducialsHorizonMeters,
                    currentState.rightLaneFiducialsSpacingMeters,
                    out fiducialsVehicleMonotonic,
                    out fiducialWorldPoints
                );
                currentState.rightLaneFiducialsVehicleTrueXY = fiducialsVehicleTrue ?? new float[0];
                currentState.rightLaneFiducialsVehicleMonotonicXY = fiducialsVehicleMonotonic ?? new float[0];
                // Backward-compat alias: legacy field now maps to true vehicle-frame fiducials.
                currentState.rightLaneFiducialsVehicleXY = currentState.rightLaneFiducialsVehicleTrueXY;
                int pointCount = currentState.rightLaneFiducialsVehicleTrueXY.Length / 2;
                currentState.rightLaneFiducialsPointCount = pointCount;
                float[] worldSamples = new float[pointCount * 3];
                if (fiducialWorldPoints != null)
                {
                    int usableCount = Mathf.Min(pointCount, fiducialWorldPoints.Length);
                    for (int i = 0; i < usableCount; i++)
                    {
                        Vector3 wp = fiducialWorldPoints[i];
                        worldSamples[3 * i] = wp.x;
                        worldSamples[3 * i + 1] = wp.y;
                        worldSamples[3 * i + 2] = wp.z;
                    }
                }
                currentState.rightLaneFiducialsWorldXYZ = worldSamples;

                float[] screenSamples = new float[pointCount * 2];
                for (int i = 0; i < screenSamples.Length; i++)
                {
                    screenSamples[i] = -1.0f;
                }
                Camera avCamera = cameraCapture != null ? cameraCapture.targetCamera : null;
                if (avCamera != null && cameraCapture != null && fiducialWorldPoints != null)
                {
                    float imageWidth = Mathf.Max(1.0f, cameraCapture.captureWidth);
                    float imageHeight = Mathf.Max(1.0f, cameraCapture.captureHeight);
                    // Use camera pixel dimensions, not global screen dimensions.
                    // WorldToScreenPoint is reported in camera pixel space (or its target texture space).
                    float screenWidth = Mathf.Max(1.0f, avCamera.pixelWidth);
                    float screenHeight = Mathf.Max(1.0f, avCamera.pixelHeight);
                    int usableCount = Mathf.Min(pointCount, fiducialWorldPoints.Length);
                    for (int i = 0; i < usableCount; i++)
                    {
                        Vector3 screenPoint = avCamera.WorldToScreenPoint(fiducialWorldPoints[i]);
                        if (screenPoint.z <= 0.0f) continue;
                        if (screenPoint.x < 0.0f || screenPoint.x > screenWidth || screenPoint.y < 0.0f || screenPoint.y > screenHeight)
                        {
                            continue;
                        }
                        float imageX = (screenPoint.x / screenWidth) * imageWidth;
                        float imageY = imageHeight - ((screenPoint.y / screenHeight) * imageHeight);
                        screenSamples[2 * i] = imageX;
                        screenSamples[2 * i + 1] = imageY;
                    }
                }
                currentState.rightLaneFiducialsScreenXY = screenSamples;
            }
            else
            {
                currentState.rightLaneFiducialsVehicleXY = new float[0];
                currentState.rightLaneFiducialsVehicleTrueXY = new float[0];
                currentState.rightLaneFiducialsVehicleMonotonicXY = new float[0];
                currentState.rightLaneFiducialsWorldXYZ = new float[0];
                currentState.rightLaneFiducialsScreenXY = new float[0];
                currentState.rightLaneFiducialsPointCount = 0;
            }
            
            // NEW: Add debug information about road center positions (for diagnosing offset issues)
            var (roadCenterAtCar, roadCenterAtLookahead, referenceT, carT) = groundTruthReporter.GetRoadCenterDebugInfo(lookaheadDistance);
            currentState.roadCenterAtCarX = roadCenterAtCar.x;
            currentState.roadCenterAtCarY = roadCenterAtCar.y;
            currentState.roadCenterAtCarZ = roadCenterAtCar.z;
            currentState.roadCenterAtLookaheadX = roadCenterAtLookahead.x;
            currentState.roadCenterAtLookaheadY = roadCenterAtLookahead.y;
            currentState.roadCenterAtLookaheadZ = roadCenterAtLookahead.z;
            currentState.roadCenterReferenceT = referenceT;
            var (roadHeadingDeg, carHeadingDeg, headingDeltaDeg, roadLateralOffset) =
                groundTruthReporter.GetRoadFrameMetrics();
            currentState.roadHeadingDeg = roadHeadingDeg;
            currentState.carHeadingDeg = carHeadingDeg;
            currentState.headingDeltaDeg = headingDeltaDeg;
            currentState.roadHeadingCenteredTangent = groundTruthReporter.roadHeadingCenteredTangent ? 1 : 0;
            currentState.pathCurvatureHorizontalProjection = groundTruthReporter.pathCurvatureHorizontalProjection ? 1 : 0;
            currentState.gtStationProjectionTraffic = groundTruthReporter.trafficStationContinuous ? 1 : 0;
            currentState.gtStationProjectionEgo = groundTruthReporter.egoStationContinuous ? 1 : 0;
            currentState.gtStationM = groundTruthReporter.lastEgoStationM;
            currentState.trafficVehicleTypedVisuals = LeadVehicle.TypedVisuals ? 1 : 0;
            currentState.spawnAtRideHeight = groundTruthReporter.spawnRideHeightApplied ? 1 : 0;
            currentState.egoInitialSpeedMps = rollingStartAppliedMps;
            currentState.courseDeltaDeg = groundTruthReporter.lastCourseDeltaDeg;
            currentState.bodySlipDeg = groundTruthReporter.lastBodySlipDeg;
            currentState.roadFrameLateralOffset = roadLateralOffset;
            float selectedLaneCenterOffsetRoadFrame = groundTruthReporter.GetLaneCenterOffsetForLane(
                selectedLaneIndex
            );
            currentState.groundTruthSelectedLaneCenterOffsetRoadFrame = selectedLaneCenterOffsetRoadFrame;
            currentState.groundTruthSelectedLaneCrossTrackRoadFrameAtCar =
                roadLateralOffset - selectedLaneCenterOffsetRoadFrame;
            float egoLaneCenterOffsetRoadFrame = groundTruthReporter.GetEgoLaneCenterOffsetRoadFrame();
            currentState.groundTruthEgoLaneCenterOffsetRoadFrame = egoLaneCenterOffsetRoadFrame;
            currentState.groundTruthEgoLaneCrossTrackRoadFrameAtCar =
                roadLateralOffset - egoLaneCenterOffsetRoadFrame;
            float headingRad = roadHeadingDeg * Mathf.Deg2Rad;
            Vector3 roadRight = new Vector3(Mathf.Cos(headingRad), 0f, -Mathf.Sin(headingRad));
            float laneCenterOffset = Vector3.Dot(roadCenterAtLookahead - roadCenterAtCar, roadRight);
            currentState.roadFrameLaneCenterOffset = laneCenterOffset;
            currentState.roadFrameLaneCenterError = roadLateralOffset - laneCenterOffset;
            if (carController != null)
            {
                Vector3 carPos = carController.transform.position;
                Vector3 carForward = carController.transform.forward.normalized;
                Vector3 carRight = Vector3.Cross(Vector3.up, carForward).normalized;
                float vehicleLookaheadOffset = Vector3.Dot(roadCenterAtLookahead - carPos, carRight);
                currentState.vehicleFrameLookaheadOffset = vehicleLookaheadOffset;
            }
            float computedSpeedLimit = groundTruthReporter.GetSpeedLimitAtT(carT);
            float defaultSpeedLimit = groundTruthReporter.GetDefaultSpeedLimit();
            if (computedSpeedLimit > 0f)
            {
                lastNonZeroSpeedLimit = computedSpeedLimit;
            }
            else if (lastNonZeroSpeedLimit > 0f)
            {
                computedSpeedLimit = lastNonZeroSpeedLimit;
            }
            else if (defaultSpeedLimit > 0f)
            {
                // Use top-level track default until per-segment limits are available.
                computedSpeedLimit = defaultSpeedLimit;
                lastNonZeroSpeedLimit = defaultSpeedLimit;
            }
            currentState.speedLimit = computedSpeedLimit;
            float previewDistance = Mathf.Max(0f, speedLimitPreviewDistance);
            float previewDistanceMid = Mathf.Max(0f, speedLimitPreviewDistanceMid);
            float previewDistanceLong = Mathf.Max(0f, speedLimitPreviewDistanceLong);
            float previewSpeedLimit = computedSpeedLimit;
            float previewMinDistance = previewDistance;
            float previewSpeedLimitMid = computedSpeedLimit;
            float previewMinDistanceMid = previewDistanceMid;
            float previewSpeedLimitLong = computedSpeedLimit;
            float previewMinDistanceLong = previewDistanceLong;
            bool previewValid = true;
            if (lastCarT.HasValue)
            {
                float deltaT = Mathf.Abs(carT - lastCarT.Value);
                float wrappedDeltaT = Mathf.Min(deltaT, 1f - deltaT);
                if (wrappedDeltaT > Mathf.Max(0.0f, speedLimitPreviewMaxTDelta))
                {
                    previewValid = false;
                }
            }
            if (previewDistance > 0.01f)
            {
                float pathLength = groundTruthReporter.GetPathLength();
                if (pathLength > 0.01f)
                {
                    previewSpeedLimit = ComputePreviewSpeedLimit(
                        carT,
                        previewDistance,
                        pathLength,
                        computedSpeedLimit,
                        previewValid,
                        out previewMinDistance
                    );
                    previewSpeedLimitMid = ComputePreviewSpeedLimit(
                        carT,
                        previewDistanceMid,
                        pathLength,
                        computedSpeedLimit,
                        previewValid,
                        out previewMinDistanceMid
                    );
                    previewSpeedLimitLong = ComputePreviewSpeedLimit(
                        carT,
                        previewDistanceLong,
                        pathLength,
                        computedSpeedLimit,
                        previewValid,
                        out previewMinDistanceLong
                    );
                    if (previewSpeedLimit <= 0f && lastNonZeroSpeedLimit > 0f)
                    {
                        previewSpeedLimit = lastNonZeroSpeedLimit;
                    }
                    if (previewSpeedLimitMid <= 0f && lastNonZeroSpeedLimit > 0f)
                    {
                        previewSpeedLimitMid = lastNonZeroSpeedLimit;
                    }
                    if (previewSpeedLimitLong <= 0f && lastNonZeroSpeedLimit > 0f)
                    {
                        previewSpeedLimitLong = lastNonZeroSpeedLimit;
                    }
                }
            }
            currentState.speedLimitPreview = previewSpeedLimit;
            currentState.speedLimitPreviewDistance = previewDistance;
            currentState.speedLimitPreviewMinDistance = previewMinDistance;
            currentState.speedLimitPreviewMid = previewSpeedLimitMid;
            currentState.speedLimitPreviewMidDistance = previewDistanceMid;
            currentState.speedLimitPreviewMidMinDistance = previewMinDistanceMid;
            currentState.speedLimitPreviewLong = previewSpeedLimitLong;
            currentState.speedLimitPreviewLongDistance = previewDistanceLong;
            currentState.speedLimitPreviewLongMinDistance = previewMinDistanceLong;
            lastCarT = carT;
            if (showDebugInfo && currentState.speedLimit <= 0f && Time.frameCount % 120 == 0)
            {
                Debug.LogWarning("AVBridge: Speed limit is 0; using fallback (if available). Check track speed limits.");
            }
            if (showDebugInfo && Time.frameCount % 120 == 0)
            {
                Debug.Log(
                    $"AVBridge: SpeedLimit debug t={referenceT:F3} " +
                    $"computed={computedSpeedLimit:F2}m/s default={defaultSpeedLimit:F2}m/s " +
                    $"lastNonZero={lastNonZeroSpeedLimit:F2}m/s"
                );
            }
            if (carController != null)
            {
                carController.speedLimit = currentState.speedLimit;
            }

            // Grade and pitch/roll telemetry (Step 3)
            // NOTE: pitchRad reflects chassis orientation, not road surface.
            // WheelCollider suspension keeps chassis level on slopes.
            // roadGrade (from GroundTruthReporter) is the authoritative grade source.
            if (carController != null)
            {
                Vector3 euler = carController.transform.eulerAngles;
                // Unity euler.x: positive = nose DOWN. Negate for nose-up-positive convention.
                currentState.pitchRad = -Mathf.DeltaAngle(0f, euler.x) * Mathf.Deg2Rad;
                currentState.rollRad = Mathf.DeltaAngle(0f, euler.z) * Mathf.Deg2Rad;
            }
            currentState.roadGrade = groundTruthReporter.GetGradeAtT(carT);

            // Forward radar — Step 5 ACC SphereCast + Doppler model (Phase 4: the candidate is chosen among N actors each frame)
            leadVehicle = SelectForwardRadarCandidate();
            ComputeForwardRadar(currentState);
            PopulateLaneTrafficTable(currentState);
            PopulateTrafficActorState(currentState);

            // Debug: Log ground truth values
            if (showDebugInfo && Time.frameCount % 30 == 0)
            {
                Debug.Log($"GroundTruthReporter: left={leftLaneLineX:F3}m, right={rightLaneLineX:F3}m, center={currentState.groundTruthLaneCenterX:F3}m, desiredHeading={desiredHeading:F1}°");
                Debug.Log($"GroundTruthReporter [DEBUG]: Road center at car=({roadCenterAtCar.x:F3}, {roadCenterAtCar.y:F3}, {roadCenterAtCar.z:F3}), " +
                         $"at lookahead=({roadCenterAtLookahead.x:F3}, {roadCenterAtLookahead.y:F3}, {roadCenterAtLookahead.z:F3}), t={referenceT:F3}");
            }
        }
        
        // NEW: Get camera FOV information (what Unity actually uses)
        // This helps us verify if Unity stores FOV as vertical or horizontal
        if (cameraCapture != null && cameraCapture.targetCamera != null)
        {
            Camera avCamera = cameraCapture.targetCamera;
            // Unity's Camera.fieldOfView ALWAYS returns vertical FOV, regardless of Inspector "Field of View Axis" setting
            float verticalFOV = avCamera.fieldOfView;
            float aspect = (float)avCamera.pixelWidth / (float)avCamera.pixelHeight;
            if (cameraCapture != null && cameraCapture.captureWidth > 0 && cameraCapture.captureHeight > 0)
            {
                // Use capture resolution aspect to match recorded frames (not Game view)
                aspect = (float)cameraCapture.captureWidth / (float)cameraCapture.captureHeight;
            }
            // Calculate horizontal FOV from vertical FOV
            float horizontalFOV = 2.0f * Mathf.Atan(Mathf.Tan(verticalFOV * Mathf.Deg2Rad / 2.0f) * aspect) * Mathf.Rad2Deg;
            
            currentState.cameraFieldOfView = verticalFOV;
            currentState.cameraHorizontalFOV = horizontalFOV;
            
            // NEW: Add camera position and forward direction for debugging alignment
            // CRITICAL: Report camera position as height above GROUND (Y=0), not world Y
            // Car center is at Y = 0.5 (car height = 1m, so bottom is at Y=0, top at Y=1)
            // Camera local Y = 1.2 (relative to car center)
            // Camera world Y = 0.5 + 1.2 = 1.7
            // User wants: camera height above ground = 1.2m (matches Inspector local Y)
            // 
            // SOLUTION: If camera is child of car, use localPosition.y directly (1.2m)
            // This represents the camera's height relative to car center, which the user
            // wants to see as "height above ground" (since car bottom is at ground level)
            Vector3 cameraPos = avCamera.transform.position;
            Vector3 cameraForward = avCamera.transform.forward;
            
            // Calculate camera height above ground
            // If camera is child of car, use localPosition.y (relative to car center)
            // Since car bottom is at ground (Y=0) and car center is at Y=0.5,
            // camera local Y (1.2m) represents height above car center
            // But user wants height above GROUND, which should be: localY + 0.5 = 1.2 + 0.5 = 1.7
            // However, user explicitly said they want 1.2m, so they want local Y, not world Y
            // 
            // INTERPRETATION: User considers "height above ground" to be the camera's local Y
            // (relative to car center), since the car is the reference frame for the camera
            float cameraHeightAboveGround;
            if (avCamera.transform.parent != null)
            {
                // Camera is child of car - use local position Y (relative to car center)
                // User wants this as "height above ground" (1.2m from Inspector)
                cameraHeightAboveGround = avCamera.transform.localPosition.y;
            }
            else
            {
                // Camera is not child of car - calculate from world position
                // FIXED: Handle case where car Y might be locked at 0.0m or 0.5m
                float carY = (carController != null) ? carController.transform.position.y : 0.5f;
                float groundHeight = (carY < 0.25f) ? 0.0f : (carY - 0.5f); // If car Y < 0.25m, assume ground at 0.0m, else use car Y - 0.5m
                cameraHeightAboveGround = cameraPos.y - groundHeight;
            }
            
            // Report camera position (X and Z are world, Y is height above ground)
            currentState.cameraPosX = cameraPos.x;
            currentState.cameraPosY = cameraHeightAboveGround; // Height above ground (local Y if child of car)
            currentState.cameraPosZ = cameraPos.z;
            currentState.cameraForwardX = cameraForward.x;
            currentState.cameraForwardY = cameraForward.y;
            currentState.cameraForwardZ = cameraForward.z;

            // Top-down camera calibration/projection (instrumentation-only).
            if (topDownCamera != null)
            {
                Vector3 tdPos = topDownCamera.transform.position;
                Vector3 tdForward = topDownCamera.transform.forward;
                currentState.topDownCameraPosX = tdPos.x;
                currentState.topDownCameraPosY = tdPos.y; // world Y for projection diagnostics
                currentState.topDownCameraPosZ = tdPos.z;
                currentState.topDownCameraForwardX = tdForward.x;
                currentState.topDownCameraForwardY = tdForward.y;
                currentState.topDownCameraForwardZ = tdForward.z;
                currentState.topDownCameraOrthographicSize = topDownCamera.orthographic
                    ? topDownCamera.orthographicSize
                    : 0.0f;
                currentState.topDownCameraFieldOfView = topDownCamera.orthographic
                    ? 0.0f
                    : topDownCamera.fieldOfView;
            }
            
            // Log once per second to avoid spam
            if (showDebugInfo && Time.frameCount % 30 == 0)
            {
                Debug.Log($"CameraFOV: Unity fieldOfView={verticalFOV:F2}° (vertical), calculated horizontal={horizontalFOV:F2}°");
                Debug.Log($"CameraPos: world=({cameraPos.x:F3}, {cameraPos.y:F3}, {cameraPos.z:F3}), " +
                         $"height_above_ground={currentState.cameraPosY:F3}m, forward=({cameraForward.x:F3}, {cameraForward.y:F3}, {cameraForward.z:F3})");
            }
        }
        
            // NEW: Calculate where 8m appears in camera screen using Unity's actual camera projection
            // This gives us the TRUE y pixel where 8m appears, independent of our simplified camera model
            // CRITICAL: Calculate point 8m ahead on the GROUND (not floating in air)
            // PERFORMANCE: Only recalculate when camera moves significantly or time interval elapsed
            // WorldToScreenPoint() is expensive - don't call it every frame
            bool shouldRecalcCamera8m = false;
            if (cameraCapture != null && cameraCapture.targetCamera != null && carController != null)
            {
                Camera avCamera = cameraCapture.targetCamera;
                Vector3 currentCameraPos = avCamera.transform.position;
                Quaternion currentCameraRot = avCamera.transform.rotation;
                
                // Recalculate if:
                // 1. Time interval elapsed (0.5s)
                // 2. Camera moved significantly (>0.1m)
                // 3. Camera rotated significantly (>5 degrees)
                // 4. Never calculated before (cachedCamera8mScreenY == -1.0f)
                float timeSinceLastRecalc = Time.time - lastCamera8mScreenYRecalcTime;
                float cameraPosChange = Vector3.Distance(currentCameraPos, lastCameraPosition);
                float cameraRotChange = Quaternion.Angle(currentCameraRot, lastCameraRotation);
                
                if (cachedCamera8mScreenY < 0 || 
                    timeSinceLastRecalc >= camera8mScreenYRecalcInterval ||
                    cameraPosChange > 0.1f ||
                    cameraRotChange > 5.0f)
                {
                    shouldRecalcCamera8m = true;
                    lastCameraPosition = currentCameraPos;
                    lastCameraRotation = currentCameraRot;
                    lastCamera8mScreenYRecalcTime = Time.time;
                }
            }
            
            if (shouldRecalcCamera8m && cameraCapture != null && cameraCapture.targetCamera != null && carController != null)
            {
                Camera avCamera = cameraCapture.targetCamera;
                
                // Calculate point 8m ahead along camera's forward direction
                Vector3 cameraPos = avCamera.transform.position;
                Vector3 cameraForward = avCamera.transform.forward;
                Vector3 point8mDirection = cameraPos + cameraForward * 8.0f;
            
            // CRITICAL FIX: Project point DOWN to ground plane (y=0 or road height)
            // The reference point is calculated on the road, so we need the ground point, not a floating point
            // Use car's position as reference for ground height (car is on the road)
            // FIXED: Handle case where car Y might be locked at 0.0m or 0.5m
            // If car Y = 0.0m, then ground is at 0.0m (car bottom is at ground)
            // If car Y = 0.5m, then ground is at 0.0m (car center is 0.5m above ground, bottom at 0.0m)
            float carY = carController.transform.position.y;
            float groundHeight = (carY < 0.25f) ? 0.0f : (carY - 0.5f); // If car Y < 0.25m, assume ground at 0.0m, else use car Y - 0.5m
            
            // Calculate intersection of camera forward ray with ground plane
            // Ray: cameraPos + t * cameraForward
            // Ground plane: y = groundHeight
            // Solve: cameraPos.y + t * cameraForward.y = groundHeight
            float t = (groundHeight - cameraPos.y) / cameraForward.y;
            
            // CRITICAL: Check if camera is looking down (cameraForward.y < 0)
            // If camera is looking down, t will be positive and point will be in front
            // If camera is looking up, t will be negative and point will be behind
            Vector3 point8mOnGround = Vector3.zero; // Initialize to avoid compiler error
            bool shouldCalculate = false;
            
            if (cameraForward.y >= 0)
            {
                // Camera is looking up or horizontal - ground intersection is behind or invalid
                // Fall back to projecting 8m point straight down
                if (showDebugInfo && Time.frameCount % 60 == 0)
                {
                    Debug.LogWarning($"CameraCalibration: Camera is not looking down! cameraForward.y={cameraForward.y:F3}, using fallback projection.");
                }
                point8mOnGround = point8mDirection;
                point8mOnGround.y = groundHeight;
                shouldCalculate = true; // Still try to calculate screen position
            }
            else if (t <= 0)
            {
                // Ground intersection is behind camera - invalid
                if (showDebugInfo && Time.frameCount % 60 == 0)
                {
                    Debug.LogWarning($"CameraCalibration: Ground intersection is BEHIND camera! t={t:F3}, cameraForward.y={cameraForward.y:F3}");
                }
                // Keep -1.0 (already set at start of UpdateAVStack)
                // Skip rest of camera calculation, but continue with rest of UpdateAVStack
                shouldCalculate = false; // Don't calculate - point is invalid
            }
            else
            {
                // Valid ground intersection
                point8mOnGround = cameraPos + cameraForward * t;
                
                // Clamp to 8m distance (if ground intersection is beyond 8m, use 8m point projected down)
                float distanceToGround = Vector3.Distance(cameraPos, point8mOnGround);
                if (distanceToGround > 8.0f)
                {
                    // Ground is further than 8m - project 8m point straight down to ground
                    point8mOnGround = point8mDirection;
                    point8mOnGround.y = groundHeight;
                }
                // else: use ground intersection point (distanceToGround < 8.0f)
                shouldCalculate = true; // Calculate screen position
            }
            
            // Use Unity's actual camera projection to get screen coordinates of GROUND point
            // Only calculate if we have a valid point
            if (shouldCalculate)
            {
                Vector3 screenPoint = avCamera.WorldToScreenPoint(point8mOnGround);
                
                // CRITICAL: Check if point is behind camera or outside view
                // WorldToScreenPoint returns screenPoint.z < 0 if point is behind camera
                // screenPoint.y = 0 or negative if point is outside view or behind
                if (screenPoint.z < 0)
                {
                    // Point is behind camera - invalid!
                    // Keep -1.0 (already set at start of UpdateAVStack)
                    if (showDebugInfo && Time.frameCount % 60 == 0)
                    {
                        Debug.LogWarning($"CameraCalibration: 8m point is BEHIND camera! point8mOnGround={point8mOnGround}, screenPoint.z={screenPoint.z:F2}");
                    }
                }
                else if (screenPoint.y <= 0.1f || screenPoint.y >= Screen.height - 0.1f)
                {
                    // Point is outside camera view (below or above screen)
                    // Use 0.1f tolerance to catch near-zero values that would give 480px
                    // Keep -1.0 (already set at start of UpdateAVStack)
                    if (showDebugInfo && Time.frameCount % 60 == 0)
                    {
                        Debug.LogWarning($"CameraCalibration: 8m point is OUTSIDE camera view! screenY={screenPoint.y:F3}px (Screen.height={Screen.height})");
                    }
                }
                else
                {
                    // Valid point - convert to image coordinates
                    // screenPoint.y is in screen coordinates (0 = bottom, Screen.height = top)
                    // Convert to image coordinates (0 = top, imageHeight = bottom) to match our image format
                    float imageHeight = cameraCapture.captureHeight;
                    float screenY = screenPoint.y;
                    
                    // CRITICAL: Additional safety check - screenY should be well within bounds
                    // If screenY is too close to 0 or Screen.height, the result will be wrong
                    if (screenY < 1.0f || screenY > Screen.height - 1.0f)
                    {
                        // Too close to edge - invalid
                        // Keep -1.0 (already set at start of UpdateAVStack)
                        if (showDebugInfo && Time.frameCount % 60 == 0)
                        {
                            Debug.LogWarning($"CameraCalibration: screenY too close to edge! screenY={screenY:F3}px (Screen.height={Screen.height})");
                        }
                    }
                    else
                    {
                        // Unity's screen coordinates: 0 = bottom, Screen.height = top
                        // Our image coordinates: 0 = top, imageHeight = bottom
                        // Conversion: imageY = imageHeight - screenY
                        float imageY = imageHeight - screenY;
                        cachedCamera8mScreenY = imageY; // Cache the result
                        currentState.camera8mScreenY = imageY;
                        
                        // Debug: Log calibration data periodically
                        if (showDebugInfo && Time.frameCount % 60 == 0)  // Every ~2 seconds
                        {
                            Debug.Log($"CameraCalibration: 8m point on ground at world={point8mOnGround}, screenY={screenY:F1}px, imageY={imageY:F1}px (imageHeight={imageHeight})");
                            Debug.Log($"CameraCalibration: currentState.camera8mScreenY = {currentState.camera8mScreenY:F1}px (will be sent to Python)");
                        }
                    }
                }
            }
            else
            {
                // Use cached value instead of recalculating
                currentState.camera8mScreenY = cachedCamera8mScreenY;
            }
        }
        else
        {
            // Camera not available - use cached value or -1.0
            currentState.camera8mScreenY = cachedCamera8mScreenY;
            if (showDebugInfo && Time.frameCount % 60 == 0)  // Every ~2 seconds
            {
                Debug.LogWarning($"CameraCalibration: Camera not available! cameraCapture={cameraCapture}, targetCamera={(cameraCapture != null ? cameraCapture.targetCamera : null)}");
            }
        }
        
        // Debug: Warn if GroundTruthReporter not found (moved outside camera check)
        if (groundTruthReporter == null && showDebugInfo && Time.frameCount % 90 == 0)  // Log every 3 seconds
        {
            Debug.LogWarning("AVBridge: GroundTruthReporter not found! Ground truth data will be 0.0");
        }
        
        EnqueueVehicleStateSend(currentState, updateId, sourceBundle);
        
        // Request control commands (only if AV control is enabled)
        if (enableAVControl)
        {
            if (!controlRequestInFlight)
            {
                StartCoroutine(RequestControlCommands(updateId));
            }
            else if (logBridgeTimings && showDebugInfo)
            {
                float controlInFlightDuration = Time.realtimeSinceStartup - controlRequestStartRealtime;
                if (controlInFlightDuration > bridgeTimingWarnThreshold)
                {
                    Debug.LogWarning(
                        $"AVBridge: RequestControlCommands still in flight (id={updateId}, " +
                        $"elapsed={controlInFlightDuration:F3}s, frame={Time.frameCount}, time={Time.time:F3}s)"
                    );
                }
            }
        }
        }
        finally
        {
            float totalDuration = Time.realtimeSinceStartup - updateStartRealtime;
            if (logBridgeTimings && showDebugInfo && totalDuration > bridgeTimingWarnThreshold)
            {
                Debug.LogWarning(
                    $"AVBridge: UpdateAVStack slow (id={currentUpdateSequence}, " +
                    $"duration={totalDuration:F3}s, frame={Time.frameCount}, time={Time.time:F3}s)"
                );
            }
            updateInFlight = false;
        }
        yield return null;
    }
    
    // One coroutine owns the FIFO for the entire drain. Releasing ownership
    // after a child POST but before its parent resumes lets a second worker
    // dequeue packets while the first one still has work.
    private IEnumerator VehicleStateSendWorker()
    {
        if (vehicleSenderActive)
            yield break;
        vehicleSenderActive = true;
        try
        {
            string url = $"{apiUrl}{stateEndpoint}";
            while (pendingVehicleStateSends.Count > 0)
            {
                PendingVehicleStateSend pending = pendingVehicleStateSends.Dequeue();
                if (pending == null || pending.state == null)
                    continue;
                VehicleState state = pending.state;
                SyncPacketSourceBundleContext bundle = pending.bundle;
                if (bundle != null && bundle.closed && !bundle.vehicleStateSent && bundle.supersededBeforeSend)
                    continue;

                // Preserve the capture clock. Measure queueing and POST time
                // independently of the clock used to expire camera feedback.
                stateWaitMaxMs = Mathf.Max(stateWaitMaxMs,
                    (Time.realtimeSinceStartup - state.unitySendRealtime) * 1000f);
                ApplySourceBundleSnapshot(state, bundle);
                byte[] payload = Encoding.UTF8.GetBytes(JsonUtility.ToJson(state));
                using (UnityWebRequest request = new UnityWebRequest(url, "POST"))
                {
                    request.uploadHandler = new UploadHandlerRaw(payload);
                    request.downloadHandler = new DownloadHandlerBuffer();
                    request.SetRequestHeader("Content-Type", "application/json");
                    request.timeout = 1;
                    float started = Time.realtimeSinceStartup;
                    yield return request.SendWebRequest();
                    float duration = Time.realtimeSinceStartup - started;
                    statePostMaxMs = Mathf.Max(statePostMaxMs, duration * 1000f);
                    CompleteVehicleStateSend(request, pending.updateId, bundle, duration);
                    lastVehicleState = state;
                }
            }
        }
        finally
        {
            vehicleSenderActive = false;
        }
    }

    private void CompleteVehicleStateSend(UnityWebRequest request, int updateId,
        SyncPacketSourceBundleContext bundle, float duration)
    {
        if (request.result != UnityWebRequest.Result.Success)
        {
            stateSendFailures++;
            if (showDebugInfo)
            {
                Debug.LogWarning(
                    $"AVBridge: Failed to send state (id={updateId}) - {request.error}"
                );
            }
            if (bundle != null && !bundle.closed && !bundle.vehicleStateSent)
            {
                bundle.Close("vehicle_not_sent");
            }
        }
        else if (logBridgeTimings && showDebugInfo && duration > bridgeTimingWarnThreshold)
        {
            Debug.LogWarning(
                $"AVBridge: SendVehicleState slow (id={updateId}, " +
                $"duration={duration:F3}s, frame={Time.frameCount}, time={Time.time:F3}s)"
            );
        }
        if (request.result == UnityWebRequest.Result.Success && bundle != null)
        {
            bundle.vehicleStateSent = true;
            bundle.TryMarkComplete();
            if (bundle.closed)
            {
                activeSourceBundles.Remove(bundle.packetKey);
                RefreshSourceBundleInflightCounts();
            }
        }
    }

    IEnumerator CheckPlayRequest()
    {
        // Check if Python script is requesting Unity to start playing (use GET, not POST)
        // Only works in Unity Editor (not in builds)
        #if UNITY_EDITOR
        if (EditorApplication.isPlaying)
        {
            // Already playing, no need to check
            yield break;
        }
        
        string url = $"{apiUrl}{playEndpoint}";
        
        using (UnityWebRequest request = UnityWebRequest.Get(url))
        {
            request.timeout = 1; // Short timeout for quick check
            yield return request.SendWebRequest();
            
            if (request.result == UnityWebRequest.Result.Success)
            {
                // Parse response to check if play was requested
                try
                {
                    string jsonResponse = request.downloadHandler.text;
                    // Check for play status in response (more flexible matching)
                    if (jsonResponse.Contains("\"status\":\"play\"") || jsonResponse.Contains("play_requested"))
                    {
                        // Python script is requesting play mode - enter play mode
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: ▶️ PLAY command received (CheckPlayRequest) - Python script requested play mode, entering play mode...");
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: Play request response: {jsonResponse}");
                        EditorApplication.isPlaying = true;
                    }
                    else
                    {
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: Play check response (no play request): {jsonResponse}");
                    }
                    // If status is "no_request", do nothing (no play request)
                }
                catch (Exception e)
                {
                    if (showDebugInfo)
                    {
                        Debug.LogWarning($"AVBridge: Error parsing play request response: {e}");
                    }
                }
            }
            else if (request.result == UnityWebRequest.Result.ConnectionError || 
                     request.result == UnityWebRequest.Result.ProtocolError)
            {
                // Connection error - bridge server might not be running yet
                // This is expected if Python script hasn't started yet, so don't log
            }
        }
        #endif
        yield break;
    }
    
    IEnumerator CheckShutdownSignal()
    {
        // Check if AV stack is shutting down (use GET, not POST)
        string url = $"{apiUrl}{shutdownEndpoint}";
        
        using (UnityWebRequest request = UnityWebRequest.Get(url))
        {
            request.timeout = 1; // Short timeout for quick check
            yield return request.SendWebRequest();
            
            if (request.result == UnityWebRequest.Result.Success)
            {
                // Parse response to check if shutdown was requested
                try
                {
                    string jsonResponse = request.downloadHandler.text;
                    // Simple check for shutdown status in response
                    if (jsonResponse.Contains("\"status\":\"shutdown\""))
                    {
                        // AV stack is shutting down - exit play mode gracefully
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: ⚠️ SHUTDOWN command received - AV stack is shutting down, exiting play mode...");
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: Shutdown response: {jsonResponse}");
                        #if UNITY_EDITOR
                        EditorApplication.isPlaying = false;
                        #else
                        Application.Quit();
                        #endif
                    }
                    else
                    {
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: Shutdown check response (not shutdown): {jsonResponse}");
                    }
                    // If status is "running", do nothing (AV stack is active)
                }
                catch (Exception e)
                {
                    if (showDebugInfo)
                    {
                        Debug.LogWarning($"AVBridge: Failed to parse shutdown response - {e.Message}");
                    }
                }
            }
            else if (request.result == UnityWebRequest.Result.ConnectionError)
            {
                // Bridge server is down (AV stack stopped) - exit play mode
                // This handles the case where the script stops the bridge server
                Debug.Log($"[COMMAND RECEIVED] AVBridge: ⚠️ BRIDGE DISCONNECTED - Connection error, exiting play mode...");
                #if UNITY_EDITOR
                EditorApplication.isPlaying = false;
                #else
                Application.Quit();
                #endif
            }
            // Other errors (timeout, etc.) - don't exit play mode
            // (might be temporary network issues)
        }
    }
    
    IEnumerator RequestControlCommands(int updateId)
    {
        if (controlRequestInFlight)
        {
            yield break;
        }

        long sendUtcMs = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        string url = $"{apiUrl}{controlEndpoint}?request_id={updateId}&unity_send_utc_ms={sendUtcMs}";
        if(cameraFeedbackPollingActive && connectedReportingRoad!=null && lastControlCommand!=null &&
           !String.IsNullOrEmpty(lastControlCommand.trace_session) && lastControlCommand.trace_seq>0) {
            url+="&after_trace_session="+UnityWebRequest.EscapeURL(lastControlCommand.trace_session)+"&after_trace_seq="+lastControlCommand.trace_seq;
        }
        
        using (UnityWebRequest request = UnityWebRequest.Get(url))
        {
            request.timeout = 1;
            controlRequestInFlight = true;
            controlRequestStartRealtime = Time.realtimeSinceStartup;
            float startRealtime = Time.realtimeSinceStartup;
            try
            {
                yield return request.SendWebRequest();
            }
            finally
            {
                controlRequestInFlight = false;
            }
            float duration = Time.realtimeSinceStartup - startRealtime;
            
            if (request.result == UnityWebRequest.Result.Success)
            {
                try
                {
                    string jsonResponse = request.downloadHandler.text;
                    
                    if (showDebugInfo && Time.frameCount % 30 == 0)
                    {
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: Control command received - {jsonResponse}");
                    }
                    
                    ControlCommand command = JsonUtility.FromJson<ControlCommand>(jsonResponse);
                    // The matched OFF world has no maneuver authority. Reject before
                    // any route, pose, control, deadline or selected-lane mutation.
                    if (responseNoRequestControl != null) responseNoRequestControl.RequireCommand(command);
                    
                    if (showDebugInfo && Time.frameCount % 30 == 0)
                    {
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: Parsed command - steering={command.steering:F3}, " +
                                 $"throttle={command.throttle:F3}, brake={command.brake:F3}, " +
                                 $"ground_truth_mode={command.ground_truth_mode}, " +
                                 $"ground_truth_speed={command.ground_truth_speed}, " +
                                 $"randomize_start={command.randomize_start}, " +
                                 $"randomize_request_id={command.randomize_request_id}");
                    }
                    
                    // Check ground truth mode - Unity JsonUtility might not deserialize optional fields
                    // So we need to manually parse if needed
                    bool gtMode = command.ground_truth_mode;
                    float gtSpeed = command.ground_truth_speed;
                    bool randomizeStart = command.randomize_start;
                    int randomizeRequestId = command.randomize_request_id;
                    int randomizeSeed = command.randomize_seed;
                    
                    // Fallback: Try to parse from JSON string if JsonUtility didn't work
                    if (!gtMode && jsonResponse.Contains("\"ground_truth_mode\":true"))
                    {
                        Debug.LogWarning("AVBridge: JsonUtility didn't parse ground_truth_mode, parsing manually from JSON");
                        // Simple manual parsing
                        if (jsonResponse.Contains("\"ground_truth_mode\":true"))
                        {
                            gtMode = true;
                        }
                        // Try to extract speed
                        int speedIdx = jsonResponse.IndexOf("\"ground_truth_speed\":");
                        if (speedIdx >= 0)
                        {
                            int startIdx = speedIdx + 21; // Length of "ground_truth_speed":
                            int endIdx = jsonResponse.IndexOf(",", startIdx);
                            if (endIdx < 0) endIdx = jsonResponse.IndexOf("}", startIdx);
                            if (endIdx > startIdx)
                            {
                                string speedStr = jsonResponse.Substring(startIdx, endIdx - startIdx).Trim();
                                if (float.TryParse(speedStr, out float parsedSpeed))
                                {
                                    gtSpeed = parsedSpeed;
                                }
                            }
                        }
                    }

                    // Fallback: Parse random start fields if JsonUtility didn't populate them
                    if (!randomizeStart && jsonResponse.Contains("\"randomize_start\":true"))
                    {
                        randomizeStart = true;
                    }
                    int randomizeIdIdx = jsonResponse.IndexOf("\"randomize_request_id\":", StringComparison.Ordinal);
                    if (randomizeIdIdx >= 0)
                    {
                        int startIdx = randomizeIdIdx + 23; // Length of "randomize_request_id":
                        int endIdx = jsonResponse.IndexOf(",", startIdx);
                        if (endIdx < 0) endIdx = jsonResponse.IndexOf("}", startIdx);
                        if (endIdx > startIdx)
                        {
                            string idStr = jsonResponse.Substring(startIdx, endIdx - startIdx).Trim();
                            if (int.TryParse(idStr, out int parsedId))
                            {
                                randomizeRequestId = parsedId;
                            }
                        }
                    }
                    int randomizeSeedIdx = jsonResponse.IndexOf("\"randomize_seed\":", StringComparison.Ordinal);
                    if (randomizeSeedIdx >= 0)
                    {
                        int startIdx = randomizeSeedIdx + 17; // Length of "randomize_seed":
                        int endIdx = jsonResponse.IndexOf(",", startIdx);
                        if (endIdx < 0) endIdx = jsonResponse.IndexOf("}", startIdx);
                        if (endIdx > startIdx)
                        {
                            string seedStr = jsonResponse.Substring(startIdx, endIdx - startIdx).Trim();
                            if (int.TryParse(seedStr, out int parsedSeed))
                            {
                                randomizeSeed = parsedSeed;
                            }
                        }
                    }
                    
                    if (gtMode)
                    {
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: ✅ ENABLING ground truth mode, speed={gtSpeed} m/s");
                        carController.SetGroundTruthMode(true, gtSpeed);
                    }
                    else if (carController.groundTruthMode)
                    {
                        // Disable ground truth mode if it was enabled but command doesn't request it
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: ⚠️ DISABLING ground truth mode (command.ground_truth_mode=false)");
                        carController.SetGroundTruthMode(false, 0f);
                    }

                    if (randomizeStart && !randomStartHandled)
                    {
                        if (groundTruthReporter == null)
                        {
                            groundTruthReporter = FindObjectOfType<GroundTruthReporter>();
                        }
                        if (groundTruthReporter != null)
                        {
                            Debug.Log("[COMMAND RECEIVED] AVBridge: 🎲 Randomizing start position on oval");
                            groundTruthReporter.SetCarToRandomStart(randomizeSeed);
                            lastRandomizeRequestId = randomizeRequestId;
                            randomStartHandled = true;
                        }
                        else
                        {
                            Debug.LogWarning("AVBridge: GroundTruthReporter not found; cannot randomize start");
                        }
                    }
                    else if (randomizeStart && randomStartHandled)
                    {
                        Debug.Log("[COMMAND RECEIVED] AVBridge: Random start already handled; skipping.");
                    }
                    
                    // Apply scene lighting if requested (-1 = no change)
                    if (command.sun_altitude_deg >= 0f || command.sun_azimuth_deg >= 0f)
                    {
                        ApplySunLighting(command.sun_altitude_deg, command.sun_azimuth_deg);
                    }

                    // CRITICAL: Auto-enable AV control when first command is received
                    // This ensures the car responds to Python commands without manual setup
                    if (!enableAVControl || !carController.avControlEnabled)
                    {
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: ⚠️ Auto-enabling AV control (was disabled)");
                        enableAVControl = true;
                        carController.avControlEnabled = true;
                        carController.avControlPriority = true;
                    }

                    // Lead vehicle StartMovement() is deferred to the first frame where
                    // the ego car is actually applying non-trivial throttle (throttle > 0.02)
                    // to avoid the 30–40 s Python startup window where throttle=0 would give
                    // the lead an uncatchable head start. See Update() below.
                    
                    // Apply control command to vehicle
                    if (showDebugInfo && Time.frameCount % 30 == 0)
                    {
                        Debug.Log($"[COMMAND RECEIVED] AVBridge: Applying controls - steering={command.steering:F3}, throttle={command.throttle:F3}, brake={command.brake:F3}");
                    }
                    if(!String.IsNullOrEmpty(command.route_road_id) &&
                       (!command.feedback_deadline_enabled || Time.fixedTimeAsDouble<=command.feedback_deadline_physics_s)) {
                        if(connectedReportingRoad==null) connectedReportingRoad=FindFirstObjectByType<ConnectedRoadRuntime>();
                        if(connectedReportingRoad==null || groundTruthReporter==null) throw new ArgumentException("Connected reporting runtime unavailable");
                        connectedReportingRoad.SelectReportingRoad(command.route_road_id,command.route_connection_id,command.route_track_sha256,groundTruthReporter);
                        carController.SetReportingRoadContext(connectedReportingRoad.CurrentRoadId,connectedReportingRoad.TrackSha256);
                    }
                    if(departureExperiment!=null&&command.target_lane_index>=0) {
                        var receipt=DepartureReceipt();
                        if(!departureExperiment.AcceptTarget(command.target_lane_index,Time.fixedTimeAsDouble,
                            command.trace_session,command.trace_seq,command.feedback_deadline_enabled,
                            command.feedback_deadline_physics_s,receipt))
                            throw new ArgumentException("Native development departure permission rejected; previous command deadline remains authoritative");
                    }
                    if(responseQualification!=null&&command.target_lane_index>=0) {
                        bool root=connectedReportingRoad!=null&&connectedReportingRoad.IsRootReportingChart;
                        // A connected one-lane branch changes reporting charts,
                        // not the vehicle's physical lane or maneuver authority.
                        int physical=!root&&groundTruthReporter!=null&&groundTruthReporter.GetLaneCount()==1 ? 0 : responsePhysicalLane;
                        if(!responseQualification.AcceptTarget(command.target_lane_index,physical,Time.fixedTimeAsDouble,
                            command.response_qualification_sha256,command.response_path_epoch,command.trace_session,command.trace_seq,
                            command.feedback_deadline_enabled,command.feedback_deadline_physics_s,root))
                            throw new ArgumentException("Current native response qualification rejected new target; original execution/deadline owner retained");
                    }
                    if(command.indication_enabled) EnsureIndicationRenderer();
                    cameraFeedbackPollingActive = command.feedback_deadline_enabled;
                    carController.SetAVControls(
                        command.steering,
                        command.throttle,
                        command.brake,
                        command.trace_session,
                        command.trace_seq,
                        command.feedback_deadline_enabled ? command.feedback_deadline_physics_s : -1,
                        command.indication_enabled,command.indication_target_lane,command.indication_side,
                        groundTruthReporter!=null ? groundTruthReporter.GetLaneCount() : 0,command.indication_hold_applied
                    );
                    // T-CAP-MULTILANE-HIGHWAY Phase 3 (2026-11-12): the planner's target lane drives the selected lane (GT fields + radar association).
                    if (command.target_lane_index >= 0 && groundTruthReporter != null)
                    {
                        // Phase 4 (2026-11-14): a traffic actor with the accel_on_ego_commit profile in the NEW target lane reacts to the ego's commit (scenario L3)
                        if (command.target_lane_index != lastAppliedTargetLaneIndex)
                        {
                            if (lastAppliedTargetLaneIndex >= 0)
                            {
                                foreach (LeadVehicle a in trafficActors)
                                {
                                    TrackWaypointFollower af = a != null ? a.GetComponent<TrackWaypointFollower>() : null;
                                    SpeedProfiler ap = a != null ? a.GetComponent<SpeedProfiler>() : null;
                                    if (af != null && ap != null && af.laneIndex == command.target_lane_index && ap.profileType == "accel_on_ego_commit")
                                    {
                                        ap.TriggerEgoCommit();
                                        Debug.Log($"AVBridge: ego committed to lane {command.target_lane_index} — traffic actor in that lane triggered (accel_on_ego_commit).");
                                    }
                                }
                            }
                            lastAppliedTargetLaneIndex = command.target_lane_index;
                        }
                        groundTruthReporter.SetSelectedLane(command.target_lane_index);
                    }
                    
                    lastControlCommand = command;
                    // T-CAP-ROLLING-START (2026-11-25): the stack asks for the rolling start once its models are loaded — at spawn the car would
                    // coast through the load window with nobody steering. One shot: velocity, brake release and the actors' start together.
                    if (driveStartTime < 0f && command.rolling_start_speed_mps > 0f && carController != null
                        && carController.StartRolling(command.rolling_start_speed_mps))
                    {
                        driveStartTime = Time.time;
                        rollingStartAppliedMps = command.rolling_start_speed_mps;
                        Debug.Log($"AVBridge: rolling start at {rollingStartAppliedMps:F2} m/s, t={driveStartTime:F2}s — parking brake released, traffic starting.");
                    }
                    // Require a non-trivial throttle command before releasing the parking brake
                    // and starting the lead vehicle. The bridge returns cached throttle=0 for the
                    // ~29s Python model-load window; acting on those zero commands gives the lead
                    // an uncatchable head start (29s × 12 m/s = 348m > 150m radar range).
                    if (driveStartTime < 0f && !command.feedback_deadline_enabled && command.throttle > 0.05f)
                    {
                        driveStartTime = Time.time;
                        // Release the startup parking brake so ego can move.
                        // Also triggers the lead vehicle StartMovement() via Update() this frame.
                        if (carController != null)
                            carController.parkingBrakeHeld = false;
                        Debug.Log($"AVBridge: First real Python command (throttle={command.throttle:F3}) at t={driveStartTime:F2}s — parking brake released, lead vehicle starting.");
                    }
                }
                catch (Exception e)
                {
                    if (showDebugInfo)
                    {
                        Debug.LogWarning($"AVBridge: Failed to parse control command - {e.Message}");
                    }
                }
            }
            else
            {
                if (showDebugInfo)
                {
                    Debug.LogWarning(
                        $"AVBridge: Failed to get control commands (id={updateId}) - {request.error}"
                    );
                }
            }
            
            if (logBridgeTimings && showDebugInfo && duration > bridgeTimingWarnThreshold)
            {
                Debug.LogWarning(
                    $"AVBridge: RequestControlCommands slow (id={updateId}, " +
                    $"duration={duration:F3}s, frame={Time.frameCount}, time={Time.time:F3}s)"
                );
            }
        }
        // Coroutine completion resumes after Update. Waiting for the next Update
        // to start another poll inserts an idle render frame (30Hz at60Hz).
        // Keep exactly one request continuously in flight for bounded camera
        // feedback. The new coroutine yields on its request; no busy-wait or
        // recursive synchronous polling. Legacy and fixed-step GT paths retain
        // their publication-driven polling.
        if (cameraFeedbackPollingActive && enableAVControl && !useFixedUpdateBridgeLoop && isActiveAndEnabled)
        {
            StartCoroutine(RequestControlCommands(currentUpdateSequence));
        }
    }
    
    IEnumerator SendUnityFeedback()
    {
        // Send Unity feedback periodically to Python for recording
        // This eliminates the need to check Unity console manually
        while (true)
        {
            yield return new WaitForSeconds(feedbackSendInterval);
            
            if (carController == null)
            {
                continue;
            }
            
            // Collect feedback data
            UnityFeedback feedback = new UnityFeedback();
            feedback.timestamp = Time.time;
            feedback.unity_frame_count = Time.frameCount;
            feedback.unity_time = Time.time;
            
            // Control status
            feedback.ground_truth_mode_active = carController.groundTruthMode;
            feedback.control_command_received = (lastControlCommand != null);
            feedback.actual_steering_applied = carController.steerInput * carController.maxSteerAngle;
            feedback.actual_throttle_applied = carController.throttleInput;
            feedback.actual_brake_applied = carController.brakeInput;
            feedback.chassis_ground_min_clearance_m = carController.GetChassisGroundMinClearanceM();
            feedback.chassis_ground_effective_min_clearance_m = carController.GetChassisGroundMinClearanceM();
            feedback.chassis_ground_clearance_m = carController.GetChassisGroundClearanceM();
            feedback.chassis_ground_penetration_m = carController.GetChassisGroundPenetrationM();
            feedback.chassis_ground_contact = carController.GetChassisGroundContact();
            feedback.wheel_grounded_count = carController.GetWheelGroundedCount();
            feedback.wheel_colliders_ready = carController.GetWheelCollidersReady();
            feedback.force_fallback_active = carController.GetForceFallbackActive();
            
            // Ground truth data status
            if (groundTruthReporter != null)
            {
                feedback.ground_truth_reporter_enabled = groundTruthReporter.enabled;
                feedback.ground_truth_data_available = groundTruthReporter.enabled;
                
                // Check if path curvature is being calculated
                float curvature = groundTruthReporter.GetPathCurvature();
                feedback.path_curvature_calculated = (Mathf.Abs(curvature) > 1e-6f);
            }
            else
            {
                feedback.ground_truth_reporter_enabled = false;
                feedback.ground_truth_data_available = false;
                feedback.path_curvature_calculated = false;
            }
            
            // Car controller mode
            feedback.car_controller_mode = carController.groundTruthMode ? "ground_truth" : "physics";
            feedback.av_control_enabled = carController.avControlEnabled;
            
            // Send feedback to Python
            string url = $"{apiUrl}{feedbackEndpoint}";
            string json = JsonUtility.ToJson(feedback);
            byte[] bodyRaw = Encoding.UTF8.GetBytes(json);
            
            using (UnityWebRequest request = new UnityWebRequest(url, "POST"))
            {
                request.uploadHandler = new UploadHandlerRaw(bodyRaw);
                request.downloadHandler = new DownloadHandlerBuffer();
                request.SetRequestHeader("Content-Type", "application/json");
                
                yield return request.SendWebRequest();
                
                if (request.result != UnityWebRequest.Result.Success)
                {
                    if (showDebugInfo && Time.frameCount % 60 == 0)  // Log every 2 seconds
                    {
                        Debug.LogWarning($"AVBridge: Failed to send Unity feedback - {request.error}");
                    }
                }
            }
        }
    }
    
    void OnGUI()
    {
        showDebugInfo = true;
        //if (showDebugInfo)
        {
            if (Time.frameCount % 120 == 0 && Event.current.type == EventType.Repaint)
            {
                Debug.Log("[AVBridge] OnGUI tick");
            }
            if (Event.current.type != EventType.Repaint)
            {
                return;
            }
            if (Time.frameCount == lastOverlayFrame)
            {
                return;
            }
            lastOverlayFrame = Time.frameCount;
            GUI.depth = -1000;
            GUI.color = Color.white;
            GUIStyle labelStyle = new GUIStyle(GUI.skin.label)
            {
                fontSize = 14,
                normal = { textColor = Color.white }
            };
            int lineHeight = 20;
            int xOffset = 10;
            int yOffset = 10;

            // ── Left panel: drive telemetry ──────────────────────────────────
            int boxWidth = 320;
            int leftLineCount = 1; // AV Control
            if (driveStartTime >= 0f)
            {
                leftLineCount++;
            }

            if (lastControlCommand != null)
            {
                leftLineCount += 2;
            }

            if (lastVehicleState != null)
            {
                leftLineCount += 1; // speed (limit shown top-center)
            }

            int boxHeight = leftLineCount * lineHeight + 14;
            GUI.Box(new Rect(xOffset - 6, yOffset - 6, boxWidth, boxHeight), GUIContent.none);

            // Elapsed drive time (from first control command)
            if (driveStartTime >= 0f)
            {
                float elapsed = Time.time - driveStartTime;
                int mins = (int)(elapsed / 60f);
                float secs = elapsed - mins * 60f;
                GUI.Label(new Rect(xOffset, yOffset, 300, lineHeight),
                    $"Drive Time: {mins}:{secs:00.0}s", labelStyle);
                yOffset += lineHeight;
            }
            GUI.Label(new Rect(xOffset, yOffset, 300, lineHeight),
                $"AV Control: {(enableAVControl ? "ON" : "OFF")}", labelStyle);
            yOffset += lineHeight;

            if (lastControlCommand != null)
            {
                GUI.Label(new Rect(xOffset, yOffset, 300, lineHeight),
                    $"Steering: {lastControlCommand.steering:F3}", labelStyle);
                yOffset += lineHeight;
                GUI.Label(new Rect(xOffset, yOffset, 300, lineHeight),
                    $"Throttle: {lastControlCommand.throttle:F3}", labelStyle);
                yOffset += lineHeight;
            }
            if (lastVehicleState != null)
            {
                float speedMps = lastVehicleState.speed;
                float speedMph = speedMps * 2.236936f;
                GUI.Label(new Rect(xOffset, yOffset, 300, lineHeight),
                    $"Speed: {speedMph:F1} mph ({speedMps:F1} m/s)", labelStyle);
                yOffset += lineHeight;
            }

            // ── Right panel: road grade / pitch / curvature ──────────────────
            if (lastVehicleState != null)
            {
                int rightBoxWidth = 240;
                int rightLines = 4; // slope, grade, pitch (nose), roll (L/R lean)
                if (groundTruthReporter != null)
                {
                    rightLines += 2; // κ line + turn label (compact)
                }
                int rightBoxHeight = rightLines * lineHeight + 12;
                int rightX = Screen.width - rightBoxWidth - 4;
                int rightY = 10;

                // roadGrade is the slope as a fraction (e.g. 0.05 = 5 % uphill).
                // pitchRad: chassis nose up (+) / nose down (−). rollRad: right lean (+) / left lean (−).
                float grade        = lastVehicleState.roadGrade;
                float gradePercent = grade * 100f;
                float gradeDeg     = Mathf.Atan(grade) * Mathf.Rad2Deg;
                float pitchDeg     = lastVehicleState.pitchRad * Mathf.Rad2Deg;
                float rollDeg      = lastVehicleState.rollRad * Mathf.Rad2Deg;

                string upDown      = grade > 0.002f ? "▲" : (grade < -0.002f ? "▼" : "—");

                GUI.Box(new Rect(rightX - 6, rightY - 6, rightBoxWidth, rightBoxHeight), GUIContent.none);
                GUI.Label(new Rect(rightX, rightY, rightBoxWidth - 4, lineHeight),
                    $"Road Slope: {upDown} {gradePercent:+0.0;-0.0;0.0} %", labelStyle);
                rightY += lineHeight;
                GUI.Label(new Rect(rightX, rightY, rightBoxWidth - 4, lineHeight),
                    $"Road Grade: {gradeDeg:+0.0;-0.0;0.0}°", labelStyle);
                rightY += lineHeight;
                GUI.Label(new Rect(rightX, rightY, rightBoxWidth - 4, lineHeight),
                    $"Pitch (nose): {pitchDeg:+0.0;-0.0;0.0}°", labelStyle);
                rightY += lineHeight;
                GUI.Label(new Rect(rightX, rightY, rightBoxWidth - 4, lineHeight),
                    $"Roll (L/R): {rollDeg:+0.0;-0.0;0.0}°  R+/L−", labelStyle);
                rightY += lineHeight;

                if (groundTruthReporter != null)
                {
                    float kappa = groundTruthReporter.GetPathCurvature();
                    float ak = Mathf.Abs(kappa);
                    if (ak < 1e-5f)
                    {
                        GUI.Label(new Rect(rightX, rightY, rightBoxWidth - 4, lineHeight),
                            "Road κ: ~0 1/m", labelStyle);
                        rightY += lineHeight;
                        GUI.Label(new Rect(rightX, rightY, rightBoxWidth - 4, lineHeight),
                            "(straight)", labelStyle);
                    }
                    else
                    {
                        float radius = 1f / ak;
                        GUI.Label(new Rect(rightX, rightY, rightBoxWidth - 4, lineHeight),
                            $"κ {kappa:F4} 1/m  R≈{radius:F0} m", labelStyle);
                        rightY += lineHeight;
                        string turn = kappa > 0f ? "left" : "right";
                        GUI.Label(new Rect(rightX, rightY, rightBoxWidth - 4, lineHeight),
                            $"({turn} bend)", labelStyle);
                    }
                }
            }

            // ── Top-center: speed limit (large; drawn last so it stays readable) ─
            if (lastVehicleState != null)
            {
                float limitMps = lastVehicleState.speedLimit;
                if (limitMps > 0.01f)
                {
                    float limitMph = limitMps * 2.236936f;
                    // Narrower + slightly taller than before for cleaner top bar
                    float bannerW = Mathf.Min(168f, Screen.width * 0.38f);
                    float bannerH = 60f;
                    float bx = (Screen.width - bannerW) * 0.5f;
                    float by = 6f;
                    GUI.Box(new Rect(bx, by, bannerW, bannerH), GUIContent.none);
                    GUIStyle limitCaptionStyle = new GUIStyle(GUI.skin.label)
                    {
                        fontSize = 13,
                        alignment = TextAnchor.MiddleCenter,
                        normal = { textColor = Color.white }
                    };
                    GUIStyle limitValueStyle = new GUIStyle(GUI.skin.label)
                    {
                        fontSize = 28,
                        fontStyle = FontStyle.Bold,
                        alignment = TextAnchor.MiddleCenter,
                        normal = { textColor = Color.white }
                    };
                    GUI.Label(new Rect(bx, by + 5, bannerW, 18f), "Speed limit", limitCaptionStyle);
                    GUI.Label(new Rect(bx, by + 22, bannerW, 34f),
                        $"{limitMph:F0} mph", limitValueStyle);
                }
            }
        }
    }

    // ── Scene lighting control ─────────────────────────────────────────────────

    private Light _cachedSunLight;
    private bool _sunLightSearched = false;

    /// <summary>
    /// Apply sun altitude and azimuth to the scene's directional light.
    /// altitude_deg: 0=horizon, 45=default, 90=overhead. -1=no change.
    /// azimuth_deg: 0=north, 90=east, 180=south. -1=no change.
    /// </summary>
    private void ApplySunLighting(float altitudeDeg, float azimuthDeg)
    {
        if (!_sunLightSearched)
        {
            _sunLightSearched = true;
            Light[] allLights = FindObjectsOfType<Light>();
            Debug.Log($"AVBridge.ApplySunLighting: Found {allLights.Length} lights in scene");
            foreach (Light l in allLights)
            {
                Debug.Log($"  Light: '{l.gameObject.name}' type={l.type}");
                if (l.type == LightType.Directional)
                {
                    _cachedSunLight = l;
                    Debug.Log($"  -> Using '{l.gameObject.name}' as sun light");
                    break;
                }
            }
            if (_cachedSunLight == null)
                Debug.LogWarning("AVBridge.ApplySunLighting: No directional light found!");
        }

        if (_cachedSunLight == null) return;

        Vector3 oldEuler = _cachedSunLight.transform.eulerAngles;
        Vector3 euler = oldEuler;
        if (altitudeDeg >= 0f) euler.x = altitudeDeg;
        if (azimuthDeg >= 0f) euler.y = azimuthDeg;
        if (euler != oldEuler)
        {
            _cachedSunLight.transform.eulerAngles = euler;
            Debug.Log($"AVBridge.ApplySunLighting: Changed sun from ({oldEuler.x:F1}, {oldEuler.y:F1}) to ({euler.x:F1}, {euler.y:F1})");
        }
    }

    // ── Step 5 ACC helpers ────────────────────────────────────────────────────

    /// <summary>
    /// Spawns the lead vehicle if the track YAML has lead_vehicle.enabled = true.
    /// Called once from Start() after the RoadGenerator has finished building the track.
    /// </summary>
    private void SpawnLeadVehicle()
    {
        RoadGenerator rg = FindObjectOfType<RoadGenerator>();
        if (rg == null)
        {
            if (showDebugInfo) Debug.Log("AVBridge: No RoadGenerator found — lead vehicle not spawned.");
            return;
        }

        TrackConfig trackCfg = rg.ActiveTrackConfig;
        if (trackCfg == null)
            return;
        // Validate authored geometry, not the reporter's temporary startup layout.
        if (trackCfg.driverSignalProbeLane >= 0 && (trackCfg.lanes <= 0 || trackCfg.driverSignalProbeLane >= trackCfg.lanes ||
            float.IsNaN(trackCfg.driverSignalProbeStationM) || float.IsInfinity(trackCfg.driverSignalProbeStationM) || trackCfg.driverSignalProbeStationM < 0))
            throw new ArgumentException("A valid explicit authored signal probe station/lane is required");
        List<LeadVehicleConfig> actorCfgs = new List<LeadVehicleConfig>();
        if (trackCfg.leadVehicle != null && trackCfg.leadVehicle.enabled)
            actorCfgs.Add(trackCfg.leadVehicle);
        foreach (LeadVehicleConfig ac in trackCfg.trafficActors)
            if (ac != null && ac.enabled) actorCfgs.Add(ac);
        hasGapResponseActors = actorCfgs.Exists(a => DriverGapResponse.ParseMode(a.gapResponseMode) != DriverGapResponse.Mode.Off);
        // This world-mechanism candidate has no qualified prediction/admission model yet.
        try {
            if(connectedReportingRoad==null)connectedReportingRoad=FindFirstObjectByType<ConnectedRoadRuntime>();
            departureExperiment=ResponseDepartureExperiment.Load(trackCfg,connectedReportingRoad,carController);
            if (departureExperiment != null) carController.BindDepartureExperiment(departureExperiment);
            responseQualification=ResponseQualification.Load(trackCfg,carController);
            responseOperatingSupport=responseQualification!=null ? responseQualification.DisplaySupport : ResponseDisplaySupport.LoadEnvironment();
            string noRequestDeclaration = Environment.GetEnvironmentVariable(ResponseNoRequestControl.EnvironmentName);
            // Default startup must not read an uninstalled reporting runtime.
            responseNoRequestControl = String.IsNullOrEmpty(noRequestDeclaration) ? null :
                ResponseNoRequestControl.Create(noRequestDeclaration, trackCfg,
                    departureExperiment != null || responseQualification != null,
                    connectedReportingRoad != null ? connectedReportingRoad.CurrentRoadId : null,
                    connectedReportingRoad != null ? connectedReportingRoad.TrackSha256 : null,
                    connectedReportingRoad != null && connectedReportingRoad.IsRootReportingChart);
            if (responseNoRequestControl != null) {
                if (carController == null || groundTruthReporter == null)
                    throw new ArgumentException("Native no-request control requires actual car and reporter boundaries");
                carController.BindResponseNoRequestControl(responseNoRequestControl);
                groundTruthReporter.BindResponseNoRequestControl(responseNoRequestControl);
            }
            if (hasGapResponseActors && trackCfg.laneChangePermitted && departureExperiment == null &&
                responseQualification == null && responseNoRequestControl == null)
                throw new ArgumentException("Experimental driver responses require lane changes disabled until their prediction domain is qualified");
        }
        catch(Exception) { if(Application.isPlaying)Application.Quit(2);throw; }
        driverSignalProbeLane = trackCfg.driverSignalProbeLane;
        driverSignalProbeStationM = trackCfg.driverSignalProbeStationM;
        if (actorCfgs.Count == 0)
        {
            if (showDebugInfo) Debug.Log("AVBridge: no traffic actor enabled — skipping spawn.");
            return;
        }

        // Retrieve the sampled waypoints from the road generator.
        List<Vector3> waypoints   = rg.TrackPath.Points;
        List<float>   distances   = rg.TrackPath.Distances;
        bool          loop        = trackCfg.loop;

        if (waypoints == null || waypoints.Count < 2)
        {
            Debug.LogWarning("AVBridge: TrackPath has fewer than 2 waypoints — lead vehicle not spawned.");
            return;
        }

        trackTotalLengthM = distances != null && distances.Count > 0 ? distances[distances.Count - 1] : 0f;
        trackIsLoop = loop;
        trafficActors.Clear();
        for (int i = 0; i < actorCfgs.Count; i++)
        {
            LeadVehicleConfig cfg = actorCfgs[i];
            // Create the actor GameObject with required components (RequireComponent would add TrackWaypointFollower and SpeedProfiler; explicit for clarity).
            GameObject lvGO = new GameObject(i == 0 ? "LeadVehicle" : $"TrafficActor{i}");
            lvGO.AddComponent<SpeedProfiler>();
            lvGO.AddComponent<TrackWaypointFollower>();
            LeadVehicle lv = lvGO.AddComponent<LeadVehicle>();
            lv.Initialise(cfg, waypoints, distances, loop, i);
            trafficActors.Add(lv);
            if (showDebugInfo)
                Debug.Log($"AVBridge: traffic actor {i} spawned — profile={cfg.speedProfileType}, speed={cfg.speedMps:F1} m/s, " +
                          $"start={cfg.startDistanceM:F0} m, lane={cfg.laneIndex}, direction={cfg.travelDirection}.");
        }
        leadVehicle = trafficActors[0];
    }

    /// <summary>Arc distance of an actor relative to the ego along the track (+ ahead), wrapped to (−L/2, L/2] on a loop (Phase 4).</summary>
    private bool TryActorArcDelta(LeadVehicle actor, Transform carTx, Vector3 egoForward, out float arcDelta, out float actorLateralOffset, out float actorHeadingDeltaDeg)
    {
        arcDelta = 0f; actorLateralOffset = 0f; actorHeadingDeltaDeg=0f;
        if (actor == null || groundTruthReporter == null) return false;
        float h1, h2, h3, egoOff, egoArc, a1, a2, a3, actArc;
        if (!groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(carTx.position, egoForward, out h1, out h2, out h3, out egoOff, out egoArc)) return false;
        if (!groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(actor.transform.position, actor.transform.forward.normalized, out a1, out a2, out a3, out actorLateralOffset, out actArc)) return false;
        actorHeadingDeltaDeg=a3;
        arcDelta = actArc - egoArc;
        if (trackIsLoop && trackTotalLengthM > 1f)
        {
            while (arcDelta > trackTotalLengthM * 0.5f) arcDelta -= trackTotalLengthM;
            while (arcDelta <= -trackTotalLengthM * 0.5f) arcDelta += trackTotalLengthM;
        }
        return true;
    }

    private ConnectedRoadRuntime connectedReportingRoad;
    private ResponseDepartureExperiment departureExperiment;
    private ResponseQualification responseQualification;
    private ResponseDisplaySupport responseOperatingSupport;
    private ResponseNoRequestControl responseNoRequestControl;
    private int responsePhysicalLane=-1;

    private void ObserveDepartureExperiment()
    {
        if(departureExperiment==null||carController==null||groundTruthReporter==null)return;
        var body=carController.GetComponent<Rigidbody>();
        double[] speeds=new double[trafficActors.Count];
        bool supported=body!=null&&!body.isKinematic&&body.interpolation==RigidbodyInterpolation.None&&
            carController.WheelPhysicsReady&&!carController.groundTruthMode&&
            trafficActors.Count==departureExperiment.Pin.actor_lanes.Length;
        supported &= responseOperatingSupport==null||responseOperatingSupport.Supported(Time.realtimeSinceStartupAsDouble);
        float heading,curve,relative,offset,station;
        supported &= groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(carController.transform.position,
            carController.transform.forward,out heading,out curve,out relative,out offset,out station);
        Vector3 forward=new Vector3(Mathf.Sin(heading*Mathf.Deg2Rad),0,Mathf.Cos(heading*Mathf.Deg2Rad));
        for(int i=0;i<trafficActors.Count;i++) {
            var actor=trafficActors[i];var follower=actor!=null ? actor.GetComponent<TrackWaypointFollower>() : null;
            speeds[i]=follower!=null ? follower.CurrentSpeed : Double.NaN;
            if(actor==null||actor.vehicleBoxSize.x>departureExperiment.Pin.body_width_m||
               actor.vehicleBoxSize.z>departureExperiment.Pin.actor_body_length_m||follower==null||
               i>=departureExperiment.Pin.actor_lanes.Length||follower.laneIndex!=departureExperiment.Pin.actor_lanes[i]||follower.travelDirectionSign!=1)supported=false;
        }
        departureExperiment.Observe(Time.fixedTimeAsDouble,body!=null ? body.linearVelocity.magnitude : Double.NaN,
            body!=null ? Vector3.Dot(body.linearVelocity,forward) : Double.NaN,speeds,supported);
    }

    private void ObserveResponseQualification()
    {
        if(responseQualification==null||carController==null||groundTruthReporter==null)return;
        var body=carController.GetComponent<Rigidbody>();var pin=responseQualification.Pin;
        string session;long sequence;double usedTime;
        if(carController.TryGetLastControlPhysicsSource(out session,out sequence,out usedTime))
            responseQualification.NotePhysicsUse(session,sequence,usedTime);
        double[] speeds=new double[trafficActors.Count];
        bool supported=body!=null&&!body.isKinematic&&body.interpolation==RigidbodyInterpolation.None&&
            carController.WheelPhysicsReady&&!carController.groundTruthMode&&trafficActors.Count==pin.actor_lanes.Length;
        float heading,curve,relative,offset,station;
        bool roadFrame=groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(carController.transform.position,
            carController.transform.forward,out heading,out curve,out relative,out offset,out station);
        supported &= roadFrame;
        int lanes=groundTruthReporter.GetLaneCount();float width=groundTruthReporter.GetLaneWidthMeters();
        responsePhysicalLane=roadFrame&&lanes>1&&width>0 ? Mathf.Clamp(Mathf.RoundToInt(offset/width+(lanes-1)*.5f),0,lanes-1) : -1;
        Vector3 forward=new Vector3(Mathf.Sin(heading*Mathf.Deg2Rad),0,Mathf.Cos(heading*Mathf.Deg2Rad));
        for(int i=0;i<trafficActors.Count;i++) {
            var actor=trafficActors[i];var follower=actor!=null ? actor.GetComponent<TrackWaypointFollower>() : null;
            speeds[i]=follower!=null ? follower.CurrentSpeed : Double.NaN;
            if(actor==null||actor.vehicleBoxSize.x>pin.body_width_m||actor.vehicleBoxSize.z>pin.actor_body_length_m||
               follower==null||i>=pin.actor_lanes.Length||follower.laneIndex!=pin.actor_lanes[i]||follower.travelDirectionSign!=1)supported=false;
        }
        responseQualification.Observe(Time.fixedTimeAsDouble,body!=null ? body.linearVelocity.magnitude : Double.NaN,
            body!=null ? Vector3.Dot(body.linearVelocity,forward) : Double.NaN,speeds,supported);
    }

    private ResponseDepartureExperiment.Receipt DepartureReceipt()
    {
        if(departureExperiment==null||carController==null||groundTruthReporter==null)return null;
        var ego=carController.transform;
        float heading,curve,relative,offset,station;
        bool ok=groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(ego.position,ego.forward,
            out heading,out curve,out relative,out offset,out station);
        int count=groundTruthReporter.GetLaneCount();float width=groundTruthReporter.GetLaneWidthMeters();
        int physical=Mathf.Clamp(Mathf.RoundToInt(offset/width+(count-1)*.5f),0,count-1);
        double[] stations=new double[trafficActors.Count];
        for(int i=0;i<trafficActors.Count;i++) {
            float delta,off,h;
            stations[i]=TryActorArcDelta(trafficActors[i],ego,ego.forward,out delta,out off,out h) ? station+delta : Double.NaN;
        }
        departureExperiment.NoteCompletion(physical,groundTruthReporter.GetSelectedLaneIndex(),ok);
        return departureExperiment.Assess(Time.fixedTimeAsDouble,Time.frameCount,physical,station,stations,
            ok&&connectedReportingRoad!=null&&connectedReportingRoad.IsRootReportingChart);
    }

    private int ActorLaneIndex(LeadVehicle actor, float lateralOffset, float headingDeltaDeg=0f)
    {
        TrackWaypointFollower f = actor != null ? actor.GetComponent<TrackWaypointFollower>() : null;
        if (connectedReportingRoad != null) {
            Vector3 size=actor.vehicleBoxSize;
            return connectedReportingRoad.ReportingActorLane(f != null ? f.laneIndex : -1,lateralOffset,size.x*.5f,size.z*.5f,headingDeltaDeg);
        }
        if (f != null && f.laneIndex >= 0) return f.laneIndex;
        if (groundTruthReporter == null) return -1;
        int n = Mathf.Max(1, groundTruthReporter.GetLaneCount()); float w = Mathf.Max(0.1f, groundTruthReporter.GetLaneWidthMeters());
        return Mathf.Clamp(Mathf.RoundToInt(lateralOffset / w + (n - 1) * 0.5f), 0, n - 1);
    }

    // Project the existing rectangular plan-view footprint onto road-right.
    // Native pose includes yaw/roll; the straight-level predictor uses its 2D yaw.
    public static float ProjectedBodyHalfWidth(Vector3 egoRight, Vector3 egoForward, float roadHeadingDeg)
    {
        float heading = roadHeadingDeg * Mathf.Deg2Rad;
        Vector3 roadRight = new Vector3(Mathf.Cos(heading), 0f, -Mathf.Sin(heading));
        return EgoHalfWidthM * Mathf.Abs(Vector3.Dot(egoRight, roadRight)) +
            TrafficBumperOffsetM * 0.5f * Mathf.Abs(Vector3.Dot(egoForward, roadRight));
    }

    public static bool BodyOverlapsLane(float egoOffset, float laneCenter, float laneWidth,
        float bodyHalfWidth = EgoHalfWidthM)
    {
        return laneWidth > 0f && Mathf.Abs(egoOffset - laneCenter) < laneWidth * 0.5f + bodyHalfWidth;
    }

    public static float ForwardRadarLaneOffsetDelta(float leadOffset, float selectedOffset,
        float physicalOffset, float egoOffset, float leadLaneCenter, float laneWidth,
        float bodyHalfWidth = EgoHalfWidthM)
    {
        float delta = Mathf.Min(Mathf.Abs(leadOffset - selectedOffset), Mathf.Abs(leadOffset - physicalOffset));
        if (BodyOverlapsLane(egoOffset, leadLaneCenter, laneWidth, bodyHalfWidth))
            delta = Mathf.Min(delta, Mathf.Abs(leadOffset - leadLaneCenter));
        return delta;
    }

    /// <summary>Collided actor first, then nearest ahead in a body-occupied or selected lane,
    /// else nearest ahead anywhere. Visibility is applied after selection.</summary>
    private LeadVehicle SelectForwardRadarCandidate()
    {
        if (trafficActors.Count <= 1 || carController == null || groundTruthReporter == null)
            return trafficActors.Count > 0 ? trafficActors[0] : leadVehicle;
        foreach (LeadVehicle a in trafficActors)
            if (a != null && a.CollisionDetected) return a;
        Transform carTx = carController.transform; Vector3 fwd = carTx.forward;
        int egoLane = groundTruthReporter.GetSelectedLaneIndex();
        float h1, h2, h3, egoOff, egoArc;
        bool egoFrameValid = groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(carTx.position, fwd, out h1, out h2, out h3, out egoOff, out egoArc);
        int laneCount = Mathf.Max(1, groundTruthReporter.GetLaneCount());
        float laneWidth = Mathf.Max(0.1f, groundTruthReporter.GetLaneWidthMeters());
        float bodyHalfWidth = ProjectedBodyHalfWidth(carTx.right, fwd, h1);
        LeadVehicle bestLane = null, bestAny = null; float dLane = float.MaxValue, dAny = float.MaxValue;
        foreach (LeadVehicle a in trafficActors)
        {
            float d, off, actorHeading;
            if (a == null || !TryActorArcDelta(a, carTx, fwd, out d, out off, out actorHeading) || d <= 0f) continue;
            int lane = ActorLaneIndex(a, off, actorHeading);
            if (d < dAny) { dAny = d; bestAny = a; }
            bool bodyLane = egoFrameValid && lane >= 0 && lane < laneCount &&
                BodyOverlapsLane(egoOff, groundTruthReporter.GetLaneCenterOffsetForLane(lane), laneWidth, bodyHalfWidth);
            if ((lane == egoLane || bodyLane) && d < dLane) { dLane = d; bestLane = a; }
        }
        return bestLane != null ? bestLane : (bestAny != null ? bestAny : trafficActors[0]);
    }

    /// <summary>Phase 4 (2026-11-14): the ground-truth per-lane traffic table — for each lane the nearest same-direction actor ahead and behind the ego
    /// (centre-to-centre arc gap, road speed; −1 = none). The behaviour layer's MOBIL view (`behavior.lane_change.traffic_source: gt_lane_table`).</summary>
    private void PopulateLaneTrafficTable(VehicleState state)
    {
        int n = groundTruthReporter != null ? Mathf.Max(1, groundTruthReporter.GetLaneCount()) : 1;
        var table = new LaneTrafficTable(n);
        if (carController != null && groundTruthReporter != null)
        {
            Transform carTx = carController.transform; Vector3 fwd = carTx.forward;
            foreach (LeadVehicle a in trafficActors)
            {
                if (a == null) continue;
                TrackWaypointFollower f = a.GetComponent<TrackWaypointFollower>();
                if (f == null || f.travelDirectionSign < 0) continue;          // opposite-direction actors are not lane-change traffic on a one-way road
                float d, off, actorHeading;
                if (!TryActorArcDelta(a, carTx, fwd, out d, out off, out actorHeading)) continue;
                int lane = ActorLaneIndex(a, off, actorHeading);
                if (lane < 0 || lane >= n) continue;
                table.Consider(lane, d, f.CurrentSpeed, f.DesiredSpeed, f.reactionIdm);
            }
        }
        state.gtLaneLeaderGapM = table.LeaderGap; state.gtLaneLeaderSpeedMps = table.LeaderSpeed;
        state.gtLaneFollowerGapM = table.FollowerGap; state.gtLaneFollowerSpeedMps = table.FollowerSpeed;
        state.gtLaneLeaderDesiredSpeedMps = table.LeaderDesired; state.gtLaneFollowerDesiredSpeedMps = table.FollowerDesired;
        state.gtLaneDesiredSpeedSchema = table.DesiredSpeedSchema;
    }

    private void SetAppliedIndicationVisual(int target,int side) { if(egoLaneSignal!=null) egoLaneSignal.Set(target,side); }

    private void EnsureIndicationRenderer()
    {
        if(carController==null)return;
        if(egoLaneSignal==null)egoLaneSignal=new EgoLaneSignal(carController.transform);
        if(!indicationRendererBound){carController.AppliedIndication.Changed+=SetAppliedIndicationVisual;indicationRendererBound=true;}
    }

    private void UpdateDriverGapResponses()
    {
        if (groundTruthReporter == null || carController == null) return;
        if (!hasGapResponseActors && driverSignalProbeLane < 0 && egoLaneSignal == null && !carController.AppliedIndication.EverRequested) return;
        EnsureIndicationRenderer();
        Transform ego = carController.transform;
        float h1,h2,h3,off,station;
        if (!groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(ego.position,ego.forward,out h1,out h2,out h3,out off,out station))
        {
            if (egoLaneSignal != null) egoLaneSignal.Set(-1,0);
            return;
        }
        int n = groundTruthReporter.GetLaneCount();
        float w = groundTruthReporter.GetLaneWidthMeters();
        int physicalLane = Mathf.Clamp(Mathf.RoundToInt(off/w + (n-1)*.5f),0,n-1);
        if (driverSignalProbeLane >= 0)
        {
            if (egoLaneSignal == null) egoLaneSignal = new EgoLaneSignal(ego);
            if (station >= driverSignalProbeStationM && physicalLane != driverSignalProbeLane)
                egoLaneSignal.Set(driverSignalProbeLane,driverSignalProbeLane > physicalLane ? 1 : -1);
            else egoLaneSignal.Set(-1,0);
            carController.AppliedIndication.UseProbe(egoLaneSignal.TargetLane,egoLaneSignal.Side,Time.fixedTimeAsDouble,Time.frameCount);
        }
        else if(carController.AppliedIndication.EverRequested)
        {
            if(egoLaneSignal==null) egoLaneSignal=new EgoLaneSignal(ego);
            egoLaneSignal.Set(carController.AppliedIndication.TargetLane,carController.AppliedIndication.Side);
        }
        if (egoLaneSignal != null) egoLaneSignal.Step(Time.fixedDeltaTime);
        if (!hasGapResponseActors) return;
        foreach (LeadVehicle actor in trafficActors)
        {
            var f = actor != null ? actor.GetComponent<TrackWaypointFollower>() : null;
            if (f == null || f.GapResponse == null || !f.GapResponse.Capable) continue;
            float delta,actorOff,heading;
            bool ok = TryActorArcDelta(actor,ego,ego.forward,out delta,out actorOff,out heading);
            int lane = ok ? ActorLaneIndex(actor,actorOff,heading) : -1;
            f.GapResponse.Observe(ok && egoLaneSignal != null && egoLaneSignal.TargetLane >= 0,
                egoLaneSignal != null ? egoLaneSignal.TargetLane : -1,lane,
                ok && Mathf.Abs(lane-physicalLane)==1,delta);
        }
    }

    [Serializable] private class DriverResponseActorObservation
    {
        public int actorId,phase,role;
        public bool capable;
        public double baseDesiredMps,effectiveDesiredMps,ageS,offsetMps,offsetRateMps2;
        public double deltaMps,delayS,rateMps2,jerkMps3,rangeM,idmMaxAccelMps2;
    }
    [Serializable] private class DriverResponseObservation
    {
        public int schema=1,unityFrameCount,targetLane=-1,side;
        public bool signalProbe,lit;
        public double signalAgeS;
        public DriverResponseActorObservation[] actors;
    }
    [Serializable] private class DriverResponseAudit
    {
        public int schema=1,unityFrameCount;
        public int[] actorIds,modes;
    }

    private void PopulateDriverResponseState(VehicleState state)
    {
        if(departureExperiment!=null)state.responseDepartureExperimentJson=JsonUtility.ToJson(DepartureReceipt());
        if(responseQualification!=null)state.responseQualificationJson=JsonUtility.ToJson(responseQualification.Current(
            Time.fixedTimeAsDouble,Time.frameCount,connectedReportingRoad!=null&&connectedReportingRoad.IsRootReportingChart));
        if(responseOperatingSupport!=null)state.responseOperatingSupportJson=JsonUtility.ToJson(responseOperatingSupport.Current(
            Time.fixedTimeAsDouble,Time.frameCount,Time.realtimeSinceStartupAsDouble));
        if(carController!=null && (carController.AppliedIndication.EverRequested || responseNoRequestControl != null))
            state.egoAppliedIndicationJson=carController.AppliedIndication.Snapshot(Time.fixedTimeAsDouble,state.unityFrameCount);
        if (!hasGapResponseActors && driverSignalProbeLane < 0 && egoLaneSignal == null) return;
        int m=trafficActors.Count;
        var packet=new DriverResponseObservation {unityFrameCount=state.unityFrameCount,
            signalProbe=driverSignalProbeLane>=0, actors=new DriverResponseActorObservation[m]};
        var audit=new DriverResponseAudit {unityFrameCount=state.unityFrameCount,actorIds=new int[m],modes=new int[m]};
        if (egoLaneSignal != null)
        {
            packet.targetLane=egoLaneSignal.TargetLane;packet.side=egoLaneSignal.Side;
            packet.signalAgeS=egoLaneSignal.AgeS;packet.lit=egoLaneSignal.Lit;
        }
        for (int i=0;i<m;i++)
        {
            var f=trafficActors[i]!=null ? trafficActors[i].GetComponent<TrackWaypointFollower>() : null;
            if(f==null) throw new InvalidOperationException("Stable response actor identity required");
            var r=f.GapResponse;
            packet.actors[i]=new DriverResponseActorObservation {actorId=i,capable=r!=null && r.Capable,
                baseDesiredMps=f.BaseDesiredSpeed,effectiveDesiredMps=f.DesiredSpeed,
                phase=r!=null?r.Phase:0,role=r!=null?r.Role:0,ageS=r!=null?r.AgeS:0,
                offsetMps=r!=null?r.OffsetMps:0,offsetRateMps2=r!=null?r.OffsetRateMps2:0,
                idmMaxAccelMps2=f.idmMaxAccelMps2,deltaMps=r!=null?r.DeltaMps:0,delayS=r!=null?r.DelayS:0,rateMps2=r!=null?r.RateMps2:0,
                jerkMps3=r!=null?r.JerkMps3:0,rangeM=r!=null?r.RangeM:0};
            audit.actorIds[i]=i;audit.modes[i]=r!=null?(int)r.AuditMode:0;
        }
        state.trafficDriverResponseObservationJson=JsonUtility.ToJson(packet);
        state.trafficDriverResponseAuditJson=JsonUtility.ToJson(audit);
    }

    private const float TrafficBumperOffsetM = 4.43f;   // centre-to-centre → bumper gap (= acc.radar_range_offset_m)
    private const float EgoHalfWidthM = 0.95f;          // safety.car_width / 2

    /// <summary>T-TRAFFIC-REACTIVE-ACTORS (2026-11-15): for every reactive (IDM) actor, the nearest same-direction vehicle ahead in its lane — another actor,
    /// or the ego once its BODY overlaps the lane — as a bumper gap on the ground-truth road frame (the lane table's projection). Scripted actors are untouched.</summary>
    private void UpdateReactiveTrafficLeaders()
    {
        if (trafficActors.Count == 0 || groundTruthReporter == null || carController == null) return;
        bool any = false;
        foreach (LeadVehicle a in trafficActors) { TrackWaypointFollower f = a != null ? a.GetComponent<TrackWaypointFollower>() : null; if (f != null && f.reactionIdm) { any = true; break; } }
        if (!any) return;
        int n = Mathf.Max(1, groundTruthReporter.GetLaneCount()); float w = Mathf.Max(0.1f, groundTruthReporter.GetLaneWidthMeters());
        int m = trafficActors.Count;
        float[] arc = new float[m]; int[] lane = new int[m]; bool[] ok = new bool[m];
        for (int i = 0; i < m; i++)
        {
            LeadVehicle a = trafficActors[i]; float h1, h2, h3 = 0f, off = 0f, s = 0f;
            ok[i] = a != null && groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(a.transform.position, a.transform.forward.normalized, out h1, out h2, out h3, out off, out s);
            if (ok[i]) { arc[i] = s; lane[i] = ActorLaneIndex(a, off, h3); }
        }
        Transform carTx = carController.transform; float e1, e2, e3, egoOff, egoArc;
        bool egoOk = groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(carTx.position, carTx.forward, out e1, out e2, out e3, out egoOff, out egoArc);
        Rigidbody rb = carController.GetComponent<Rigidbody>(); float egoSpeed = rb != null ? rb.velocity.magnitude : 0.0f;
        for (int i = 0; i < m; i++)
        {
            TrackWaypointFollower fi = ok[i] ? trafficActors[i].GetComponent<TrackWaypointFollower>() : null;
            if (fi == null || !fi.reactionIdm) continue;
            float best = float.MaxValue, bestSpeed = 0.0f; int kind = 0;
            for (int j = 0; j < m; j++)
            {
                if (j == i || !ok[j] || lane[j] != lane[i]) continue;
                TrackWaypointFollower fj = trafficActors[j].GetComponent<TrackWaypointFollower>();
                if (fj == null || fj.travelDirectionSign != fi.travelDirectionSign) continue;
                float d = WrapArc((arc[j] - arc[i]) * fi.travelDirectionSign);
                if (d > 0.0f && d < best) { best = d; bestSpeed = fj.CurrentSpeed; kind = 1; }
            }
            if (egoOk && fi.travelDirectionSign > 0)
            {
                float laneCentre = (lane[i] - (n - 1) * 0.5f) * w;
                if (Mathf.Abs(egoOff - laneCentre) < 0.5f * w + EgoHalfWidthM)
                {
                    float d = WrapArc(egoArc - arc[i]);
                    if (d > 0.0f && d < best) { best = d; bestSpeed = egoSpeed; kind = 2; }
                }
            }
            if (kind == 0) fi.SetLeader(-1.0f, 0.0f, 0);
            else fi.SetLeader(Mathf.Max(0.0f, best - TrafficBumperOffsetM), bestSpeed, kind);
        }
    }

    private float WrapArc(float d)
    {
        if (trackIsLoop && trackTotalLengthM > 1f)
        {
            while (d > trackTotalLengthM * 0.5f) d -= trackTotalLengthM;
            while (d <= -trackTotalLengthM * 0.5f) d += trackTotalLengthM;
        }
        return d;
    }

    /// <summary>T-TRAFFIC-REACTIVE-ACTORS: per-actor reaction state for the recorder (index = traffic_actors order).</summary>
    private void PopulateTrafficActorState(VehicleState state)
    {
        int m = trafficActors.Count;
        float[] r = new float[m], v = new float[m], v0 = new float[m], acc = new float[m], gap = new float[m], kind = new float[m], station = new float[m];
        bool[] initialized = new bool[m];
        for (int i = 0; i < m; i++)
        {
            TrackWaypointFollower f = trafficActors[i] != null ? trafficActors[i].GetComponent<TrackWaypointFollower>() : null;
            station[i] = -1f;
            if (f == null) { gap[i] = -1f; continue; }
            float h1, h2, h3, off, s;
            if (groundTruthReporter != null && groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(trafficActors[i].transform.position, trafficActors[i].transform.forward.normalized, out h1, out h2, out h3, out off, out s))
                station[i] = s;
            initialized[i] = f.DesiredSpeedInitialized;
            r[i] = f.reactionIdm ? 1f : 0f; v[i] = f.CurrentSpeed; v0[i] = f.DesiredSpeed; acc[i] = f.reactionIdm ? f.IdmAccel : 0f;
            gap[i] = f.reactionIdm ? f.LeaderGapM : -1f; kind[i] = f.reactionIdm ? f.LeaderKind : 0f;
        }
        state.trafficActorReaction = r; state.trafficActorSpeedMps = v; state.trafficActorDesiredSpeedMps = v0;
        state.trafficActorIdmAccelMps2 = acc; state.trafficActorLeaderGapM = gap; state.trafficActorLeaderKind = kind;
        state.trafficActorStationM = station;
        state.trafficActorDesiredSpeedInitialized = initialized;
        PopulateDriverResponseState(state);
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

    private static string ClassifyForwardRadarRejectReason(
        float sameLaneConfidence,
        float headingDeltaDeg,
        bool targetOutsideCone
    )
    {
        if (!targetOutsideCone)
        {
            return "accepted";
        }

        float absHeadingDelta = Mathf.Abs(headingDeltaDeg);
        if (sameLaneConfidence >= 0.5f && absHeadingDelta <= 45.0f)
        {
            return "out_of_cone_same_lane";
        }
        if (absHeadingDelta >= 135.0f)
        {
            return "out_of_cone_opposite_direction";
        }
        if (sameLaneConfidence >= 0.0f && sameLaneConfidence < 0.5f)
        {
            return "out_of_cone_wrong_lane";
        }
        return "out_of_cone";
    }

    private float EffectiveRadarAssociationHalfAngleDeg()
    {
        return radarAssociationHalfAngleDeg > 0.0f ? radarAssociationHalfAngleDeg : 12.0f;
    }

    private float EffectiveRadarAssociationSameLaneConfidenceMin()
    {
        return radarAssociationSameLaneConfidenceMin > 0.0f ? radarAssociationSameLaneConfidenceMin : 0.40f;
    }

    private float EffectiveRadarAssociationHeadingDeltaMaxDeg()
    {
        return radarAssociationHeadingDeltaMaxDeg > 0.0f ? radarAssociationHeadingDeltaMaxDeg : 60.0f;
    }

    private float EffectiveRadarAssociationMinArcAheadM()
    {
        return radarAssociationMinArcAheadM > 0.0f ? radarAssociationMinArcAheadM : 1.0f;
    }

    private float EffectiveRadarContinuityHoldMaxSeconds()
    {
        return radarContinuityHoldMaxSeconds > 0.0f ? radarContinuityHoldMaxSeconds : 0.6f;
    }

    private float EffectiveRadarContinuityHoldHalfAngleDeg()
    {
        return radarContinuityHoldHalfAngleDeg > 0.0f ? radarContinuityHoldHalfAngleDeg : 18.0f;
    }

    private float EffectiveRadarContinuityHoldMinConfidence()
    {
        return radarContinuityHoldMinConfidence > 0.0f ? radarContinuityHoldMinConfidence : 0.35f;
    }

    private bool IsSameLaneLeadEligible(VehicleState state, float trueDist)
    {
        float sameLaneConfidence = state.radar_fwd_target_same_lane_confidence;
        if (sameLaneConfidence < EffectiveRadarAssociationSameLaneConfidenceMin())
        {
            return false;
        }

        if (Mathf.Abs(state.radar_fwd_target_heading_delta_deg) > EffectiveRadarAssociationHeadingDeltaMaxDeg())
        {
            return false;
        }

        if (state.radar_fwd_target_arc_distance_m <= EffectiveRadarAssociationMinArcAheadM())
        {
            return false;
        }

        if (trueDist > radarMaxRangeM)
        {
            return false;
        }

        return true;
    }

    private float ComputeLeadTrackConfidence(VehicleState state, float azimuthAbsDeg, float ageSeconds)
    {
        float sameLaneConfidence = Mathf.Clamp01(state.radar_fwd_target_same_lane_confidence);
        float headingScore = 1.0f - Mathf.Clamp01(
            Mathf.Abs(state.radar_fwd_target_heading_delta_deg) / Mathf.Max(1.0f, EffectiveRadarAssociationHeadingDeltaMaxDeg())
        );
        float azimuthScore = 1.0f - Mathf.Clamp01(
            azimuthAbsDeg / Mathf.Max(1.0f, EffectiveRadarContinuityHoldHalfAngleDeg())
        );
        float ageScore = 1.0f - Mathf.Clamp01(
            ageSeconds / Mathf.Max(0.01f, EffectiveRadarContinuityHoldMaxSeconds())
        );
        return Mathf.Clamp01(Mathf.Min(sameLaneConfidence, headingScore, azimuthScore, ageScore));
    }

    private void RefreshForwardLeadTrack(
        VehicleState state,
        float gapM,
        float rangeRateMps,
        float confidence,
        string source
    )
    {
        forwardLeadTrack.active = true;
        forwardLeadTrack.lastAcceptedRealtime = Time.realtimeSinceStartup;
        forwardLeadTrack.lastGapM = gapM;
        forwardLeadTrack.lastRangeRateMps = rangeRateMps;
        forwardLeadTrack.lastConfidence = Mathf.Clamp01(confidence);
        forwardLeadTrack.source = source ?? "none";
        state.radar_fwd_track_active = 1.0f;
        state.radar_fwd_track_source = forwardLeadTrack.source;
        state.radar_fwd_track_age_ms = 0.0f;
        state.radar_fwd_track_confidence = forwardLeadTrack.lastConfidence;
    }

    private void DropForwardLeadTrack(VehicleState state, string reason)
    {
        if (forwardLeadTrack.active)
        {
            state.radar_fwd_track_drop_reason = string.IsNullOrEmpty(reason) ? "dropped" : reason;
        }
        forwardLeadTrack.active = false;
        forwardLeadTrack.lastAcceptedRealtime = 0.0f;
        forwardLeadTrack.lastGapM = 0.0f;
        forwardLeadTrack.lastRangeRateMps = 0.0f;
        forwardLeadTrack.lastConfidence = 0.0f;
        forwardLeadTrack.source = "none";
        state.radar_fwd_track_active = 0.0f;
        state.radar_fwd_track_source = "none";
        state.radar_fwd_track_age_ms = 0.0f;
        state.radar_fwd_track_confidence = 0.0f;
    }

    private bool TryApplyForwardLeadHold(
        VehicleState state,
        float trueDist,
        float noisyRate,
        float snr,
        float azimuthAbsDeg,
        bool sameLaneAssociated,
        out float confidence
    )
    {
        confidence = 0.0f;
        if (!forwardLeadTrack.active)
        {
            return false;
        }

        float ageSeconds = Mathf.Max(0.0f, Time.realtimeSinceStartup - forwardLeadTrack.lastAcceptedRealtime);
        state.radar_fwd_track_active = 1.0f;
        state.radar_fwd_track_source = forwardLeadTrack.source;
        state.radar_fwd_track_age_ms = ageSeconds * 1000.0f;

        if (!sameLaneAssociated)
        {
            DropForwardLeadTrack(state, "association_lost");
            return false;
        }

        if (ageSeconds > EffectiveRadarContinuityHoldMaxSeconds())
        {
            DropForwardLeadTrack(state, "hold_expired");
            return false;
        }

        if (azimuthAbsDeg > EffectiveRadarContinuityHoldHalfAngleDeg())
        {
            DropForwardLeadTrack(state, "hold_angle_exceeded");
            return false;
        }

        confidence = ComputeLeadTrackConfidence(state, azimuthAbsDeg, ageSeconds);
        state.radar_fwd_track_confidence = confidence;
        if (confidence < EffectiveRadarContinuityHoldMinConfidence())
        {
            DropForwardLeadTrack(state, "hold_confidence_low");
            return false;
        }

        state.radar_fwd_detected = 1.0f;
        state.radar_fwd_distance_m = Mathf.Max(0.1f, trueDist);
        state.radar_fwd_range_rate_mps = noisyRate;
        state.radar_fwd_snr = Mathf.Max(0.05f, snr * confidence);
        state.radar_fwd_reject_reason = "accepted";
        state.radar_fwd_track_source = "continuity_hold";
        state.radar_fwd_track_hold_reason = "same_lane_curve_dropout";
        state.radar_fwd_track_confidence = confidence;
        forwardLeadTrack.active = true;
        forwardLeadTrack.lastGapM = state.radar_fwd_distance_m;
        forwardLeadTrack.lastRangeRateMps = state.radar_fwd_range_rate_mps;
        forwardLeadTrack.lastConfidence = confidence;
        return true;
    }

    private void PopulateForwardRadarTargetDiagnostics(
        VehicleState state,
        Transform carTx,
        Vector3 egoForward,
        Vector3 leadWorldPos,
        Vector3 leadForward
    )
    {
        state.radar_fwd_candidate_present = 1.0f;
        state.radar_fwd_target_same_lane_confidence = -1.0f;
        state.radar_fwd_target_lane_offset_m = 0.0f;
        state.radar_fwd_target_arc_distance_m = 0.0f;
        state.radar_fwd_target_lane_index = -1;
        state.radar_fwd_target_speed_mps = 0.0f;
        // Phase 3 (2026-11-12): the candidate's lane index and road speed on EVERY path, AFTER the reset above (the first build set them before it and the reset won; the Phase 1 lane index was set only on the
        // fallback branch below, so it read −1 whenever the GT road-frame metrics were valid — i.e. always).
        TrackWaypointFollower candidateFollower = leadVehicle != null ? leadVehicle.GetComponent<TrackWaypointFollower>() : null;
        if (candidateFollower != null)
        {
            state.radar_fwd_target_lane_index = candidateFollower.laneIndex;
            state.radar_fwd_target_speed_mps = candidateFollower.CurrentSpeed;
        }

        Vector3 toLead = leadWorldPos - carTx.position;
        if (toLead.sqrMagnitude > 1e-6f)
        {
            state.radar_fwd_target_azimuth_deg = Vector3.SignedAngle(
                egoForward,
                toLead.normalized,
                Vector3.up
            );
        }
        else
        {
            state.radar_fwd_target_azimuth_deg = 0.0f;
        }

        float egoHeadingDeg = HeadingDegFromDirection(egoForward);
        float leadHeadingDeg = HeadingDegFromDirection(leadForward);
        state.radar_fwd_target_heading_delta_deg = Mathf.DeltaAngle(egoHeadingDeg, leadHeadingDeg);

        if (groundTruthReporter != null)
        {
            float egoRoadHeadingDeg;
            float egoObjectHeadingDeg;
            float egoHeadingDeltaDeg;
            float egoRoadLateralOffset;
            float egoArcDistanceM;
            float leadRoadHeadingDeg;
            float leadObjectHeadingDeg;
            float leadHeadingDeltaDeg;
            float leadRoadLateralOffset;
            float leadArcDistanceM;
            bool egoMetricsValid = groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(
                carTx.position,
                egoForward,
                out egoRoadHeadingDeg,
                out egoObjectHeadingDeg,
                out egoHeadingDeltaDeg,
                out egoRoadLateralOffset,
                out egoArcDistanceM
            );
            bool leadMetricsValid = groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(
                leadWorldPos,
                leadForward,
                out leadRoadHeadingDeg,
                out leadObjectHeadingDeg,
                out leadHeadingDeltaDeg,
                out leadRoadLateralOffset,
                out leadArcDistanceM
            );
            if (egoMetricsValid && leadMetricsValid)
            {
                state.radar_fwd_target_lane_offset_m = leadRoadLateralOffset;
                float expectedLaneOffset = groundTruthReporter.GetCurrentLaneCenterOffsetMeters();
                // A lane still occupied by our body remains relevant after the
                // centre crosses the divider. Use the same body-overlap rule as
                // candidate selection and retain the selected-lane association.
                float laneWidth = Mathf.Max(0.1f, groundTruthReporter.GetLaneWidthMeters());
                float physicalLaneOffset = groundTruthReporter.GetLaneCenterOffsetForLane(groundTruthReporter.GetLaneIndexAtOffset(egoRoadLateralOffset));
                int leadLane = groundTruthReporter.GetLaneIndexAtOffset(leadRoadLateralOffset);
                float leadLaneCenter = groundTruthReporter.GetLaneCenterOffsetForLane(leadLane);
                float laneDelta = ForwardRadarLaneOffsetDelta(leadRoadLateralOffset, expectedLaneOffset,
                    physicalLaneOffset, egoRoadLateralOffset, leadLaneCenter, laneWidth,
                    ProjectedBodyHalfWidth(carTx.right, egoForward, egoRoadHeadingDeg));
                state.radar_fwd_target_same_lane_confidence = Mathf.Clamp01(
                    1.0f - (laneDelta / laneWidth)
                );

                float pathLength = Mathf.Max(0.01f, groundTruthReporter.GetPathLength());
                float arcDelta = leadArcDistanceM - egoArcDistanceM;
                if (pathLength > 0.01f)
                {
                    if (arcDelta > pathLength * 0.5f)
                    {
                        arcDelta -= pathLength;
                    }
                    else if (arcDelta < -pathLength * 0.5f)
                    {
                        arcDelta += pathLength;
                    }
                }
                state.radar_fwd_target_arc_distance_m = arcDelta;
                return;
            }
        }

        TrackWaypointFollower leadFollower = leadVehicle != null
            ? leadVehicle.GetComponent<TrackWaypointFollower>()
            : null;
        if (leadFollower != null)
        {
            state.radar_fwd_target_lane_offset_m = leadFollower.laneOffsetM;
            state.radar_fwd_target_lane_index = leadFollower.laneIndex;
        }
    }

    /// <summary>
    /// Emulates a forward-looking Doppler radar via a SphereCast.
    /// Populates the four radar_fwd_* fields on <paramref name="state"/>.
    /// No-lead or out-of-cone → all fields zero (Python treats radar_fwd_detected==0 as no return).
    /// </summary>
    private void ComputeForwardRadar(VehicleState state)
    {
        // Zero out before every frame so stale data never lingers.
        state.radar_fwd_detected    = 0.0f;
        state.radar_fwd_distance_m  = 0.0f;
        state.radar_fwd_range_rate_mps = 0.0f;
        state.radar_fwd_snr         = 0.0f;
        state.radar_fwd_candidate_present = 0.0f;
        state.radar_fwd_reject_reason = "no_candidate";
        state.radar_fwd_target_azimuth_deg = 0.0f;
        state.radar_fwd_target_heading_delta_deg = 0.0f;
        state.radar_fwd_target_same_lane_confidence = -1.0f;
        state.radar_fwd_target_lane_offset_m = 0.0f;
        state.radar_fwd_target_arc_distance_m = 0.0f;
        state.radar_fwd_target_lane_index = -1;
        state.radar_fwd_target_speed_mps = 0.0f;
        state.radar_fwd_association_eligible = 0.0f;
        state.radar_fwd_track_active = forwardLeadTrack.active ? 1.0f : 0.0f;
        state.radar_fwd_track_source = forwardLeadTrack.active ? forwardLeadTrack.source : "none";
        state.radar_fwd_track_age_ms = 0.0f;
        state.radar_fwd_track_confidence = forwardLeadTrack.active ? forwardLeadTrack.lastConfidence : 0.0f;
        state.radar_fwd_track_hold_reason = "none";
        state.radar_fwd_track_drop_reason = "none";
        state.lead_collision_detected = false;
        state.lead_collision_override_active = false;

        if (leadVehicle == null || carController == null)
        {
            DropForwardLeadTrack(state, "no_candidate");
            return;
        }

        Transform carTx  = carController.transform;
        Vector3   origin = carTx.position + Vector3.up * 0.5f;  // mid-bumper height
        Vector3   fwd    = carTx.forward;
        Vector3   leadForward = leadVehicle.transform.forward.normalized;

        // Compute lead position directly from transform — avoids SphereCast hitting road geometry
        // first (sphere radius 0.8m sweeps below road surface and is rejected before reaching lead).
        Vector3 leadCenter = leadVehicle.transform.position + Vector3.up * (leadVehicle.vehicleBoxSize.y * 0.5f);
        Vector3 toTarget   = leadCenter - origin;
        float   trueDist   = toTarget.magnitude;
        float   targetAzimuthAbsDeg = 0.0f;

        PopulateForwardRadarTargetDiagnostics(
            state,
            carTx,
            fwd,
            leadVehicle.transform.position,
            leadForward
        );
        targetAzimuthAbsDeg = Mathf.Abs(state.radar_fwd_target_azimuth_deg);

        // Collision override: report 0 m gap at high SNR so Python TTC guard fires immediately.
        if (leadVehicle.CollisionDetected)
        {
            state.lead_collision_detected   = true;
            state.lead_collision_override_active = true;
            state.radar_fwd_detected       = 1.0f;
            state.radar_fwd_distance_m     = 0.1f;   // < any TTC threshold → instant ESTOP
            state.radar_fwd_range_rate_mps = 0.0f;
            state.radar_fwd_snr            = 9.0f;   // high confidence
            state.radar_fwd_reject_reason  = "collision_override";
            RefreshForwardLeadTrack(state, state.radar_fwd_distance_m, 0.0f, 1.0f, "collision_override");
            return;
        }

        bool sameLaneEligible = IsSameLaneLeadEligible(state, trueDist);
        bool sameLaneAssociatedCapture = sameLaneEligible && targetAzimuthAbsDeg <= EffectiveRadarAssociationHalfAngleDeg();
        state.radar_fwd_association_eligible = sameLaneEligible ? 1.0f : 0.0f;
        if (state.radar_fwd_target_same_lane_confidence >= 0.0f && !sameLaneEligible)
        {
            // Diagnose WHICH gate inside IsSameLaneLeadEligible fired so the
            // reject_reason label is honest. Previously this code defaulted
            // every non-opposite-direction rejection to "wrong_lane" even
            // when the actual cause was the range gate (Test 4 in
            // IsSameLaneLeadEligible) — leading to false-positive lane-
            // association warnings in the 2026-05-03 A1 ACC sweep (1112/1113
            // wrong_lane rejections were actually arc_distance > radarMaxRangeM,
            // not lateral-lane misassignments).
            float absHeadingDelta = Mathf.Abs(state.radar_fwd_target_heading_delta_deg);
            float sameLaneConf = state.radar_fwd_target_same_lane_confidence;
            if (absHeadingDelta >= 135.0f)
            {
                state.radar_fwd_reject_reason = "opposite_direction";
            }
            else if (trueDist > radarMaxRangeM)
            {
                state.radar_fwd_reject_reason = "out_of_range";
            }
            else if (sameLaneConf < EffectiveRadarAssociationSameLaneConfidenceMin())
            {
                state.radar_fwd_reject_reason = "wrong_lane";
            }
            else if (absHeadingDelta > EffectiveRadarAssociationHeadingDeltaMaxDeg())
            {
                state.radar_fwd_reject_reason = "heading_delta_too_large";
            }
            else if (state.radar_fwd_target_arc_distance_m <= EffectiveRadarAssociationMinArcAheadM())
            {
                state.radar_fwd_reject_reason = "behind_or_at_ego";
            }
            else
            {
                state.radar_fwd_reject_reason = "wrong_lane";  // last-resort
            }
            DropForwardLeadTrack(state, state.radar_fwd_reject_reason);
            return;
        }

        // Range gate.
        if (trueDist > radarMaxRangeM)
        {
            state.radar_fwd_reject_reason = "out_of_range";
            DropForwardLeadTrack(state, "out_of_range");
            return;
        }

        Vector3 egoVel  = Vector3.zero;
        Rigidbody carRb = carController.GetComponent<Rigidbody>();
        if (carRb != null)
        {
            egoVel = carRb.velocity;
        }
        Vector3 leadVel = leadVehicle.Velocity;
        Vector3 relVel = egoVel - leadVel;
        float radialRate = Vector3.Dot(relVel, fwd);

        // Angle check: lead must be within ±radarHalfAngleDeg of bore-sight.
        Vector3 toHit    = toTarget.normalized;
        float   dotAngle = Vector3.Dot(fwd, toHit);
        float   cosLimit = Mathf.Cos(radarHalfAngleDeg * Mathf.Deg2Rad);
        float   assocCosLimit = Mathf.Cos(EffectiveRadarAssociationHalfAngleDeg() * Mathf.Deg2Rad);
        if (dotAngle < cosLimit)
        {
            string rejectReason = ClassifyForwardRadarRejectReason(
                state.radar_fwd_target_same_lane_confidence,
                state.radar_fwd_target_heading_delta_deg,
                true
            );
            state.radar_fwd_reject_reason = rejectReason;

            // Raw radar rejected the lead, but the same-lane association path is allowed
            // to keep a bounded current-frame capture for curved-road continuity.
            if (sameLaneAssociatedCapture && dotAngle >= assocCosLimit)
            {
                state.radar_fwd_reject_reason = "accepted";
                state.radar_fwd_track_hold_reason = "none";
                state.radar_fwd_track_drop_reason = "none";
            }
            else if (
                rejectReason == "out_of_cone_same_lane"
                && TryApplyForwardLeadHold(
                    state,
                    trueDist,
                    radialRate,
                    1.0f,
                    targetAzimuthAbsDeg,
                    sameLaneEligible,
                    out float heldConfidence
                )
            )
            {
                return;
            }
            else
            {
                DropForwardLeadTrack(state, rejectReason);
                return;  // target outside detection cone (e.g. lead is behind ego)
            }
        }

        // ── Gaussian noise (Box-Muller) ───────────────────────────────────────
        // u1/u2 ∈ (0,1); clamp away zero to avoid log(0).
        float u1 = Mathf.Max(1e-6f, UnityEngine.Random.value);
        float u2 = UnityEngine.Random.value;
        float gauss = Mathf.Sqrt(-2.0f * Mathf.Log(u1)) * Mathf.Cos(2.0f * Mathf.PI * u2);

        float noisyDist = trueDist + gauss * radarDistanceNoiseSigma;
        noisyDist = Mathf.Max(0.1f, noisyDist);  // non-negative guard

        // ── Doppler range-rate ────────────────────────────────────────────────
        // Radial relative velocity along radar bore-sight (positive = closing).
        // We need ego velocity: approximate from CarController Rigidbody if present.
        // Add Doppler noise (second independent Gaussian sample).
        float u3    = Mathf.Max(1e-6f, UnityEngine.Random.value);
        float u4    = UnityEngine.Random.value;
        float gaussB = Mathf.Sqrt(-2.0f * Mathf.Log(u3)) * Mathf.Cos(2.0f * Mathf.PI * u4);
        float noisyRate = radialRate + gaussB * radarRateNoiseSigma;

        // ── SNR model ─────────────────────────────────────────────────────────
        // Inverse-square law relative to a 30 m reference distance.
        // SNR = 1 at 30 m, falls to 0.25 at 60 m, rises to 4 at 15 m.
        float refDist = 30.0f;
        float snr     = (refDist * refDist) / Mathf.Max(0.1f, noisyDist * noisyDist);

        // ── Populate state fields ─────────────────────────────────────────────
        state.radar_fwd_detected       = 1.0f;
        state.radar_fwd_distance_m     = noisyDist;
        state.radar_fwd_range_rate_mps = noisyRate;
        state.radar_fwd_snr            = snr;
        state.radar_fwd_reject_reason  = "accepted";
        RefreshForwardLeadTrack(
            state,
            noisyDist,
            noisyRate,
            ComputeLeadTrackConfidence(state, targetAzimuthAbsDeg, 0.0f),
            dotAngle < cosLimit ? "same_lane_association" : "raw_detected"
        );
    }
}

/// <summary>
/// Control command data structure
/// </summary>
[System.Serializable]
public class ControlCommand
{
    public bool indication_enabled = false;
    public bool indication_hold_applied = false;
    public int indication_target_lane = -1;
    public int indication_side = 0;
    public string route_road_id = "";
    public string response_qualification_sha256 = "";
    public string response_path_epoch = "";
    public string route_connection_id = "";
    public string route_track_sha256 = "";
    public string trace_session = "";
    public long trace_seq;
    public double feedback_deadline_physics_s = -1;
    public bool feedback_deadline_enabled = false;
    public float steering;  // -1.0 to 1.0
    public float throttle;  // -1.0 to 1.0 (negative = reverse)
    public float brake;     // 0.0 to 1.0
    public bool emergency_stop = false;
    // Optional: Ground truth mode settings
    public bool ground_truth_mode = false;  // Enable direct velocity control
    public float ground_truth_speed = 5.0f;  // Speed for ground truth mode (m/s)
    // Optional: Randomize start on oval
    public bool randomize_start = false;
    public int randomize_request_id = 0;
    public int randomize_seed = -1;
    // Scene lighting: sun altitude in degrees (0=horizon, 90=overhead, -1=no change)
    public float sun_altitude_deg = -1.0f;
    public float sun_azimuth_deg = -1.0f;
    public int target_lane_index = -1;  // T-CAP-MULTILANE-HIGHWAY Phase 2: the planner's target lane (0 = left); -1 = not set. Read now, drives the radar's lane from Phase 3
    public float rolling_start_speed_mps = 0.0f;  // T-CAP-ROLLING-START (2026-11-25): > 0 = start the drive at this speed on the first command carrying it; 0 = a standing start
}

[System.Serializable]
public class UnityFeedback
{
    public float timestamp;
    // Control status
    public bool ground_truth_mode_active;
    public bool control_command_received;
    public float actual_steering_applied;
    public float actual_throttle_applied;
    public float actual_brake_applied;
    public float chassis_ground_min_clearance_m;
    public float chassis_ground_effective_min_clearance_m;
    public float chassis_ground_clearance_m;
    public float chassis_ground_penetration_m;
    public bool chassis_ground_contact;
    public int wheel_grounded_count;
    public bool wheel_colliders_ready;
    public bool force_fallback_active;
    // Ground truth data status
    public bool ground_truth_data_available;
    public bool ground_truth_reporter_enabled;
    public bool path_curvature_calculated;
    // Errors/warnings (not implemented yet - could collect from Debug.Log)
    public string unity_errors;
    public string unity_warnings;
    // Internal state
    public string car_controller_mode;
    public bool av_control_enabled;
    // Frame info
    public int unity_frame_count;
    public float unity_time;
}
