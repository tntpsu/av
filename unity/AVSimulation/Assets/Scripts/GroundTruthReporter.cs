using UnityEngine;

/// <summary>
/// Reports ground truth lane positions for validation and testing.
/// Calculates actual lane center position in world and vehicle coordinates.
/// Supports both straight roads (fixed positions) and curved roads (dynamic from RoadGenerator).
/// </summary>
public class GroundTruthReporter : MonoBehaviour
{
    private const int LeftLaneIndex = 0;
    private const int RightLaneIndex = 1;

    [Header("Lane Configuration (Straight Road Only)")]
    [Tooltip("Left lane line X position in world coordinates (straight road only)")]
    public float leftLaneXWorld = -3.6f;  // Left edge of road/lane
    
    [Tooltip("Right lane line X position in world coordinates (straight road only)")]
    public float rightLaneXWorld = 3.6f;  // Right edge of road/lane
    
    [Tooltip("Lane width in meters (total road width if single lane)")]
    public float laneWidth = 7.2f;  // Default single-lane width (straight-road only)
    
    [Header("Current Lane")]
    [Tooltip("Selected lane index for GT/debug outputs (0=left, 1=right). This is not an authoritative ego-lane contract.")]
    public int currentLane = RightLaneIndex; // Right lane by default
    
    [Header("Road Detection")]
    [Tooltip("Auto-detect RoadGenerator for dynamic ground truth (oval track)")]
    public bool autoDetectRoadGenerator = true;
    [Tooltip("Treat the center line as the left lane line when using dynamic ground truth")]
    public bool useCenterLineAsLeftLane = true;
    
    [Header("Time-Based Reference Path")]
    [Tooltip("Use time-based reference path (moves at constant speed) instead of car position")]
    public bool useTimeBasedReference = true;

    [Tooltip("Start the car in the center of the right lane when using dynamic ground truth")]
    public bool startInRightLane = true;
    // Lane layout from the track config (T-CAP-MULTILANE-HIGHWAY Phase 1, 2026-11-11). laneCount 2 and configuredEgoLane −1 reproduce the
    // legacy two-lane behaviour bit for bit: per-lane centre offset (i − (N−1)/2)·(roadWidth/N) = ±roadWidth/4 for N = 2.
    public int laneCount = 2;
    public int configuredEgoLane = -1;       // −1 = startInRightLane decides
    public void ApplyLaneLayout(int lanes, float laneWidthM, int egoLane)
    {
        laneCount = Mathf.Max(1, lanes);
        configuredEgoLane = egoLane;
        if (laneWidthM > 0f) laneWidth = laneWidthM;
    }
    // 2026-11-10 (T-LMPC-LOOP-DESIGN-CORRECT-MODEL): the road heading reported to the stack used TrackPath.GetDirectionAtDistance at the
    // nearest SAMPLE, i.e. the chord of the segment ending there — half a sample behind the car (0.2–0.5° on every arc, the sign of κ),
    // which the LMPC's heading gain turned into 0.03–0.08 m of outside offset. true = centred tangent (centre(s+0.5 m) − centre(s−0.5 m)),
    // the same construction GetReferencePoint uses for the lookahead; false = legacy chord. Recorded per frame as roadHeadingCenteredTangent.
    public bool roadHeadingCenteredTangent = true;
    // 2026-11-13 (T-GT-PATH-CURVATURE-GRADE-ARTEFACT): GetPathCurvature measures the heading change of the HORIZONTAL (plan-view) path.
    // The legacy 3-D Vector3.Angle read a grade ramp's PITCH change as curvature (hill's 5 m grade transitions: −0.0177, an R56 right-hander,
    // negative on the climb and the descent because Cross(prev, next) of two vectors in one vertical plane has Dot(·, up) ≈ 0 and Mathf.Sign(0) = +1),
    // and the LMPC's steady-sideslip model scheduled +1.5–1.7° of false heading state on it. false = legacy 3-D formula (kill-switch).
    // Recorded per frame as pathCurvatureHorizontalProjection (absent = pre-rebuild player). Identity on every flat track (y constant).
    public bool pathCurvatureHorizontalProjection = true;
    // 2026-11-16 (T-TRAFFIC-STATION-QUANTISED-1M): the station was that of the NEAREST path sample (sample_spacing 1 m; 0.5 m on hairpin_15), so
    // every traffic gap moved in 1 m steps and the ego's road heading was a staircase of κ·spacing on every arc. true = the Frenet projection
    // onto the path segment (TrackPath.ProjectToDistance). Two arms so the gaps and the ego's own frame are gated separately:
    //   trafficStationContinuous — TryGetRoadFrameMetricsAtWorldPosition, i.e. BOTH ends of every gap (lane table, IDM leaders, radar lead metrics);
    //   egoStationContinuous     — every other caller; it also makes the centred-tangent half-window spacing/2 and GetPathCurvature read centred
    //                              tangents (segment directions on a continuous station read κ 1.32× high between samples).
    // CLI: --gt-traffic-station-continuous / --gt-ego-station-continuous. Recorded per frame as gtStationProjectionTraffic / gtStationProjectionEgo.
    public bool trafficStationContinuous = false;
    public bool egoStationContinuous = false;
    // 2026-11-22 (T-UNITY-SPAWN-ON-ARC): the start pose wrote the rigidbody ORIGIN onto the road surface, so the chassis box (its bottom
    // 0.50 m below the origin) started 0.50 m inside the road mesh, 0.80 m under ride height, and PhysX's ejection was a clean pop or a
    // 16–168 kN·s kick depending on where the mesh's triangle edges cut the box. true = the origin at static ride height above the road
    // point (CarController.PlaceAtRideHeight); false = legacy. CLI: --spawn-at-ride-height. Recorded per frame as spawnAtRideHeight
    // (1 only when the placement was APPLIED).
    public bool spawnAtRideHeight = false;
    public bool spawnRideHeightApplied = false;
    public float lastEgoStationM = -1.0f;     // the ego's station under the ego arm, refreshed by GetRoadFrameMetrics()
    // Course (velocity-direction) heading error and body slip, refreshed by every GetRoadFrameMetrics() call (2026-11-10,
    // T-GT-HEADING-IS-BODY-NOT-COURSE): the LMPC's kinematic heading state is the COURSE; the body sits 0.06–0.39° off its own
    // travel on steady arcs (WheelCollider sideslip). Below 0.5 m/s the course is undefined and equals the body heading.
    public float lastCourseDeltaDeg = 0.0f;   // course − road tangent, deg, + right (same convention as headingDeltaDeg)
    public float lastBodySlipDeg = 0.0f;      // body − course, deg, + right
    
    [Tooltip("Reference speed for time-based path (m/s)")]
    public float referenceSpeed = 5.0f;

    [Header("Ground Truth Lookahead")]
    [Tooltip("Lookahead distance (m) used for ground truth lane positions and road-center debug")]
    public float groundTruthLookaheadDistance = 8.0f;
    
    private Transform carTransform;
    private Camera avCamera;  // NEW: Camera reference for calculating ground truth from camera position
    private RoadGenerator roadGenerator;
    private bool useDynamicGroundTruth = false;
    private float pathStartTime = 0f;
    private float ovalPathLength = 0f;
    private bool? commandLineCenterLineAsLeftLane = null;
    
    // PERFORMANCE: Cache Rigidbody reference to avoid GetComponent() calls every frame
    private Rigidbody cachedCarRigidbody = null;
    
    void Start()
    {
        currentLane = NormalizeLaneIndex(currentLane);
        commandLineCenterLineAsLeftLane = GetCommandLineBool("--gt-centerline-as-left-lane");
        if (commandLineCenterLineAsLeftLane.HasValue)
        {
            useCenterLineAsLeftLane = commandLineCenterLineAsLeftLane.Value;
            Debug.Log($"GroundTruthReporter: CLI override centerLineAsLeftLane={useCenterLineAsLeftLane}");
        }
        bool? cliTrafficStation = GetCommandLineBool("--gt-traffic-station-continuous");
        if (cliTrafficStation.HasValue) trafficStationContinuous = cliTrafficStation.Value;
        bool? cliEgoStation = GetCommandLineBool("--gt-ego-station-continuous");
        if (cliEgoStation.HasValue) egoStationContinuous = cliEgoStation.Value;
        bool? cliSpawnRideHeight = GetCommandLineBool("--spawn-at-ride-height");
        if (cliSpawnRideHeight.HasValue) spawnAtRideHeight = cliSpawnRideHeight.Value;
        Debug.Log($"GroundTruthReporter: station projection traffic={(trafficStationContinuous ? "segment" : "nearest_sample")} ego={(egoStationContinuous ? "segment" : "nearest_sample")}");

        // If attached to car, use this transform directly
        // Otherwise, find the car GameObject
        if (transform.name.Contains("Car") || GetComponent<CarController>() != null)
        {
            // This component is on the car itself
            carTransform = transform;
            Debug.Log($"GroundTruthReporter.Start: Using attached transform '{transform.name}'");
        }
        else
        {
            // Try multiple ways to find the car
            GameObject car = GameObject.Find("CarPrefab");
            if (car == null)
            {
                car = GameObject.Find("Car");
            }
            if (car == null)
            {
                // Try finding by component
                CarController carController = FindObjectOfType<CarController>();
                if (carController != null)
                {
                    car = carController.gameObject;
                }
            }
            
            if (car != null)
            {
                carTransform = car.transform;
                Debug.Log($"GroundTruthReporter.Start: Found car '{car.name}' at position {carTransform.position}");
            }
            else
            {
                Debug.LogError("GroundTruthReporter.Start: Could not find car! " +
                             $"Transform name: '{transform.name}', " +
                             $"Has CarController: {GetComponent<CarController>() != null}");
            }
        }
        
        // NEW: Find camera for calculating ground truth from camera position (matches perception)
        // Camera is typically a child of the car, named "AVCamera"
        if (carTransform != null)
        {
            Transform cameraTransform = carTransform.Find("AVCamera");
            if (cameraTransform != null)
            {
                avCamera = cameraTransform.GetComponent<Camera>();
                if (avCamera != null)
                {
                    Debug.Log($"GroundTruthReporter.Start: Found camera '{avCamera.name}' at local position {cameraTransform.localPosition}");
                }
            }
            // Fallback: search by name
            if (avCamera == null)
            {
                GameObject cameraObj = GameObject.Find("AVCamera");
                if (cameraObj != null)
                {
                    avCamera = cameraObj.GetComponent<Camera>();
                    if (avCamera != null)
                    {
                        Debug.Log($"GroundTruthReporter.Start: Found camera '{avCamera.name}' by name");
                    }
                }
            }
            if (avCamera == null)
            {
                Debug.LogWarning("GroundTruthReporter.Start: Camera not found! Ground truth will use car position instead of camera position.");
            }
        }
        
        // PERFORMANCE: Initialize cached Rigidbody in Start() to ensure it's always available
        // This prevents null reference issues on first frame
        if (carTransform != null && cachedCarRigidbody == null)
        {
            cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
            if (cachedCarRigidbody == null)
            {
                Debug.LogWarning("GroundTruthReporter.Start: Could not find Rigidbody on carTransform. Some features may not work correctly.");
            }
        }
        
        // Try to find RoadGenerator for dynamic ground truth (oval track)
        if (autoDetectRoadGenerator)
        {
            roadGenerator = FindObjectOfType<RoadGenerator>();
            if (roadGenerator != null)
            {
                useDynamicGroundTruth = true;
                // The selected lane starts as the configured ego lane (N − 1 = the legacy right lane for two lanes).
                currentLane = GetConfiguredEgoLaneIndex();
                // Ensure dynamic tracks treat the center line as the left lane line by default,
                // unless overridden by command-line flag.
                if (!commandLineCenterLineAsLeftLane.HasValue)
                {
                    useCenterLineAsLeftLane = true;
                }
                laneWidth = useCenterLineAsLeftLane ? roadGenerator.roadWidth * 0.5f : roadGenerator.roadWidth;
                
                // Calculate oval path length for time-based reference
                CalculateOvalPathLength();
                
                // Initialize time-based reference
                if (useTimeBasedReference)
                {
                    // Optional: Override start position from track config
                    if (roadGenerator.TryGetStartT(out float overrideStartT))
                    {
                        Vector3 startPos = roadGenerator.GetOvalCenterPoint(overrideStartT);
                        Vector3 startDir = roadGenerator.GetOvalDirection(overrideStartT);
                        if (startInRightLane)
                        {
                            Vector3 roadRight = Vector3.Cross(Vector3.up, startDir).normalized;
                            float laneOffset = GetLaneCount() == 2 ? roadGenerator.roadWidth * 0.25f : GetLaneCenterOffsetForLane(GetConfiguredEgoLaneIndex());
                            startPos += roadRight * laneOffset;
                        }

                        if (carTransform != null)
                        {
                            if (cachedCarRigidbody != null)
                            {
                                cachedCarRigidbody.position = startPos;
                                cachedCarRigidbody.rotation = Quaternion.LookRotation(startDir, Vector3.up);
                                cachedCarRigidbody.velocity = Vector3.zero;
                                cachedCarRigidbody.angularVelocity = Vector3.zero;
                                ApplySpawnRideHeight(startPos, startDir);
                            }
                            else
                            {
                                carTransform.position = startPos;
                                carTransform.rotation = Quaternion.LookRotation(startDir, Vector3.up);
                            }
                        }

                        float startDistance = GetDistanceAlongPath(0f, overrideStartT);
                        pathStartTime = Time.time - (startDistance / referenceSpeed);
                        Debug.Log($"GroundTruthReporter: Using start override t={overrideStartT:F3}, distance={startDistance:F2}m");
                    }
                    else
                    {
                    // CRITICAL FIX: Initialize path reference based on car's starting position
                    // This prevents the car from jumping to path start (t=0) when ground truth mode activates
                    if (carTransform != null)
                    {
                        if (startInRightLane)
                        {
                            Vector3 startPos = roadGenerator.GetOvalCenterPoint(0f);
                            Vector3 startDir = roadGenerator.GetOvalDirection(0f);
                            Vector3 roadRight = Vector3.Cross(Vector3.up, startDir).normalized;
                            float laneOffset = GetLaneCount() == 2 ? roadGenerator.roadWidth * 0.25f : GetLaneCenterOffsetForLane(GetConfiguredEgoLaneIndex());
                            startPos += roadRight * laneOffset;
                            if (cachedCarRigidbody != null)
                            {
                                cachedCarRigidbody.position = startPos;
                                cachedCarRigidbody.rotation = Quaternion.LookRotation(startDir, Vector3.up);
                                cachedCarRigidbody.velocity = Vector3.zero;
                                cachedCarRigidbody.angularVelocity = Vector3.zero;
                                ApplySpawnRideHeight(startPos, startDir);
                            }
                            else
                            {
                                carTransform.position = startPos;
                                carTransform.rotation = Quaternion.LookRotation(startDir, Vector3.up);
                            }
                        }
                        Vector3 carStartPos;
                        // PERFORMANCE: Use cached Rigidbody (already initialized above)
                        if (cachedCarRigidbody != null)
                        {
                            carStartPos = cachedCarRigidbody.position;
                        }
                        else
                        {
                            carStartPos = carTransform.position;
                        }
                        
                        // Find closest point on path to car's starting position
                        float startT = FindClosestPointOnOval(carStartPos);
                        
                        // Calculate distance from path start (t=0) to car's starting position
                        float startDistance = GetDistanceAlongPath(0f, startT);
                        
                        // Set pathStartTime so that at Time.time, we're at the car's starting position
                        // elapsedTime = 0 when ground truth mode starts
                        // distanceTraveled = referenceSpeed * 0 = 0
                        // We want: normalizedDistance = startDistance
                        // So we need: pathStartTime = Time.time - (startDistance / referenceSpeed)
                        pathStartTime = Time.time - (startDistance / referenceSpeed);
                        
                        // Verify distance calculation matches
                        float verifyDistance = GetDistanceAlongPath(0f, startT);
                        Debug.Log($"GroundTruthReporter: Using TIME-BASED reference path at {referenceSpeed}m/s. " +
                                 $"Path length: {ovalPathLength}m. " +
                                 $"Car starts at t={startT:F3}, distance={startDistance:F2}m from path start (verified: {verifyDistance:F2}m). " +
                                 $"Adjusted pathStartTime to prevent jump.");
                    }
                    else
                    {
                        // Fallback: start at path beginning
                        pathStartTime = Time.time;
                        Debug.Log($"GroundTruthReporter: Using TIME-BASED reference path at {referenceSpeed}m/s. Path length: {ovalPathLength}m. " +
                                 $"WARNING: carTransform not found, starting at path beginning (t=0)");
                    }
                    }
                }
                else
                {
                    Debug.Log($"GroundTruthReporter: Using CAR POSITION-based reference path");
                }
                
                Debug.Log(
                    $"GroundTruthReporter: Found RoadGenerator - using DYNAMIC ground truth for oval track. " +
                    $"roadWidth={roadGenerator.roadWidth:F2}m laneWidth={laneWidth:F2}m " +
                    $"centerLineAsLeftLane={useCenterLineAsLeftLane}"
                );
            }
            else
            {
                useDynamicGroundTruth = false;
                Debug.Log($"GroundTruthReporter: No RoadGenerator found - using STATIC ground truth (straight road). " +
                         $"leftLaneXWorld={leftLaneXWorld}m, rightLaneXWorld={rightLaneXWorld}m, laneWidth={laneWidth}m");
            }
        }
        else
        {
            useDynamicGroundTruth = false;
            Debug.Log($"GroundTruthReporter: Auto-detect disabled - using STATIC ground truth. " +
                     $"leftLaneXWorld={leftLaneXWorld}m, rightLaneXWorld={rightLaneXWorld}m, laneWidth={laneWidth}m");
        }
    }

    private int NormalizeLaneIndex(int laneIndex)
    {
        return Mathf.Clamp(laneIndex, 0, Mathf.Max(0, GetLaneCount() - 1));
    }

    public int GetConfiguredEgoLaneIndex()
    {
        TrackConfig c = ActiveTrackConfigOrNull();
        if (c != null && c.egoLane >= 0) return NormalizeLaneIndex(c.egoLane);
        if (configuredEgoLane >= 0) return NormalizeLaneIndex(configuredEgoLane);
        return startInRightLane ? Mathf.Max(0, GetLaneCount() - 1) : LeftLaneIndex;
    }

    private TrackConfig ActiveTrackConfigOrNull()
    {
        return roadGenerator != null ? roadGenerator.ActiveTrackConfig : null;
    }

    public int GetLaneCount()
    {
        TrackConfig c = ActiveTrackConfigOrNull();
        if (c != null && c.lanes > 0) return c.lanes;
        return Mathf.Max(1, laneCount);
    }

    public float GetLaneWidthMeters()
    {
        float roadWidth = GetRoadWidthMeters();
        return roadWidth > 0f ? roadWidth / GetLaneCount() : laneWidth;
    }

    public int GetSelectedLaneIndex()
    {
        return NormalizeLaneIndex(currentLane);
    }

    /// <summary>Phase 3 (T-CAP-MULTILANE-HIGHWAY, 2026-11-12): the planner's TARGET lane becomes the selected lane, so every
    /// selected-lane ground-truth field (cross-track at the car, lane lines, lane centre at the lookahead) and the radar's lane
    /// association follow the behaviour layer's decision at the frame it is received.</summary>
    private ResponseNoRequestControl responseNoRequestControl;
    public void BindResponseNoRequestControl(ResponseNoRequestControl control)
    {
        if (control == null || responseNoRequestControl != null)
            throw new System.ArgumentException("Native no-request reporting lock can only be bound once");
        responseNoRequestControl = control;
    }

    public void SetSelectedLane(int laneIndex)
    {
        if (responseNoRequestControl != null) {
            responseNoRequestControl.RequireTarget(laneIndex);
            if (laneIndex < 0) throw new System.ArgumentException("Explicit original reporting lane required");
        }
        currentLane = NormalizeLaneIndex(laneIndex);
    }

    /// <summary>The lane whose centre is nearest to a road-frame lateral offset (+right): the lane a vehicle is physically IN.</summary>
    public int GetLaneIndexAtOffset(float roadLateralOffsetM)
    {
        float w = Mathf.Max(0.1f, GetLaneWidthMeters());
        int n = GetLaneCount();
        return NormalizeLaneIndex(Mathf.RoundToInt(roadLateralOffsetM / w + (n - 1) * 0.5f));
    }

    /// <summary>The road's traffic rule from the track YAML (`lane_change_permitted`); false on two-way roads.</summary>
    public bool GetLaneChangePermitted()
    {
        TrackConfig c = ActiveTrackConfigOrNull();
        return c != null && c.laneChangePermitted;
    }

    public bool SelectedLaneMatchesEgoLane()
    {
        return GetSelectedLaneIndex() == GetConfiguredEgoLaneIndex();
    }

    public string GetLaneSelectionSource()
    {
        return SelectedLaneMatchesEgoLane() ? "ego_start_lane" : "selected_lane_override";
    }

    public string GetLaneSelectionReason()
    {
        return SelectedLaneMatchesEgoLane()
            ? (startInRightLane ? "start_in_right_lane" : "start_in_left_lane")
            : "current_lane_override";
    }

    public float GetEgoLaneCenterAtCar()
    {
        return GetLaneCenterAtCar(GetConfiguredEgoLaneIndex());
    }

    public float GetEgoLaneCenterAtLookahead(float lookaheadDistance = 8.0f)
    {
        return GetLaneCenterAtLookahead(lookaheadDistance, GetConfiguredEgoLaneIndex());
    }

    public float GetEgoLaneCenterOffsetRoadFrame()
    {
        return GetLaneCenterOffsetForLane(GetConfiguredEgoLaneIndex());
    }

    public static bool? ParseCommandLineBool(string[] args, string name)
    {
        for (int i = 0; i < args.Length - 1; i++)
        {
            if (args[i] == name)
            {
                string value = args[i + 1].Trim().ToLowerInvariant();
                if (value == "true" || value == "1") return true;
                if (value == "false" || value == "0") return false;
                return null;
            }
        }
        return null;
    }

    private void ApplySpawnRideHeight(Vector3 roadPoint, Vector3 roadDir)
    {
        if (!spawnAtRideHeight || cachedCarRigidbody == null)
        {
            return;
        }
        CarController car = cachedCarRigidbody.GetComponent<CarController>();
        spawnRideHeightApplied = car != null && car.PlaceAtRideHeight(roadPoint, Quaternion.LookRotation(roadDir, Vector3.up));
        if (!spawnRideHeightApplied)
        {
            Debug.LogWarning("GroundTruthReporter: spawn at ride height unavailable; the start pose is the legacy road-surface point.");
        }
    }

    private static bool? GetCommandLineBool(string name)
    {
        return ParseCommandLineBool(System.Environment.GetCommandLineArgs(), name);
    }

    float CentredTangentHalfWindowM(float pathLen)
    {
        TrackPath tp = roadGenerator != null ? roadGenerator.TrackPath : null;
        if (egoStationContinuous && tp != null) return 0.5f * Mathf.Max(0.02f, tp.SampleSpacing);
        return Mathf.Clamp(pathLen * 0.001f, 0.1f, 0.5f);
    }

    Vector3 CentredTangentAtDistance(float s, float h)
    {
        float a = s - h, b = s + h;
        TrackPath tp = roadGenerator.TrackPath;
        if (tp != null && !tp.IsClosed)
        {
            a = Mathf.Clamp(a, 0f, tp.TotalLength - 0.001f);
            b = Mathf.Clamp(b, 0f, tp.TotalLength - 0.001f);
        }
        Vector3 centred = tp != null
            ? tp.GetDisplacementBetweenDistances(a, b)
            : roadGenerator.GetCenterPointAtDistance(b) - roadGenerator.GetCenterPointAtDistance(a);
        centred.y = 0.0f;
        return centred.sqrMagnitude > 1e-6f ? centred.normalized : Vector3.zero;
    }
    
    /// <summary>
    /// Calculate the total length of the oval path.
    /// </summary>
    void CalculateOvalPathLength()
    {
        if (roadGenerator == null) return;
        
        // Sample the path to calculate approximate length
        int samples = 1000;
        float totalLength = 0f;
        Vector3 prevPoint = roadGenerator.GetOvalCenterPoint(0f);
        
        for (int i = 1; i <= samples; i++)
        {
            float t = (float)i / samples;
            Vector3 currentPoint = roadGenerator.GetOvalCenterPoint(t);
            totalLength += Vector3.Distance(prevPoint, currentPoint);
            prevPoint = currentPoint;
        }
        
        ovalPathLength = totalLength;
    }
    
    /// <summary>
    /// Get time-based reference point on oval path.
    /// Returns parameter t (0-1) based on elapsed time and reference speed.
    /// </summary>
    public float GetTimeBasedReferenceT()
    {
        if (ovalPathLength <= 0f) return 0f;
        
        float elapsedTime = Time.time - pathStartTime;
        float distanceTraveled = referenceSpeed * elapsedTime;
        
        // Wrap around if we've completed a full lap
        // Use Mathf.Repeat to handle wrapping correctly (handles negative values too)
        float normalizedDistance = Mathf.Repeat(distanceTraveled, ovalPathLength);
        
        // Convert distance to parameter t (0-1)
        float t = FindTFromDistance(normalizedDistance);
        
        // DEBUG: Log if t is stuck or if we're near problematic areas
        if (Time.frameCount % 60 == 0)  // Every ~2 seconds
        {
            // Check if t is near segment boundaries where issues might occur
            bool nearBoundary = (Mathf.Abs(t - 0.5f) < 0.02f) || (Mathf.Abs(t - 0.25f) < 0.02f) || 
                               (Mathf.Abs(t - 0.75f) < 0.02f) || (t > 0.98f) || (t < 0.02f);
            
            if (nearBoundary)
            {
                Debug.LogWarning($"GroundTruthReporter: GetTimeBasedReferenceT - near boundary: " +
                               $"t={t:F4}, normalizedDistance={normalizedDistance:F2}m, " +
                               $"elapsedTime={elapsedTime:F2}s, distanceTraveled={distanceTraveled:F2}m");
            }
        }
        
        return t;
    }
    
    /// <summary>
    /// Get the current reference position and direction on the path for direct car positioning.
    /// Returns (position, direction) in world coordinates.
    /// </summary>
    public (Vector3 position, Vector3 direction) GetCurrentReferencePath()
    {
        if (roadGenerator == null)
        {
            return (Vector3.zero, Vector3.forward);
        }
        
        float t;
        Vector3 roadCenter;
        Vector3 direction;
        if (useTimeBasedReference && useDynamicGroundTruth)
        {
            float pathLength = roadGenerator.GetPathLength();
            float elapsedTime = Time.time - pathStartTime;
            float distanceTraveled = referenceSpeed * elapsedTime;
            if (pathLength > 0.01f)
            {
                float normalizedDistance = Mathf.Repeat(distanceTraveled, pathLength);
                roadCenter = roadGenerator.GetCenterPointAtDistance(normalizedDistance);
                float tangentSampleDistance = Mathf.Clamp(pathLength * 0.001f, 0.1f, 0.5f);
                Vector3 prevPoint = roadGenerator.GetCenterPointAtDistance(normalizedDistance - tangentSampleDistance);
                Vector3 nextPoint = roadGenerator.GetCenterPointAtDistance(normalizedDistance + tangentSampleDistance);
                direction = (nextPoint - prevPoint);
                if (direction.sqrMagnitude < 1e-6f)
                {
                    direction = roadGenerator.GetDirectionAtDistance(normalizedDistance);
                }
                t = normalizedDistance / pathLength;
            }
            else
            {
                t = GetTimeBasedReferenceT();
                roadCenter = roadGenerator.GetOvalCenterPoint(t);
                direction = roadGenerator.GetOvalDirection(t);
            }
            
            // Debug: Log if t is stuck or invalid (every ~2 seconds)
            if (Time.frameCount % 60 == 0)
            {
                float normalizedDistance = Mathf.Repeat(distanceTraveled, roadGenerator.GetPathLength());
                Debug.Log($"GroundTruthReporter: Time-based reference - elapsedTime={elapsedTime:F2}s, " +
                         $"distanceTraveled={distanceTraveled:F2}m, normalizedDistance={normalizedDistance:F2}m, " +
                         $"t={t:F4}, pathLength={roadGenerator.GetPathLength():F2}m");
            }
        }
        else
        {
            // Fallback to closest point
            Vector3 carPos;
            // PERFORMANCE: Use cached Rigidbody instead of GetComponent() every frame
            if (cachedCarRigidbody != null)
            {
                carPos = cachedCarRigidbody.position;
            }
            else if (carTransform != null)
            {
                // Cache Rigidbody if not already cached
                if (cachedCarRigidbody == null)
                {
                    cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
                }
                if (cachedCarRigidbody != null)
                {
                    carPos = cachedCarRigidbody.position;
                }
                else
                {
                    carPos = carTransform.position;
                }
            }
            else
            {
                Debug.LogWarning("GroundTruthReporter: GetCurrentReferencePath - carTransform is null, returning zero");
                return (Vector3.zero, Vector3.forward);
            }
            t = FindClosestPointOnOval(carPos);
            roadCenter = roadGenerator.GetOvalCenterPoint(t);
            direction = roadGenerator.GetOvalDirection(t);
        }
        
        Vector3 position = GetLaneCenterPosition(roadCenter, direction, roadGenerator.roadWidth, currentLane, GetLaneCount());
        
        // Validate direction vector
        if (direction.sqrMagnitude < 0.01f)
        {
            // Direction is zero or near-zero - this is a problem!
            if (Time.frameCount % 60 == 0) // Log every ~2 seconds
            {
                Debug.LogError($"GroundTruthReporter: GetOvalDirection returned zero vector! " +
                             $"t={t:F4}, position={position}, direction={direction}, " +
                             $"sqrMagnitude={direction.sqrMagnitude}");
            }
            // Return forward direction as fallback
            direction = Vector3.forward;
        }
        
        return (position, direction);
    }

    public static Vector3 GetLaneCenterPosition(
        Vector3 roadCenter,
        Vector3 roadDirection,
        float roadWidth,
        int laneIndex,
        int laneCount = 2
    )
    {
        Vector3 roadRight = Vector3.Cross(Vector3.up, roadDirection).normalized;
        int n = Mathf.Max(1, laneCount);
        if (n == 2)
        {
            float laneOffset = roadWidth * 0.25f;      // legacy two-valued form, bit for bit
            float sign = laneIndex <= 0 ? -1f : 1f;
            return roadCenter + roadRight * (laneOffset * sign);
        }
        int i = Mathf.Clamp(laneIndex, 0, n - 1);
        return roadCenter + roadRight * ((i - (n - 1) * 0.5f) * (roadWidth / n));
    }

    /// <summary>
    /// Reset time-based reference to the car's current position.
    /// This prevents large jumps when ground truth mode is enabled after a delay.
    /// </summary>
    public bool ResetTimeBasedReferenceToCar(string reason = null)
    {
        if (!useTimeBasedReference || !useDynamicGroundTruth || roadGenerator == null)
        {
            return false;
        }
        
        Vector3 carPos;
        if (cachedCarRigidbody != null)
        {
            carPos = cachedCarRigidbody.position;
        }
        else if (carTransform != null)
        {
            cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
            carPos = cachedCarRigidbody != null ? cachedCarRigidbody.position : carTransform.position;
        }
        else
        {
            Debug.LogWarning("GroundTruthReporter: ResetTimeBasedReferenceToCar - carTransform is null");
            return false;
        }
        
        float startT = FindClosestPointOnOval(carPos);
        float startDistance = GetDistanceAlongPath(0f, startT);
        if (referenceSpeed > 0.01f)
        {
            pathStartTime = Time.time - (startDistance / referenceSpeed);
        }
        else
        {
            pathStartTime = Time.time;
        }
        
        string reasonText = string.IsNullOrWhiteSpace(reason) ? "" : $" Reason: {reason}.";
        Debug.Log($"GroundTruthReporter: Reset time-based reference to car position at t={startT:F3}, " +
                  $"distance={startDistance:F2}m.{reasonText}");
        return true;
    }

    /// <summary>
    /// Move the car to a random point on the oval and align its heading.
    /// </summary>
    public bool SetCarToRandomStart(int seed = -1)
    {
        if (!useDynamicGroundTruth || roadGenerator == null || carTransform == null)
        {
            Debug.LogWarning("GroundTruthReporter: Random start requires dynamic ground truth and car transform.");
            return false;
        }

        if (seed >= 0)
        {
            UnityEngine.Random.InitState(seed);
        }

        float t = UnityEngine.Random.value;
        Vector3 referencePosition = roadGenerator.GetOvalCenterPoint(t);
        Vector3 referenceDirection = roadGenerator.GetOvalDirection(t);
        if (referenceDirection.sqrMagnitude < 0.01f)
        {
            referenceDirection = Vector3.forward;
        }

        Vector3 currentPos = carTransform.position;
        referencePosition.y = currentPos.y;  // Keep car height consistent
        Quaternion targetRotation = Quaternion.LookRotation(referenceDirection.normalized, Vector3.up);

        if (cachedCarRigidbody == null)
        {
            cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
        }

        if (cachedCarRigidbody != null)
        {
            cachedCarRigidbody.position = referencePosition;
            cachedCarRigidbody.rotation = targetRotation;
            cachedCarRigidbody.linearVelocity = Vector3.zero;
            cachedCarRigidbody.angularVelocity = Vector3.zero;
        }
        else
        {
            carTransform.position = referencePosition;
            carTransform.rotation = targetRotation;
        }

        ResetTimeBasedReferenceToCar("Random start");
        Debug.Log($"GroundTruthReporter: Random start set to t={t:F3}, position={referencePosition}, direction={referenceDirection}");
        return true;
    }
    
    /// <summary>
    /// Find parameter t (0-1) that corresponds to given distance along path.
    /// Uses binary search for accuracy.
    /// </summary>
    float FindTFromDistance(float targetDistance)
    {
        if (roadGenerator == null) return 0f;

        // Fast path: for YAML tracks t maps linearly to arc distance, so inversion is O(1).
        TrackPath tp = roadGenerator.TrackPath;
        if (tp != null && tp.TotalLength > 0f)
            return Mathf.Clamp01(targetDistance / tp.TotalLength);

        // Handle edge cases
        if (targetDistance < 0f)
        {
            targetDistance = 0f;
        }

        // Special case: distance = 0 means t = 0 (start of path)
        if (targetDistance <= 0.001f)
        {
            return 0f;
        }

        float actualPathLength = ovalPathLength;
        
        // Handle case when targetDistance is very close to or exceeds actual path length
        float epsilon = 0.01f; // 1cm tolerance for path length comparison
        if (targetDistance >= (actualPathLength - epsilon))
        {
            // Very close to end - use direct calculation to avoid binary search issues
            // Try a value slightly before 1.0 to avoid wrap issues
            float testT = 0.999f;
            float distanceAtTestT = GetDistanceAlongPath(0f, testT);
            if (Mathf.Abs(distanceAtTestT - targetDistance) < epsilon)
            {
                return testT;
            }
            // If we're at or past the end, wrap to start (but Mathf.Repeat should prevent this)
            // For safety, clamp to just before 1.0
            return 0.999f;
        }
        
        // Binary search for t
        float low = 0f;
        float high = 1f;
        float tolerance = 0.01f; // 1cm accuracy (relaxed from 1mm for better convergence)
        
        for (int i = 0; i < 30; i++) // Increased to 30 iterations for better accuracy
        {
            float mid = (low + high) * 0.5f;
            float distanceAtMid = GetDistanceAlongPath(0f, mid);
            float error = distanceAtMid - targetDistance;
            
            if (Mathf.Abs(error) < tolerance)
            {
                return mid;
            }
            
            if (error < 0f)  // distanceAtMid < targetDistance
            {
                low = mid;
            }
            else  // distanceAtMid > targetDistance
            {
                high = mid;
            }
        }
        
        // Binary search didn't converge within tolerance - return midpoint and log warning
        float result = (low + high) * 0.5f;
        float finalDistance = GetDistanceAlongPath(0f, result);
        float finalError = Mathf.Abs(finalDistance - targetDistance);
        
        // Only log if error is significant (avoid spam)
        if (finalError > 0.1f && Time.frameCount % 300 == 0)  // Every ~10 seconds
        {
            Debug.LogWarning($"GroundTruthReporter: FindTFromDistance binary search didn't converge. " +
                           $"targetDistance={targetDistance:F2}m, result_t={result:F4}, " +
                           $"actualDistance={finalDistance:F2}m, error={finalError:F2}m");
        }
        
        return result;
    }
    
    /// <summary>
    /// Get distance along path from t0 to t1.
    /// </summary>
    float GetDistanceAlongPath(float t0, float t1)
    {
        if (roadGenerator == null) return 0f;

        // Fast path: for YAML tracks the TrackPath parameter t maps linearly to arc distance
        // (t * TotalLength = arc distance), so the length of arc [t0, t1] is trivially O(1).
        TrackPath tp = roadGenerator.TrackPath;
        if (tp != null && tp.TotalLength > 0f)
            return Mathf.Abs(t1 - t0) * tp.TotalLength;

        // Fallback: 1000-sample numerical integration for the built-in oval shape,
        // where t does NOT map linearly to arc distance.
        const int SAMPLES = 1000;
        float distance = 0f;
        Vector3 prevPoint = roadGenerator.GetOvalCenterPoint(t0);
        for (int i = 1; i <= SAMPLES; i++)
        {
            float t = Mathf.Lerp(t0, t1, (float)i / SAMPLES);
            Vector3 currentPoint = roadGenerator.GetOvalCenterPoint(t);
            distance += Vector3.Distance(prevPoint, currentPoint);
            prevPoint = currentPoint;
        }
        return distance;
    }
    
    /// <summary>
    /// Find the closest point on the oval track to the car's position.
    /// Returns the parameter t (0-1) for that point.
    /// </summary>
    float FindClosestPointOnOval(Vector3 carPosition)
    {
        return FindTOnPath(carPosition, egoStationContinuous);
    }

    float FindTOnPath(Vector3 carPosition, bool continuous)
    {
        if (roadGenerator == null) return 0f;

        // YAML tracks use the exact sample lookup shared with continuous station.
        // Every original sample and the historical first-index tie are retained.
        TrackPath tp = roadGenerator.TrackPath;
        if (tp != null && tp.Points != null && tp.Points.Count > 0 && tp.TotalLength > 0f)
        {
            if (continuous) return tp.ProjectToDistance(carPosition) / tp.TotalLength;
            int bestIdx = tp.FindNearestPointIndex(carPosition);
            return tp.Distances[bestIdx] / tp.TotalLength;
        }

        // Fallback: sample-based search for the built-in oval (no TrackPath).
        float bestT = 0f;
        float bestDistance = float.MaxValue;
        int samples = Mathf.Max(200, Mathf.CeilToInt(ovalPathLength / 2.0f));
        for (int i = 0; i < samples; i++)
        {
            float t = (float)i / samples;
            Vector3 point = roadGenerator.GetOvalCenterPoint(t);
            float distance = Vector3.Distance(carPosition, point);
            if (distance < bestDistance)
            {
                bestDistance = distance;
                bestT = t;
            }
        }
        return bestT;
    }
    
    /// <summary>
    /// Get lane positions from RoadGenerator (dynamic, for oval track).
    /// </summary>
    (float leftX, float rightX) GetLanePositionsFromRoadGenerator(bool useReferencePath = true)
    {
        if (roadGenerator == null || carTransform == null)
        {
            return (0f, 0f);
        }
        
        // CRITICAL FIX: Use time-based reference path instead of car position
        // This creates a "virtual leader" that moves at constant speed, independent of car position
        float t;
        
        // Get car position for coordinate conversion (always needed)
        Vector3 carPos;
        // PERFORMANCE: Use cached Rigidbody
        if (cachedCarRigidbody == null)
        {
            cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
        }
        if (cachedCarRigidbody != null)
        {
            carPos = cachedCarRigidbody.position;  // Use Rigidbody position (more accurate for physics)
        }
        else
        {
            carPos = carTransform.position;  // Fallback to transform position
        }
        
        if (useReferencePath && useTimeBasedReference && useDynamicGroundTruth)
        {
            // Time-based reference: moves at constant speed around oval
            t = GetTimeBasedReferenceT();
        }
        else
        {
            // Car position-based: finds closest point to car (old behavior)
            // Find closest point on oval track
            t = FindClosestPointOnOval(carPos);
        }
        
        // Get road center and direction at that point
        Vector3 roadCenter = roadGenerator.GetOvalCenterPoint(t);
        Vector3 direction = roadGenerator.GetOvalDirection(t);
        Vector3 roadRight = Vector3.Cross(Vector3.up, direction).normalized;
        
        // Compute left and right lane positions in world space — the SELECTED lane's lines (any lane count)
        var (leftLineOffset, rightLineOffset) = GetSelectedLaneLineOffsets();
        Vector3 leftLaneWorld = roadCenter + roadRight * leftLineOffset;
        Vector3 rightLaneWorld = roadCenter + roadRight * rightLineOffset;
        
        // Convert to vehicle coordinates (lateral offset)
        // Vehicle frame: car's forward = +Y, car's right = +X
        // Project world positions onto car's local coordinate system
        Vector3 carForward = carTransform.forward;
        Vector3 carRight = Vector3.Cross(Vector3.up, carForward).normalized;
        
        // Compute lateral offset from car to each lane
        Vector3 toLeftLane = leftLaneWorld - carPos;
        Vector3 toRightLane = rightLaneWorld - carPos;
        
        // Project onto car's right vector (lateral direction)
        float leftXVehicle = Vector3.Dot(toLeftLane, carRight);
        float rightXVehicle = Vector3.Dot(toRightLane, carRight);
        
        return (leftXVehicle, rightXVehicle);
    }
    
    /// <summary>
    /// Get ground truth lane center position in world coordinates.
    /// </summary>
    /// <param name="laneIndex">0 for left lane, 1 for right lane</param>
    /// <returns>Lane center X position in world coordinates</returns>
    public float GetLaneCenterWorld(int laneIndex)
    {
        if (laneIndex == 0)
        {
            // Left lane center = left line + half lane width
            return leftLaneXWorld + (laneWidth / 2.0f);
        }
        else
        {
            // Right lane center = right line - half lane width
            return rightLaneXWorld - (laneWidth / 2.0f);
        }
    }
    
    /// <summary>
    /// Get ground truth lane center position in vehicle coordinates.
    /// </summary>
    /// <param name="laneIndex">0 for left lane, 1 for right lane</param>
    /// <returns>Lane center X position in vehicle coordinates (relative to car)</returns>
    public float GetLaneCenterVehicle(int laneIndex)
    {
        if (carTransform == null)
        {
            return 0f;
        }
        
        float laneCenterWorld = GetLaneCenterWorld(laneIndex);
        float carXWorld = carTransform.position.x;
        
        // Vehicle coordinates: relative to car position
        // For straight road, just subtract car X
        // For curved roads, would need to account for heading
        return laneCenterWorld - carXWorld;
    }
    
    /// <summary>
    /// Get ground truth lane positions at a lookahead distance ahead of the car.
    /// This is used for comparison with perception, which evaluates lanes at a lookahead distance.
    /// 
    /// CRITICAL FIX: Uses STRAIGHT-AHEAD distance (not curved path distance) to match perception.
    /// Perception evaluates at 8m straight ahead in camera view, so ground truth should do the same.
    /// </summary>
    /// <param name="lookaheadDistance">Distance ahead in meters (default 8.0m to match perception)</param>
    /// <returns>Tuple of (left_lane_line_x, right_lane_line_x) in vehicle coordinates at lookahead distance</returns>
    public (float leftX, float rightX) GetLanePositionsAtLookahead(float lookaheadDistance = 8.0f)
    {
        if (roadGenerator == null || carTransform == null)
        {
            // Fallback to car position if road generator not available
            return GetLanePositionsVehicle();
        }
        
        // CRITICAL FIX: Calculate ground truth from CAMERA position (not car center)
        // This matches perception, which evaluates lanes from the camera's perspective
        // Camera LOCAL POSITION (mounting): Logged at Start() - check Unity console for actual values
        // Camera FORWARD DIRECTION: Typically (0, negative, 0) or (0, negative, small) - looking DOWN at road
        // NOTE: forward.z = 0 means camera is looking straight down or mostly down (correct for road camera!)
        Vector3 referencePos;
        Vector3 referenceForward;
        
        if (avCamera != null)
        {
            // Use camera position and forward direction (matches perception)
            referencePos = avCamera.transform.position;
            referenceForward = avCamera.transform.forward;
        }
        else if (useTimeBasedReference && useDynamicGroundTruth)
        {
            // Fallback: Use time-based reference path (virtual leader)
            var (refPos, refDir) = GetCurrentReferencePath();
            referencePos = refPos;
            referenceForward = refDir.normalized;
        }
        else
        {
            // Fallback: Use car's current position and heading (old behavior)
            // PERFORMANCE: Use cached Rigidbody
            if (cachedCarRigidbody == null)
            {
                cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
            }
            if (cachedCarRigidbody != null)
            {
                referencePos = cachedCarRigidbody.position;
            }
            else
            {
                referencePos = carTransform.position;
            }
            referenceForward = carTransform.forward;
        }
        
        // Get car position for coordinate conversion (always needed for vehicle coords)
        Vector3 carPos;
        // PERFORMANCE: Use cached Rigidbody
        if (cachedCarRigidbody == null)
        {
            cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
        }
        if (cachedCarRigidbody != null)
        {
            carPos = cachedCarRigidbody.position;
        }
        else
        {
            carPos = carTransform.position;
        }
        
        // CRITICAL FIX: Calculate point EXACTLY 8m away from camera (not projected point)
        // The issue: When we project 8m straight ahead onto a curved road, the road center
        // at that point might not be exactly 8.0m away (e.g., 7.885m). This causes the visualizer
        // to convert using 8.0m but ground truth was calculated at 7.885m, causing misalignment.
        //
        // Solution: Find the point on the road center line that IS exactly 8.0m away from camera.
        // This ensures ground truth and perception use the same distance (8.0m).
        Vector3 straightAheadPoint = referencePos + referenceForward * lookaheadDistance;
        
        // Find closest point on road to get initial estimate
        float tLookahead = FindClosestPointOnOval(straightAheadPoint);
        Vector3 roadCenterAtClosest = roadGenerator.GetOvalCenterPoint(tLookahead);
        Vector3 directionLookahead = roadGenerator.GetOvalDirection(tLookahead);
        
        // Iteratively find the point on road center that is exactly lookaheadDistance away
        // Use binary search or iterative refinement to find exact distance
        Vector3 roadCenterAtStraightAhead = roadCenterAtClosest;
        float currentDistance = Vector3.Distance(referencePos, roadCenterAtStraightAhead);
        const float distanceTolerance = 0.01f; // 1cm tolerance
        const int maxIterations = 10;
        
        for (int i = 0; i < maxIterations && Mathf.Abs(currentDistance - lookaheadDistance) > distanceTolerance; i++)
        {
            // Calculate how far along the road direction we need to move
            float distanceError = lookaheadDistance - currentDistance;
            
            // Move along road direction to correct distance
            // If too close, move forward; if too far, move backward
            Vector3 correction = directionLookahead * distanceError;
            roadCenterAtStraightAhead = roadCenterAtStraightAhead + correction;
            
            // Recalculate distance
            currentDistance = Vector3.Distance(referencePos, roadCenterAtStraightAhead);
            
            // Update road direction at new position (for next iteration)
            float tNew = FindClosestPointOnOval(roadCenterAtStraightAhead);
            directionLookahead = roadGenerator.GetOvalDirection(tNew);
        }
        
        // Final road direction at the exact 8m point
        float tFinal = FindClosestPointOnOval(roadCenterAtStraightAhead);
        directionLookahead = roadGenerator.GetOvalDirection(tFinal);
        
        // CRITICAL FIX: Use camera's coordinate system for BOTH calculation and conversion!
        // Perception uses camera's coordinate system, so ground truth must match.
        // On curves, roadRightLookahead ≠ camera right, causing width compression.
        // Solution: Calculate lane positions using camera's right vector, not roadRightLookahead.
        Vector3 coordReferencePos = referencePos; // Use camera position (or time-based reference)
        // Use camera's right vector (matches perception's coordinate system)
        // Camera right = Cross(up, camera forward) = Cross(up, referenceForward)
        Vector3 coordReferenceRight = Vector3.Cross(Vector3.up, referenceForward).normalized;
        
        // Calculate lane positions using camera's coordinate system
        // This ensures width is preserved when converting to vehicle coordinates
        var (leftLineOffset, rightLineOffset) = GetSelectedLaneLineOffsets();   // the SELECTED lane's lines, any lane count
        Vector3 leftLaneWorld = roadCenterAtStraightAhead + coordReferenceRight * leftLineOffset;
        Vector3 rightLaneWorld = roadCenterAtStraightAhead + coordReferenceRight * rightLineOffset;
        
        // Convert to vehicle coordinates (lateral offset from camera, not car)
        // CRITICAL FIX: Use camera position for coordinate conversion to match perception
        // Perception evaluates lanes from camera's perspective, so ground truth should too
        // This ensures green lines align with red lines in the visualizer
        // 
        // Since we already calculated lane positions using camera's right vector,
        // the conversion is now just a simple projection (width is preserved)
        Vector3 toLeftLane = leftLaneWorld - coordReferencePos;
        Vector3 toRightLane = rightLaneWorld - coordReferencePos;
        
        // Project onto camera's right vector (lateral direction) - matches perception's coordinate system
        // This gives us vehicle coordinates relative to camera, matching perception
        // Width is preserved because we used camera's right vector for calculation
        float leftXVehicle = Vector3.Dot(toLeftLane, coordReferenceRight);
        float rightXVehicle = Vector3.Dot(toRightLane, coordReferenceRight);
        
        return (leftXVehicle, rightXVehicle);
    }

    /// <summary>
    /// Get ground truth lane center at lookahead distance for a specific lane.
    /// Lane index: 0 = left, 1 = right.
    /// </summary>
    public float GetLaneCenterAtLookahead(float lookaheadDistance = 8.0f, int laneIndex = 1)
    {
        var (leftX, rightX) = GetLanePositionsAtLookahead(lookaheadDistance);
        float laneWidth = rightX - leftX;
        if (laneWidth <= 0.0001f)
        {
            return (leftX + rightX) * 0.5f;
        }

        // If center line is the left lane line, the "right lane" center is the midpoint
        // between centerline and right edge.
        if (useCenterLineAsLeftLane)
        {
            // The line pair is the SELECTED lane's; lane i sits (i − selected) lane widths from its midpoint (any lane count).
            // N = 2, selected 1: i = 0 → midpoint − width = leftX − width/2 (the legacy value), i = 1 → midpoint.
            int i = NormalizeLaneIndex(laneIndex);
            int sel = GetSelectedLaneIndex();
            float mid = (leftX + rightX) * 0.5f;
            if (i == sel) return mid;
            if (i == sel - 1) return leftX - (laneWidth * 0.5f);
            return mid + (i - sel) * laneWidth;
        }

        // Otherwise, left/right are road edges (two lanes).
        float roadCenter = (leftX + rightX) * 0.5f;
        if (laneIndex <= 0)
        {
            return roadCenter - (laneWidth * 0.25f);
        }
        return roadCenter + (laneWidth * 0.25f);
    }

    /// <summary>
    /// Get selected lane center at the car's current position in vehicle coordinates.
    /// Lane index: 0 = left, 1 = right.
    /// </summary>
    public float GetLaneCenterAtCar(int laneIndex = 1)
    {
        var (leftX, rightX) = GetLanePositionsVehicle();
        float laneWidth = rightX - leftX;
        if (laneWidth <= 0.0001f)
        {
            return (leftX + rightX) * 0.5f;
        }

        if (useCenterLineAsLeftLane)
        {
            // The line pair is the SELECTED lane's; lane i sits (i − selected) lane widths from its midpoint (any lane count).
            // N = 2, selected 1: i = 0 → midpoint − width = leftX − width/2 (the legacy value), i = 1 → midpoint.
            int i = NormalizeLaneIndex(laneIndex);
            int sel = GetSelectedLaneIndex();
            float mid = (leftX + rightX) * 0.5f;
            if (i == sel) return mid;
            if (i == sel - 1) return leftX - (laneWidth * 0.5f);
            return mid + (i - sel) * laneWidth;
        }

        float roadCenter = (leftX + rightX) * 0.5f;
        if (laneIndex <= 0)
        {
            return roadCenter - (laneWidth * 0.25f);
        }
        return roadCenter + (laneWidth * 0.25f);
    }
    
    /// <summary>
    /// Get debug information about road center positions for diagnosing offset issues.
    /// Returns road center at car's location and at lookahead distance.
    /// </summary>
    public (Vector3 roadCenterAtCar, Vector3 roadCenterAtLookahead, float lookaheadT, float carT) GetRoadCenterDebugInfo(float lookaheadDistance = 8.0f)
    {
        if (roadGenerator == null || carTransform == null)
        {
            return (Vector3.zero, Vector3.zero, 0.0f, 0.0f);
        }
        
        // Get car position
        Vector3 carPos;
        // PERFORMANCE: Use cached Rigidbody
        if (cachedCarRigidbody == null)
        {
            cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
        }
        if (cachedCarRigidbody != null)
        {
            carPos = cachedCarRigidbody.position;
        }
        else
        {
            carPos = carTransform.position;
        }
        
        // Get road center at car's location
        float tCar = FindClosestPointOnOval(carPos);
        Vector3 roadCenterAtCar = roadGenerator.GetOvalCenterPoint(tCar);
        
        // Get road center at lookahead (same calculation as GetLanePositionsAtLookahead)
        Vector3 referencePos;
        Vector3 referenceForward;
        
        if (avCamera != null)
        {
            referencePos = avCamera.transform.position;
            referenceForward = avCamera.transform.forward;
        }
        else if (useTimeBasedReference && useDynamicGroundTruth)
        {
            var (refPos, refDir) = GetCurrentReferencePath();
            referencePos = refPos;
            referenceForward = refDir.normalized;
        }
        else
        {
            referencePos = carPos;
            referenceForward = carTransform.forward;
        }
        
        Vector3 straightAheadPoint = referencePos + referenceForward * lookaheadDistance;
        float tLookahead = FindClosestPointOnOval(straightAheadPoint);
        Vector3 roadCenterAtClosest = roadGenerator.GetOvalCenterPoint(tLookahead);
        Vector3 directionLookahead = roadGenerator.GetOvalDirection(tLookahead);
        Vector3 toStraightAhead = straightAheadPoint - roadCenterAtClosest;
        float projectionDistance = Vector3.Dot(toStraightAhead, directionLookahead);
        Vector3 roadCenterAtLookahead = roadCenterAtClosest + directionLookahead * projectionDistance;
        
        return (roadCenterAtCar, roadCenterAtLookahead, tLookahead, tCar);
    }

    /// <summary>
    /// Sample lane-center trajectory ahead of the car and return vehicle-frame points.
    /// Returns flattened [x0, y0, x1, y1, ...] where x=right(+), y=forward(+).
    /// </summary>
    public float[] GetOracleTrajectorySamplesVehicle(float horizonMeters = 50.0f, float pointSpacingMeters = 1.0f)
    {
        if (roadGenerator == null || carTransform == null)
        {
            return new float[0];
        }

        float spacing = Mathf.Max(0.1f, pointSpacingMeters);
        float horizon = Mathf.Max(0.5f, horizonMeters);
        int pointCount = Mathf.Max(2, Mathf.FloorToInt(horizon / spacing) + 1);

        Vector3 carPos;
        if (cachedCarRigidbody == null)
        {
            cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
        }
        if (cachedCarRigidbody != null)
        {
            carPos = cachedCarRigidbody.position;
        }
        else
        {
            carPos = carTransform.position;
        }

        Vector3 carForward = carTransform.forward.normalized;
        Vector3 carRight = carTransform.right.normalized;
        float carT = FindClosestPointOnOval(carPos);
        float pathLength = Mathf.Max(0.01f, roadGenerator.GetPathLength());

        float[] samples = new float[pointCount * 2];
        for (int i = 0; i < pointCount; i++)
        {
            if (i == 0)
            {
                samples[0] = 0.0f;
                samples[1] = 0.0f;
                continue;
            }
            float distanceAhead = i * spacing;
            float t = Mathf.Repeat(carT + (distanceAhead / pathLength), 1.0f);
            Vector3 roadCenter = roadGenerator.GetOvalCenterPoint(t);
            Vector3 roadDirection = roadGenerator.GetOvalDirection(t);
            if (roadDirection.sqrMagnitude < 0.01f)
            {
                roadDirection = carForward;
            }
            // Oracle should follow selected lane center (right lane by default), not road centerline.
            Vector3 laneCenterPoint = GetLaneCenterPosition(
                roadCenter,
                roadDirection.normalized,
                roadGenerator.roadWidth,
                currentLane,
                GetLaneCount()
            );
            Vector3 toLaneCenter = laneCenterPoint - carPos;

            samples[2 * i] = Vector3.Dot(toLaneCenter, carRight);
            // Keep oracle horizon monotonic for stable comparison/visualization.
            samples[2 * i + 1] = distanceAhead;
        }

        return samples;
    }

    /// <summary>
    /// Sample lane-center trajectory ahead of the car and return world-frame points.
    /// Returns flattened [x0,y0,z0,x1,y1,z1,...].
    /// </summary>
    public float[] GetOracleTrajectorySamplesWorld(float horizonMeters = 50.0f, float pointSpacingMeters = 1.0f)
    {
        if (roadGenerator == null || carTransform == null)
        {
            return new float[0];
        }

        float spacing = Mathf.Max(0.1f, pointSpacingMeters);
        float horizon = Mathf.Max(0.5f, horizonMeters);
        int pointCount = Mathf.Max(2, Mathf.FloorToInt(horizon / spacing) + 1);

        Vector3 carPos;
        if (cachedCarRigidbody == null)
        {
            cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
        }
        if (cachedCarRigidbody != null)
        {
            carPos = cachedCarRigidbody.position;
        }
        else
        {
            carPos = carTransform.position;
        }

        Vector3 carForward = carTransform.forward.normalized;
        float carT = FindClosestPointOnOval(carPos);
        float pathLength = Mathf.Max(0.01f, roadGenerator.GetPathLength());

        float[] samples = new float[pointCount * 3];
        for (int i = 0; i < pointCount; i++)
        {
            float distanceAhead = i * spacing;
            float t = Mathf.Repeat(carT + (distanceAhead / pathLength), 1.0f);
            Vector3 roadCenter = roadGenerator.GetOvalCenterPoint(t);
            Vector3 roadDirection = roadGenerator.GetOvalDirection(t);
            if (roadDirection.sqrMagnitude < 0.01f)
            {
                roadDirection = carForward;
            }
            Vector3 laneCenterPoint = GetLaneCenterPosition(
                roadCenter,
                roadDirection.normalized,
                roadGenerator.roadWidth,
                currentLane,
                GetLaneCount()
            );
            samples[3 * i] = laneCenterPoint.x;
            samples[3 * i + 1] = laneCenterPoint.y;
            samples[3 * i + 2] = laneCenterPoint.z;
        }

        return samples;
    }

    /// <summary>
    /// Sample the right lane line (painted right edge) ahead of the car.
    /// Returns:
    /// - true vehicle-frame samples [x0,y0,x1,y1,...] where y is the real forward projection
    /// - monotonic samples [x0,y0,x1,y1,...] where y is forced to distanceAhead
    /// - corresponding world points
    /// x=right(+), y=forward(+)
    /// </summary>
    public float[] GetRightLaneLineFiducialsVehicle(
        float horizonMeters,
        float pointSpacingMeters,
        out float[] monotonicSamples,
        out Vector3[] worldPoints
    )
    {
        monotonicSamples = new float[0];
        worldPoints = new Vector3[0];
        if (roadGenerator == null || carTransform == null)
        {
            return new float[0];
        }

        float spacing = Mathf.Max(0.1f, pointSpacingMeters);
        float horizon = Mathf.Max(0.5f, horizonMeters);
        int pointCount = Mathf.Max(2, Mathf.FloorToInt(horizon / spacing) + 1);

        Vector3 carPos;
        if (cachedCarRigidbody == null)
        {
            cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
        }
        if (cachedCarRigidbody != null)
        {
            carPos = cachedCarRigidbody.position;
        }
        else
        {
            carPos = carTransform.position;
        }

        Vector3 carForward = carTransform.forward.normalized;
        Vector3 carRight = carTransform.right.normalized;
        float carT = FindClosestPointOnOval(carPos);
        float pathLength = Mathf.Max(0.01f, roadGenerator.GetPathLength());
        float halfWidth = roadGenerator.roadWidth * 0.5f;

        float[] samples = new float[pointCount * 2];
        monotonicSamples = new float[pointCount * 2];
        worldPoints = new Vector3[pointCount];

        for (int i = 0; i < pointCount; i++)
        {
            float distanceAhead = i * spacing;
            float t = Mathf.Repeat(carT + (distanceAhead / pathLength), 1.0f);
            Vector3 roadCenter = roadGenerator.GetOvalCenterPoint(t);
            Vector3 roadDirection = roadGenerator.GetOvalDirection(t);
            if (roadDirection.sqrMagnitude < 0.01f)
            {
                roadDirection = carForward;
            }
            Vector3 roadRight = Vector3.Cross(Vector3.up, roadDirection.normalized);
            if (roadRight.sqrMagnitude < 0.01f)
            {
                roadRight = carRight;
            }
            roadRight.Normalize();

            // Right painted lane line = right road edge.
            Vector3 rightLaneLinePoint = roadCenter + roadRight * halfWidth;
            worldPoints[i] = rightLaneLinePoint;

            Vector3 toLaneLine = rightLaneLinePoint - carPos;
            samples[2 * i] = Vector3.Dot(toLaneLine, carRight);
            // True vehicle-frame forward projection (used for reprojection diagnostics).
            samples[2 * i + 1] = Vector3.Dot(toLaneLine, carForward);
            // Monotonic forward distance (kept for distance-indexed diagnostics).
            monotonicSamples[2 * i] = samples[2 * i];
            monotonicSamples[2 * i + 1] = distanceAhead;
        }

        return samples;
    }

    /// <summary>
    /// Get road-frame metrics at the car's current position.
    /// Returns road heading, car heading, heading delta, and lateral offset from road center.
    /// </summary>
    public (float roadHeadingDeg, float carHeadingDeg, float headingDeltaDeg, float roadLateralOffset)
        GetRoadFrameMetrics()
    {
        if (roadGenerator == null || carTransform == null)
        {
            return (0.0f, 0.0f, 0.0f, 0.0f);
        }

        // Get car position
        Vector3 carPos;
        if (cachedCarRigidbody == null)
        {
            cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
        }
        if (cachedCarRigidbody != null)
        {
            carPos = cachedCarRigidbody.position;
        }
        else
        {
            carPos = carTransform.position;
        }

        float tCar = FindClosestPointOnOval(carPos);
        Vector3 roadCenterAtCar = roadGenerator.GetOvalCenterPoint(tCar);
        Vector3 roadDirection = roadGenerator.GetOvalDirection(tCar).normalized;
        if (roadHeadingCenteredTangent)
        {
            float pathLen = roadGenerator.GetPathLength();
            if (pathLen > 1.0f)
            {
                float sCar = tCar * pathLen;
                float h = CentredTangentHalfWindowM(pathLen);
                if (egoStationContinuous)
                {
                    Vector3 tangent = CentredTangentAtDistance(sCar, h);
                    if (tangent.sqrMagnitude > 0.5f) roadDirection = tangent;
                }
                else
                {
                    Vector3 centred = roadGenerator.GetCenterPointAtDistance(sCar + h) - roadGenerator.GetCenterPointAtDistance(sCar - h);
                    centred.y = 0.0f;
                    if (centred.sqrMagnitude > 1e-6f) roadDirection = centred.normalized;
                }
            }
        }
        lastEgoStationM = tCar * roadGenerator.GetPathLength();
        Vector3 roadRight = Vector3.Cross(Vector3.up, roadDirection).normalized;

        // Positive = car is to the right of road center in road frame.
        float roadLateralOffset = Vector3.Dot(carPos - roadCenterAtCar, roadRight);

        Vector3 carForward = carTransform.forward.normalized;
        float roadHeadingDeg = Mathf.Atan2(roadDirection.x, roadDirection.z) * Mathf.Rad2Deg;
        if (roadHeadingDeg < 0.0f) roadHeadingDeg += 360.0f;
        float carHeadingDeg = Mathf.Atan2(carForward.x, carForward.z) * Mathf.Rad2Deg;
        if (carHeadingDeg < 0.0f) carHeadingDeg += 360.0f;

        // Signed difference in degrees (-180..180), positive = car heading to the right of road heading.
        float headingDeltaDeg = Mathf.DeltaAngle(roadHeadingDeg, carHeadingDeg);

        // Course heading from the rigidbody's planar velocity; the body heading when (nearly) stationary.
        float courseHeadingDeg = carHeadingDeg;
        if (cachedCarRigidbody != null)
        {
            Vector3 vel = cachedCarRigidbody.velocity;
            vel.y = 0.0f;
            if (vel.sqrMagnitude > 0.25f)
            {
                courseHeadingDeg = Mathf.Atan2(vel.x, vel.z) * Mathf.Rad2Deg;
                if (courseHeadingDeg < 0.0f) courseHeadingDeg += 360.0f;
            }
        }
        lastCourseDeltaDeg = Mathf.DeltaAngle(roadHeadingDeg, courseHeadingDeg);
        lastBodySlipDeg = Mathf.DeltaAngle(courseHeadingDeg, carHeadingDeg);

        return (roadHeadingDeg, carHeadingDeg, headingDeltaDeg, roadLateralOffset);
    }

    public bool TryGetRoadFrameMetricsAtWorldPosition(
        Vector3 worldPos,
        Vector3 objectForward,
        out float roadHeadingDeg,
        out float objectHeadingDeg,
        out float headingDeltaDeg,
        out float roadLateralOffset,
        out float arcDistanceM
    )
    {
        roadHeadingDeg = 0.0f;
        objectHeadingDeg = 0.0f;
        headingDeltaDeg = 0.0f;
        roadLateralOffset = 0.0f;
        arcDistanceM = 0.0f;

        if (roadGenerator == null)
        {
            return false;
        }

        float tObject = FindTOnPath(worldPos, trafficStationContinuous);
        Vector3 roadCenterAtObject = roadGenerator.GetOvalCenterPoint(tObject);
        Vector3 roadDirection = roadGenerator.GetOvalDirection(tObject).normalized;
        if (roadDirection.sqrMagnitude < 1e-6f)
        {
            return false;
        }
        Vector3 roadRight = Vector3.Cross(Vector3.up, roadDirection).normalized;

        roadLateralOffset = Vector3.Dot(worldPos - roadCenterAtObject, roadRight);
        roadHeadingDeg = HeadingDegFromDirection(roadDirection);
        objectHeadingDeg = HeadingDegFromDirection(objectForward);
        headingDeltaDeg = Mathf.DeltaAngle(roadHeadingDeg, objectHeadingDeg);
        arcDistanceM = GetDistanceAlongPath(0f, tObject);
        return true;
    }

    public float GetRoadWidthMeters()
    {
        if (roadGenerator != null)
        {
            return roadGenerator.roadWidth;
        }
        return laneWidth;
    }

    /// <summary>
    /// The SELECTED lane's left/right line offsets from the road centre (+right), for any lane count
    /// (T-CAP-MULTILANE-HIGHWAY Phase 1, 2026-11-11). Legacy two-lane: the centre line (0) and the right edge (+roadWidth/2);
    /// the general form centre(selected) ∓ laneWidth/2 evaluates to exactly those two floats for N = 2, lane 1.
    /// </summary>
    public (float leftOffset, float rightOffset) GetSelectedLaneLineOffsets()
    {
        float halfRoad = roadGenerator != null ? roadGenerator.roadWidth * 0.5f : 0f;
        if (!useCenterLineAsLeftLane)
        {
            return (-halfRoad, halfRoad);   // legacy single-lane-pair road: the two edges
        }
        float c = GetLaneCenterOffsetForLane(currentLane);
        float halfLane = GetLaneWidthMeters() * 0.5f;
        return (c - halfLane, c + halfLane);
    }

    public float GetLaneCenterOffsetForLane(int laneIndex)
    {
        float roadWidth = GetRoadWidthMeters();
        if (roadWidth <= 0.0f)
        {
            return 0.0f;
        }
        // (i − (N−1)/2)·laneWidth, +right. N = 2: ±roadWidth/4 — numerically the legacy two-valued form.
        int n = GetLaneCount();
        float lw = roadWidth / n;
        int i = Mathf.Clamp(laneIndex, 0, n - 1);
        return (i - (n - 1) * 0.5f) * lw;
    }

    public float GetCurrentLaneCenterOffsetMeters()
    {
        return GetLaneCenterOffsetForLane(currentLane);
    }

    /// <summary>
    /// Get closest-point road tangent direction at the car position.
    /// Returns false if dynamic ground-truth references are unavailable.
    /// </summary>
    public bool TryGetClosestRoadDirectionAtCar(out Vector3 roadDirection)
    {
        roadDirection = Vector3.zero;
        if (roadGenerator == null || carTransform == null)
        {
            return false;
        }

        Vector3 carPos;
        if (cachedCarRigidbody == null)
        {
            cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
        }
        if (cachedCarRigidbody != null)
        {
            carPos = cachedCarRigidbody.position;
        }
        else
        {
            carPos = carTransform.position;
        }

        float tCar = FindClosestPointOnOval(carPos);
        Vector3 direction = roadGenerator.GetOvalDirection(tCar);
        if (direction.sqrMagnitude < 0.01f)
        {
            return false;
        }

        roadDirection = direction.normalized;
        return true;
    }

    /// <summary>
    /// Get reference-path tangent direction at the current GT reference progress.
    /// This is stable for GT playback because it follows the same parametric path as reference position.
    /// </summary>
    public bool TryGetReferencePathDirection(out Vector3 roadDirection)
    {
        roadDirection = Vector3.zero;
        if (roadGenerator == null)
        {
            return false;
        }

        var (_, direction) = GetCurrentReferencePath();
        if (direction.sqrMagnitude < 0.01f)
        {
            return false;
        }

        roadDirection = direction.normalized;
        return true;
    }

    /// <summary>
    /// Get ground truth lane positions (left and right) in vehicle coordinates.
    /// Uses dynamic calculation from RoadGenerator if available, otherwise uses static positions.
    /// NOTE: This returns lane lines at the car's current position (0m ahead).
    /// For comparison with perception (which evaluates at 8m ahead), use GetLanePositionsAtLookahead().
    /// </summary>
    /// <returns>Tuple of (left_lane_line_x, right_lane_line_x) in vehicle coordinates</returns>
    public (float leftX, float rightX) GetLanePositionsVehicle()
    {
        // Safety check: component must be enabled
        if (!enabled)
        {
            Debug.LogWarning("GroundTruthReporter.GetLanePositionsVehicle: Component is disabled!");
            return (0f, 0f);
        }
        
        // Ensure carTransform is set (in case Start() hasn't run yet)
        if (carTransform == null)
        {
            if (transform.name.Contains("Car") || GetComponent<CarController>() != null)
            {
                carTransform = transform;
                Debug.Log($"GroundTruthReporter: Using attached transform '{transform.name}'");
            }
            else
            {
                // Try multiple ways to find the car
                GameObject car = GameObject.Find("CarPrefab");
                if (car == null)
                {
                    car = GameObject.Find("Car");
                }
                if (car == null)
                {
                    // Try finding by component
                    CarController carController = FindObjectOfType<CarController>();
                    if (carController != null)
                    {
                        car = carController.gameObject;
                    }
                }
                
                if (car != null)
                {
                    carTransform = car.transform;
                    Debug.Log($"GroundTruthReporter: Found car '{car.name}' at position {carTransform.position}");
                }
                else
                {
                    Debug.LogError("GroundTruthReporter: Could not find car! Returning (0,0). " +
                                 $"Transform name: '{transform.name}', " +
                                 $"Has CarController: {GetComponent<CarController>() != null}");
                    return (0f, 0f);
                }
            }
        }
        
        // Use dynamic ground truth from RoadGenerator if available
        if (useDynamicGroundTruth && roadGenerator != null)
        {
            // CRITICAL: Ensure carTransform is valid and position is updating
            if (carTransform == null)
            {
                Debug.LogError("GroundTruthReporter: carTransform is null in GetLanePositionsVehicle!");
                return (0f, 0f);
            }
            
            // Debug: Check if car position is updating (every 30 frames)
            if (Time.frameCount % 30 == 0)
            {
                Debug.Log($"GroundTruthReporter [DEBUG]: Car position={carTransform.position}, " +
                         $"Car forward={carTransform.forward}, " +
                         $"Car right={Vector3.Cross(Vector3.up, carTransform.forward).normalized}");
            }
            
            // Vehicle coordinates should reflect the car's actual current pose, not the
            // time-based reference path used for lookahead/debug geometry.
            var (leftX, rightX) = GetLanePositionsFromRoadGenerator(false);
            
            // Debug log every 30 frames
            if (Time.frameCount % 30 == 0)
            {
                // Get car position for debug
                Vector3 carPosDebug;
                // PERFORMANCE: Use cached Rigidbody
                if (cachedCarRigidbody == null)
                {
                    cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
                }
                if (cachedCarRigidbody != null)
                {
                    carPosDebug = cachedCarRigidbody.position;
                }
                else
                {
                    carPosDebug = carTransform.position;
                }
                
                float tDebug;
                if (useTimeBasedReference && useDynamicGroundTruth)
                {
                    tDebug = GetTimeBasedReferenceT();
                }
                else
                {
                    tDebug = FindClosestPointOnOval(carPosDebug);
                }
                
                Vector3 roadCenter = roadGenerator.GetOvalCenterPoint(tDebug);
                Vector3 direction = roadGenerator.GetOvalDirection(tDebug);
                Vector3 roadRight = Vector3.Cross(Vector3.up, direction).normalized;
                float halfWidth = roadGenerator.roadWidth * 0.5f;
                Vector3 leftLaneWorld = roadCenter - roadRight * halfWidth;
                Vector3 rightLaneWorld = roadCenter + roadRight * halfWidth;
                
                // Show coordinate conversion
                Vector3 carForward = carTransform.forward;
                Vector3 carRight = Vector3.Cross(Vector3.up, carForward).normalized;
                Vector3 toLeftLane = leftLaneWorld - carPosDebug;
                Vector3 toRightLane = rightLaneWorld - carPosDebug;
                float leftXVehicleDebug = Vector3.Dot(toLeftLane, carRight);
                float rightXVehicleDebug = Vector3.Dot(toRightLane, carRight);
                
                Debug.Log($"GroundTruthReporter [DYNAMIC]: Car position={carPosDebug}, " +
                         $"Reference t={tDebug:F3}, Road center={roadCenter}, " +
                         $"Left lane world={leftLaneWorld}, Right lane world={rightLaneWorld}, " +
                         $"Left lane vehicle={leftXVehicleDebug:F3}m, Right lane vehicle={rightXVehicleDebug:F3}m, " +
                         $"Lane width={rightXVehicleDebug - leftXVehicleDebug:F3}m, " +
                         $"Center vehicle={(leftXVehicleDebug + rightXVehicleDebug)/2.0f:F3}m");
            }
            
            return (leftX, rightX);
        }
        else
        {
            // Use static ground truth (straight road)
            float carXWorld = carTransform.position.x;
            float leftXVehicle = leftLaneXWorld - carXWorld;
            float rightXVehicle = rightLaneXWorld - carXWorld;
            
            // Debug log every 30 frames
            if (Time.frameCount % 30 == 0)
            {
                Debug.Log($"GroundTruthReporter [STATIC]: Car X={carXWorld:F3}m, " +
                         $"Left lane={leftXVehicle:F3}m, Right lane={rightXVehicle:F3}m, " +
                         $"Lane width={rightXVehicle - leftXVehicle:F3}m");
            }
            
            return (leftXVehicle, rightXVehicle);
        }
    }
    
    /// <summary>
    /// Get ground truth lane center for current lane in vehicle coordinates.
    /// For single-lane roads (no center line), returns the road center.
    /// </summary>
    /// <returns>Lane center X position in vehicle coordinates</returns>
    public float GetCurrentLaneCenterVehicle()
    {
        return GetLaneCenterAtCar(currentLane);
    }
    
    /// <summary>
    /// Get desired heading from path at lookahead distance.
    /// Returns the heading the car should have to follow the path.
    /// </summary>
    /// <param name="lookaheadDistance">Distance ahead to look (meters)</param>
    /// <returns>Desired heading in degrees (0-360), or current car heading if path not available</returns>
    public float GetDesiredHeading(float lookaheadDistance = 5.0f)
    {
        if (carTransform == null)
        {
            return 0f;
        }
        
        // Use dynamic ground truth from RoadGenerator if available
        if (useDynamicGroundTruth && roadGenerator != null)
        {
            // Use time-based reference or car position
            float t;
            if (useTimeBasedReference)
            {
                t = GetTimeBasedReferenceT();
            }
            else
            {
                // Use Rigidbody position if available (more accurate for physics-based movement)
                Vector3 carPos;
                // PERFORMANCE: Use cached Rigidbody
                if (cachedCarRigidbody == null)
                {
                    cachedCarRigidbody = carTransform.GetComponent<Rigidbody>();
                }
                if (cachedCarRigidbody != null)
                {
                    carPos = cachedCarRigidbody.position;
                }
                else
                {
                    carPos = carTransform.position;
                }
                
                // Find closest point on path
                t = FindClosestPointOnOval(carPos);
            }
            
            // Get direction at that point (this is the path tangent)
            Vector3 direction = roadGenerator.GetOvalDirection(t);
            
            // Convert direction vector to heading angle
            // Unity: forward is +Z, right is +X
            // Heading: 0° = +Z (north), 90° = +X (east)
            float heading = Mathf.Atan2(direction.x, direction.z) * Mathf.Rad2Deg;
            
            // Normalize to 0-360
            if (heading < 0) heading += 360f;
            
            return heading;
        }
        else
        {
            // Static road: heading is constant (assume straight road, heading = 0° or car's current heading)
            // For straight road, desired heading is forward (0° in Unity)
            return 0f;
        }
    }

    /// <summary>
    /// Get speed limit at a reference t (0 to 1). Returns 0 if not set.
    /// </summary>
    public float GetSpeedLimitAtT(float t)
    {
        if (roadGenerator == null)
        {
            return 0f;
        }
        return roadGenerator.GetSpeedLimitAtT(t);
    }

    /// <summary>
    /// Get total path length in meters (0 if unavailable).
    /// </summary>
    public float GetPathLength()
    {
        if (roadGenerator == null)
        {
            return 0f;
        }
        return roadGenerator.GetPathLength();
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

    public float GetDefaultSpeedLimit()
    {
        if (roadGenerator == null)
        {
            return 0f;
        }
        return roadGenerator.GetDefaultSpeedLimit();
    }

    /// <summary>
    /// Get road grade at a reference t (0 to 1). Returns 0 if not set.
    /// </summary>
    public float GetGradeAtT(float t)
    {
        if (roadGenerator == null)
        {
            return 0f;
        }
        return roadGenerator.GetGradeAtT(t);
    }
    
    /// <summary>
    /// Get path curvature at current position (for anticipatory steering).
    /// </summary>
    /// <returns>Curvature in 1/meters (positive = left turn, negative = right turn, 0 = straight)</returns>
    public float GetPathCurvature()
    {
        if (!useDynamicGroundTruth || roadGenerator == null || carTransform == null)
        {
            return 0f; // Straight road
        }

        // Find closest point on path
        Vector3 carPos = carTransform.position;
        float t = FindClosestPointOnOval(carPos);

        // Use direction-based curvature for polyline tracks to avoid underestimation.
        // curvature ≈ (heading change) / (arc length).
        float pathLength = Mathf.Max(0.01f, roadGenerator.GetPathLength());
        float sampleDistance = 1.5f; // meters along path for curvature estimate (must not equal sample_spacing to avoid chord aliasing)
        float dt = sampleDistance / pathLength;
        float tPrev = Mathf.Repeat(t - dt, 1f);
        float tNext = Mathf.Repeat(t + dt, 1f);

        Vector3 dirPrev = roadGenerator.GetOvalDirection(tPrev).normalized;
        Vector3 dirNext = roadGenerator.GetOvalDirection(tNext).normalized;
        if (egoStationContinuous && pathCurvatureHorizontalProjection && roadGenerator.TrackPath != null)
        {
            float h = CentredTangentHalfWindowM(pathLength);
            float sCar = t * pathLength;
            dirPrev = CentredTangentAtDistance(sCar - sampleDistance, h);
            dirNext = CentredTangentAtDistance(sCar + sampleDistance, h);
        }
        if (dirPrev.sqrMagnitude < 1e-6f || dirNext.sqrMagnitude < 1e-6f)
        {
            return 0f;
        }
        if (pathCurvatureHorizontalProjection)
        {
            // Plan-view curvature: project both directions onto the ground plane (XZ) before measuring the heading change, so a grade
            // ramp contributes nothing. SignedAngle about +Y, negated, is the same +left convention as the legacy sign below.
            dirPrev.y = 0f;
            dirNext.y = 0f;
            if (dirPrev.sqrMagnitude < 1e-6f || dirNext.sqrMagnitude < 1e-6f)
            {
                return 0f;
            }
            dirPrev.Normalize();
            dirNext.Normalize();
            float planarDeltaRad = -Vector3.SignedAngle(dirPrev, dirNext, Vector3.up) * Mathf.Deg2Rad;
            return planarDeltaRad / Mathf.Max(1e-4f, sampleDistance * 2f);
        }

        // Signed heading change in the ground plane. The ground plane is XZ with world +Y up (every other
        // frame computation here uses Vector3.Cross(Vector3.up, dir) and Atan2(x, z)); the previous
        // Vector3.forward axis made Dot(cross, axis) ~ 0 and Mathf.Sign(0) = +1, so the curvature was
        // UNSIGNED on every recording before 2026-10-17 (T-LATERAL-DUAL-CURVATURE-SIGN). Convention after the
        // fix: +left (matches the map profile's direction_sign), verified on sweeping (left) / mixed (right).
        Vector3 cross = Vector3.Cross(dirPrev, dirNext);
        float sign = 0f;
        float crossUp = Vector3.Dot(cross, Vector3.up);
        if (cross.sqrMagnitude > 1e-12f && Mathf.Abs(crossUp) > 1e-9f)
        {
            // 2026-11-13: a bend in a vertical plane (grade change) has crossUp ≈ 0 — legacy Mathf.Sign(0) = +1 made it a right-hander; now 0.
            sign = -Mathf.Sign(crossUp);
        }
        float headingDeltaRad = Vector3.Angle(dirPrev, dirNext) * Mathf.Deg2Rad * sign;
        float arcLength = Mathf.Max(1e-4f, sampleDistance * 2f);
        return headingDeltaRad / arcLength;
    }
    
    void OnDrawGizmos()
    {
        // Ensure carTransform is set for visualization
        if (carTransform == null)
        {
            if (transform.name.Contains("Car") || GetComponent<CarController>() != null)
            {
                carTransform = transform;
            }
            else
            {
                GameObject car = GameObject.Find("CarPrefab");
                if (car != null)
                {
                    carTransform = car.transform;
                }
                else
                {
                    return; // Can't visualize without car position
                }
            }
        }
        
        // FIXED: Draw ground truth based on mode (dynamic or static)
        if (useDynamicGroundTruth && roadGenerator != null)
        {
            // Dynamic mode: Draw lane centers from RoadGenerator
            Vector3 carPos = carTransform.position;
            float t = FindClosestPointOnOval(carPos);
            Vector3 roadCenter = roadGenerator.GetOvalCenterPoint(t);
            Vector3 direction = roadGenerator.GetOvalDirection(t);
            Vector3 roadRight = Vector3.Cross(Vector3.up, direction).normalized;
            
            float halfWidth = roadGenerator.roadWidth * 0.5f;
            Vector3 leftLaneWorld = roadCenter - roadRight * halfWidth;
            Vector3 rightLaneWorld = roadCenter + roadRight * halfWidth;
            
            // Draw left lane center (blue)
            Gizmos.color = Color.blue;
            Gizmos.DrawLine(leftLaneWorld + direction * 5f, leftLaneWorld - direction * 5f);
            
            // Draw right lane center (green) - this is the green line you see
            Gizmos.color = Color.green;
            Gizmos.DrawLine(rightLaneWorld + direction * 5f, rightLaneWorld - direction * 5f);
            
            // Draw road center (yellow) for reference
            Gizmos.color = Color.yellow;
            Gizmos.DrawLine(roadCenter + direction * 5f, roadCenter - direction * 5f);
        }
        else
        {
            // Static mode: Draw fixed positions (straight road)
            float leftCenterWorld = GetLaneCenterWorld(0);
            Vector3 leftCenterPos = new Vector3(leftCenterWorld, 0.1f, carTransform.position.z);
            Gizmos.color = Color.blue;
            Gizmos.DrawLine(leftCenterPos + Vector3.forward * 5f, leftCenterPos - Vector3.forward * 5f);
            
            float rightCenterWorld = GetLaneCenterWorld(1);
            Vector3 rightCenterPos = new Vector3(rightCenterWorld, 0.1f, carTransform.position.z);
            Gizmos.color = Color.green;
            Gizmos.DrawLine(rightCenterPos + Vector3.forward * 5f, rightCenterPos - Vector3.forward * 5f);
        }
    }
}
