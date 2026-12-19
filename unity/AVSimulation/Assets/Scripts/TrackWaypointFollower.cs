using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Kinematic waypoint follower used by the lead vehicle.
///
/// Movement model: pure kinematic (no WheelCollider / physics).
/// Each FixedUpdate the object is translated along the track centerline
/// at the speed returned by SpeedProfiler, wrapping at track end if loop=true.
///
/// The transform is placed above the track surface (Y = waypoint.y + rideHeightOffsetM)
/// to match the ego car's suspension-lifted ride height. Grade changes are
/// handled correctly — no separate grade FF needed.
///
/// Lane offset: laneOffsetM shifts the vehicle perpendicular to the road
/// tangent at each frame. Positive = right-hand side of travel direction
/// (Vector3.Cross(Vector3.up, forward)). Set to roadWidth/4 for right-lane.
///
/// Movement gate: isMovementEnabled must be true before the follower advances.
/// AVBridge sets this to true when the first Python control command arrives,
/// so the lead vehicle starts at the same moment as the ego car.
/// </summary>
[RequireComponent(typeof(SpeedProfiler))]
public class TrackWaypointFollower : MonoBehaviour
{
    // ── Configuration ─────────────────────────────────────────────────────────
    [Tooltip("Waypoints sampled from the track centerline (world coords).")]
    public List<Vector3> waypoints = new List<Vector3>();
    public bool loop = true;

    [Tooltip("Lateral offset from centerline (m). Positive = right lane. " +
             "Use roadWidth/4 for the right lane of a 2-lane road.")]
    public float laneOffsetM = 0.0f;
    public int laneIndex = -1;   // lane index of this actor (Phase 1); −1 = authored by metre offset only

    [Tooltip("Vertical offset above track surface (m). Match this to the ego car's " +
             "effective ride height so the camera perspective is consistent between GT and AV runs. " +
             "AV car: WheelCollider suspension 0.35m at 15% compression ≈ 0.30m lift.")]
    public float rideHeightOffsetM = 0.30f;

    [Tooltip("Travel direction along the sampled path: +1 = same direction, -1 = opposite direction.")]
    public int travelDirectionSign = 1;

    [Tooltip("When false the follower does not advance. Set to true by AVBridge " +
             "when the first Python control command is received so the lead vehicle " +
             "starts at the same time as the ego car.")]
    public bool isMovementEnabled = false;

    // ── Runtime ───────────────────────────────────────────────────────────────
    private SpeedProfiler _profiler;
    private int    _waypointIndex  = 0;
    private float  _segmentProgress = 0.0f;  // fraction [0,1] between current and next wp
    private List<float> _cumulativeDistances = new List<float>();
    private float _totalPathLength = 0.0f;

    /// <summary>Current arc-distance from the start waypoint (m).</summary>
    public float ArcDistance { get; private set; } = 0.0f;

    /// <summary>Current speed (m/s) as returned by SpeedProfiler.</summary>
    public float CurrentSpeed { get; private set; } = 0.0f;

    /// <summary>Current velocity vector (world space, m/s).</summary>
    public Vector3 Velocity { get; private set; } = Vector3.zero;

    // ── T-TRAFFIC-REACTIVE-ACTORS (2026-11-15): IDM car-following (the profile's speed is the DESIRED speed v0) ──
    public bool  reactionIdm = false;
    public float idmTimeHeadwayS = 1.5f, idmMinGapM = 2.0f, idmComfortableDecelMps2 = 3.0f, idmMaxAccelMps2 = 2.0f;
    public DriverGapResponse GapResponse { get; set; }
    // Observation only: false until the existing first profile/dynamics step.
    public bool DesiredSpeedInitialized { get; private set; }
    public float BaseDesiredSpeed { get; private set; }
    public float DesiredSpeed { get; private set; } = 0.0f;
    public float IdmAccel { get; private set; } = 0.0f;
    public float LeaderGapM { get; private set; } = -1.0f;      // bumper gap to the vehicle ahead in this lane (−1 = none)
    public float LeaderSpeedMps { get; private set; } = 0.0f;
    public int   LeaderKind { get; private set; } = 0;          // 0 none, 1 actor, 2 ego
    private bool  _idmInitialised = false;
    private float _idmSpeed = 0.0f;

    /// <summary>Set by AVBridge each physics step for a reactive actor (same projection as the lane table).</summary>
    public void SetLeader(float bumperGapM, float leaderSpeedMps, int kind)
    {
        LeaderGapM = bumperGapM; LeaderSpeedMps = leaderSpeedMps; LeaderKind = kind;
    }

    /// <summary>The production IDM (control/acc_controller.py idm_acceleration): a·[1 − (v/v0)⁴ − (s*/s)²], s* = s0 + max(0, vT + vΔv/(2√(ab))), clamped to [−4b, a].</summary>
    public static float IdmAcceleration(float v, float v0, float gap, float dv, float T, float s0, float a, float b)
    {
        v0 = Mathf.Max(v0, 1e-6f);
        float sStar = s0 + Mathf.Max(0.0f, v * T + v * dv / (2.0f * Mathf.Sqrt(a * b)));
        float g = Mathf.Max(gap, 1e-3f);
        float acc = a * (1.0f - Mathf.Pow(v / v0, 4) - (sStar / g) * (sStar / g));
        return Mathf.Clamp(acc, -4.0f * b, a);
    }

    void Awake()
    {
        _profiler = GetComponent<SpeedProfiler>();
    }

    public void SetTravelDirection(string travelDirection)
    {
        travelDirectionSign = string.Equals(travelDirection, "opposite", System.StringComparison.OrdinalIgnoreCase) ? -1 : 1;
    }

    /// <summary>Teleport to the waypoint nearest to the given arc distance.</summary>
    public void SetArcDistance(float targetDistanceM, List<float> cumulativeDistances)
    {
        if (waypoints == null || waypoints.Count < 2 || cumulativeDistances == null)
            return;

        _cumulativeDistances = cumulativeDistances;
        _totalPathLength = cumulativeDistances.Count > 0
            ? cumulativeDistances[cumulativeDistances.Count - 1]
            : 0.0f;

        SetArcDistanceInternal(targetDistanceM);
    }

    private void SetArcDistanceInternal(float targetDistanceM)
    {
        float normalizedDistance = NormalizeArcDistance(targetDistanceM);

        if (waypoints == null || waypoints.Count < 2 || _cumulativeDistances == null || _cumulativeDistances.Count < 2)
        {
            ArcDistance = normalizedDistance;
            return;
        }

        // Find segment containing targetDistanceM
        int idx = 0;
        for (int i = 0; i < _cumulativeDistances.Count - 1; i++)
        {
            if (_cumulativeDistances[i + 1] >= normalizedDistance)
            {
                idx = i;
                break;
            }
            idx = i;
        }
        idx = Mathf.Clamp(idx, 0, waypoints.Count - 2);
        _waypointIndex = idx;

        float segLen = Vector3.Distance(waypoints[idx], waypoints[idx + 1]);
        float remain  = normalizedDistance - _cumulativeDistances[idx];
        _segmentProgress = segLen > 0.001f
            ? Mathf.Clamp01(remain / segLen)
            : 0f;

        UpdateTransform();
        ArcDistance = normalizedDistance;
    }

    void FixedUpdate()
    {
        // Hold until AVBridge signals that the drive has started.
        if (!isMovementEnabled)
            return;

        if (waypoints == null || waypoints.Count < 2)
            return;

        float dt = Time.fixedDeltaTime;
        float speed = _profiler != null ? _profiler.GetSpeed(dt) : 0.0f;
        BaseDesiredSpeed = speed;
        DesiredSpeedInitialized = true;
        if (GapResponse != null && GapResponse.Capable) speed = GapResponse.Step(speed, dt);
        DesiredSpeed = speed;
        if (reactionIdm)
        {
            // The first step only takes the profile speed: an actor leader's CurrentSpeed is still 0 until it has stepped once,
            // and reading it braked a follower at the IDM's emergency rate for one step (L3d, 2026-11-16).
            if (!_idmInitialised) { _idmSpeed = speed; _idmInitialised = true; IdmAccel = 0.0f; }
            else
            {
                bool hasLeader = LeaderGapM >= 0.0f;
                IdmAccel = IdmAcceleration(_idmSpeed, speed, hasLeader ? LeaderGapM : 1e6f, hasLeader ? _idmSpeed - LeaderSpeedMps : 0.0f,
                                           idmTimeHeadwayS, idmMinGapM, idmMaxAccelMps2, idmComfortableDecelMps2);
            }
            _idmSpeed = Mathf.Max(0.0f, _idmSpeed + IdmAccel * dt);
            speed = _idmSpeed;
        }
        CurrentSpeed = speed;
        float signedDistance = speed * dt * travelDirectionSign;

        Advance(signedDistance, dt);
    }

    private void Advance(float signedDistance, float dt)
    {
        if (waypoints.Count < 2)
            return;

        Vector3 posBefore = transform.position;
        float targetArcDistance = ArcDistance + signedDistance;
        if (!loop)
        {
            if (targetArcDistance <= 0.0f)
            {
                targetArcDistance = 0.0f;
                CurrentSpeed = 0.0f;
                if(!reactionIdm) DesiredSpeed=0.0f;  // the finite scripted path ends here
            }
            else if (targetArcDistance >= _totalPathLength)
            {
                targetArcDistance = _totalPathLength;
                CurrentSpeed = 0.0f;
                if(!reactionIdm) DesiredSpeed=0.0f;  // the finite scripted path ends here
            }
        }

        SetArcDistanceInternal(targetArcDistance);
        Vector3 posAfter = transform.position;
        if (dt > 0.0001f)
        {
            Velocity = (posAfter - posBefore) / dt;
        }
    }

    private void UpdateTransform()
    {
        int nextIdx = _waypointIndex + 1;
        if (nextIdx >= waypoints.Count)
        {
            if (!loop) return;
            nextIdx = 0;
        }
        Vector3 from = waypoints[_waypointIndex];
        Vector3 to   = waypoints[nextIdx];

        Vector3 centerPos = Vector3.Lerp(from, to, _segmentProgress);
        Vector3 pathFwd = (to != from) ? (to - from).normalized : transform.forward;
        Vector3 fwd = travelDirectionSign >= 0 ? pathFwd : -pathFwd;

        // Apply lateral lane offset: Vector3.Cross(up, fwd) = right-hand side of travel.
        Vector3 right = Vector3.Cross(Vector3.up, fwd);
        transform.position = centerPos + right * laneOffsetM + new Vector3(0, rideHeightOffsetM, 0);

        transform.rotation = Quaternion.LookRotation(fwd, Vector3.up);
    }

    private float NormalizeArcDistance(float targetDistanceM)
    {
        if (_totalPathLength <= 0.0f)
        {
            return Mathf.Max(0.0f, targetDistanceM);
        }

        if (!loop)
        {
            return Mathf.Clamp(targetDistanceM, 0.0f, _totalPathLength);
        }

        float normalized = targetDistanceM % _totalPathLength;
        if (normalized < 0.0f)
        {
            normalized += _totalPathLength;
        }
        return normalized;
    }
}
