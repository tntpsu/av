using System;
using System.Collections.Generic;

/// <summary>
/// Lead vehicle configuration parsed from the lead_vehicle: YAML block.
/// Used by TrackLoader and consumed by LeadVehicle.cs at runtime.
/// </summary>
[Serializable]
public class LeadVehicleConfig
{
    public bool enabled = false;
    public float startDistanceM = 40.0f;     // arc-distance offset ahead of ego spawn
    public string travelDirection = "same";  // same | opposite
    public string speedProfileType = "constant"; // constant | hard_brake | accel_away | stop_go | slower
    public float speedMps = 20.0f;           // base speed for profile
    public float brakeAtTimeS = 5.0f;        // hard_brake: time after start when lead brakes
    public float brakeToSpeedMps = 5.0f;     // hard_brake: target speed after braking
    public float stopGoPeriodS = 10.0f;      // stop_go: period of full stop→go cycle (s)
    public float stopGoTopSpeedMps = 20.0f;  // stop_go: top speed in cycle
    public float accelAtTimeS = 0.0f;        // accel_at_time: time after start when the actor begins to accelerate (T-CAP-MULTILANE-HIGHWAY Phase 4, 2026-11-14)
    public float accelMps2 = 1.5f;            // accel_at_time: acceleration
    public float accelToSpeedMps = 25.0f;     // accel_at_time: speed it accelerates toward
    public float accelDelayS = 0.5f;          // accel_on_ego_commit: delay after the ego's target lane switches to this actor's lane
    // T-TRAFFIC-REACTIVE-ACTORS (2026-11-15): reaction "idm" = the actor follows the vehicle ahead in its lane (other actors and the ego once its body overlaps the
    // lane) with the production IDM, the scripted profile being its DESIRED speed v0(t); "scripted" (default) = the profile is the speed (ACC leads stay scripted).
    // Defaults = the base acc IDM block (pinned by tests/test_traffic_reactive_actors.py); idmMaxAccelMps2 < 0 = the profile's accelMps2 when it accelerates, else 2.0.
    public string reaction = "scripted";
    // Experimental opt-in; explicit bounds are required when enabled.
    public string gapResponseMode = "off";
    public float gapResponseDeltaSpeedMps, gapResponseDelayS, gapResponseRateMps2, gapResponseJerkMps3, gapResponseRangeM;
    public string vehicleType = "";          // sedan | wagon | suv | van | pickup | box; "" = by actor index (LeadVehicle.TypedVisuals)
    public float idmTimeHeadwayS = 1.5f;
    public float idmMinGapM = 2.0f;
    public float idmComfortableDecelMps2 = 3.0f;
    public float idmMaxAccelMps2 = -1.0f;
    public int laneIndex = -1;               // lane index (0 = left); -1 = unset → laneOffsetM is authored (T-CAP-MULTILANE-HIGHWAY Phase 1, 2026-11-11)
    public float laneOffsetM = 0.0f;         // lateral offset from centerline (m); positive = right lane
                                             // Use roadWidth/4 for right lane of a 2-lane road.
}

[Serializable]
public class TrackConfig
{
    public string name = "track";
    public string template = "";
    public float roadWidth = 7.2f;
    // Lane layout (T-CAP-MULTILANE-HIGHWAY Phase 1, 2026-11-11): 0 / −1 = derive as before (2 lanes of roadWidth/2, ego right).
    public int lanes = 0;
    public float laneWidthM = 0f;
    public int egoLane = -1;                 // 0 = left … lanes−1 = right; −1 = GroundTruthReporter.startInRightLane
    public int driverSignalProbeLane = -1; // native world-mechanism experiment only
    public float driverSignalProbeStationM = -1f;
    public bool laneChangePermitted = false; // Phase 3 (2026-11-12): the road's rule — only a one-way multi-lane road may change lanes (two-way tracks stay false)
    public float laneLineWidth = 0.2f;
    public float sampleSpacing = 1f;
    public bool loop = true;
    public bool loopConnector = false;
    public float speedLimit = 0f; // Default speed limit (m/s) when segment limit not set
    public float startT = -1f;
    public float startDistance = -1f;
    public bool startRandom = false;
    public float startX = 0f;
    public float startY = 0f;
    public float startZ = 0f;
    public float startHeadingDeg = 0f;
    public float offsetX = 0f;
    public float offsetY = 0f;
    public float offsetZ = 0f;
    public float straightLength = 0f;
    public float turnRadius = 0f;
    public List<TrackSegment> segments = new List<TrackSegment>();
    public LeadVehicleConfig leadVehicle = new LeadVehicleConfig();
    public List<LeadVehicleConfig> trafficActors = new List<LeadVehicleConfig>();   // Phase 4 (2026-11-14): `traffic_actors:` list — N actors; `lead_vehicle:` stays actor 0
}

[Serializable]
public class TrackSegment
{
    public string type = "straight"; // straight | arc
    public float length = 0f;        // straight only
    public float radius = 0f;        // arc only
    public float angleDeg = 0f;      // arc only
    public string direction = "left";
    public float grade = 0f;         // slope (rise/run)
    public float speedLimit = 0f;    // optional
}
