using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

public static class TrackLoader
{
    public static bool TryLoadFromCommandLine(out TrackConfig config)
    {
        config = null;
        string[] args = Environment.GetCommandLineArgs();
        string yamlPath = GetArgValue(args, "-trackYaml", "--track-yaml");
        if (string.IsNullOrEmpty(yamlPath))
        {
            return false;
        }

        if (!File.Exists(yamlPath))
        {
            Debug.LogError($"Track YAML not found: {yamlPath}");
            return false;
        }

        config = LoadFromText(File.ReadAllText(yamlPath));
        ApplyStartOverrides(args, config);
        Debug.Log($"TrackLoader: Loaded YAML '{yamlPath}' name='{config.name}' template='{config.template}' segments={config.segments.Count}");
        return true;
    }

    private static string WithoutRouteTopologyMetadata(string yamlText)
    {
        string[] lines = yamlText.Split('\n');
        int rootIndent = int.MaxValue;
        foreach (string raw in lines)
        {
            string clean = StripComment(raw);
            if (string.IsNullOrWhiteSpace(clean) || clean.Trim() == "---") continue;
            int indent = clean.Length - clean.TrimStart().Length;
            rootIndent = Math.Min(rootIndent, indent);
        }
        bool skip = false;
        var kept = new List<string>();
        foreach (string raw in lines)
        {
            string clean = StripComment(raw);
            if (string.IsNullOrWhiteSpace(clean))
            {
                if (!skip) kept.Add(raw);
                continue;
            }
            int indent = clean.Length - clean.TrimStart().Length;
            if (skip && indent > rootIndent) continue;
            skip = false;
            if (indent == rootIndent && clean.TrimStart().StartsWith("route_topology:"))
            {
                skip = true;
                continue;
            }
            kept.Add(raw);
        }
        return string.Join("\n", kept);
    }

    public static TrackConfig LoadFromText(string yamlText)
    {
        // O4 metadata is parsed by the passive Python observer. Strip only its
        // top-level block before the legacy parser/fallback scans; nested road
        // segments/lanes must never replace the mainline being rendered.
        yamlText = WithoutRouteTopologyMetadata(yamlText);
        TrackConfig config = new TrackConfig();
        TrackSegment currentSegment = null;
        bool inSegments = false;

        bool inLeadVehicle = false;
        bool inTrafficActors = false;                 // Phase 4 (2026-11-14): `traffic_actors:` — a list of `- ` items with the lead_vehicle keys
        LeadVehicleConfig currentActor = null;
        string[] lines = yamlText.Split('\n');
        foreach (string rawLine in lines)
        {
            string line = StripComment(rawLine).Trim();
            if (string.IsNullOrEmpty(line))
            {
                continue;
            }

            if (line.StartsWith("segments:"))
            {
                inSegments = true;
                inLeadVehicle = false;
                inTrafficActors = false;
                continue;
            }

            if (line.StartsWith("lead_vehicle:"))
            {
                inLeadVehicle = true;
                inSegments = false;
                inTrafficActors = false;
                currentSegment = null;
                continue;
            }

            if (line.StartsWith("traffic_actors:"))
            {
                inTrafficActors = true;
                inLeadVehicle = false;
                inSegments = false;
                currentSegment = null;
                currentActor = null;
                continue;
            }

            // Top-level keys exit any nested block.
            // IMPORTANT: use exact prefixes that cannot match lead_vehicle sub-keys.
            //   "start_distance_m" (lead_vehicle) vs "start_distance:" (top-level) — use exact match.
            //   "speed_mps" / "speed_profile" (lead_vehicle) vs "speed_limit_mph:" (top-level) — same.
            // All lines are Trim()'d so we check content, not indentation.
            // NOTE: speed_limit_mph is intentionally EXCLUDED here — it is also a valid per-segment
            //   property (segments list each have speed_limit_mph). Including it caused the parser to
            //   exit inSegments on the first segment's speed_limit_mph line, silently discarding all
            //   subsequent segments (arcs, remaining straights). The top-level speed_limit_mph is
            //   parsed correctly via ParseConfigKeyValue when inSegments=false (before segments: block).
            if (!line.StartsWith("-"))
            {
                if (inLeadVehicle || inSegments || inTrafficActors)
                {
                    // Only exit the block for unambiguous top-level track keys.
                    bool isUnambiguousTopLevel =
                        line.StartsWith("name:") ||
                        line.StartsWith("loop:") ||
                        line.StartsWith("road_width:") ||
                        line.StartsWith("lanes:") ||
                        line.StartsWith("lane_width_m:") ||
                        line.StartsWith("ego_lane:") ||
                        line.StartsWith("lane_change_permitted:") ||
                        line.StartsWith("driver_signal_probe_lane:") ||
                        line.StartsWith("driver_signal_probe_station_m:") ||
                        line.StartsWith("lane_line_width:") ||
                        line.StartsWith("sample_spacing:") ||
                        line.StartsWith("start_distance:") ||   // top-level (no _m suffix)
                        line.StartsWith("start_t:") ||
                        // Scalar root placement keys may follow segments/topology.
                        // None is a segment or lane-traffic field.
                        line.StartsWith("start_random:") ||
                        line.StartsWith("start_x:") ||
                        line.StartsWith("start_y:") ||
                        line.StartsWith("start_z:") ||
                        line.StartsWith("start_heading_deg:") ||
                        line.StartsWith("offset_x:") ||
                        line.StartsWith("offset_y:") ||
                        line.StartsWith("offset_z:") ||
                        line.StartsWith("track_offset_x:") ||
                        line.StartsWith("track_offset_y:") ||
                        line.StartsWith("track_offset_z:") ||
                        line.StartsWith("ego_initial_speed_mps:") ||   // the stack's key (T-CAP-ROLLING-START); listed so it closes a list section
                        // speed_limit_mph removed: it is also a valid segment property
                        line.StartsWith("template:") ||
                        line.StartsWith("offset:");
                    if (isUnambiguousTopLevel)
                    {
                        inLeadVehicle = false;
                        inSegments = false;
                        inTrafficActors = false;
                    }
                }
            }

            if (inTrafficActors)
            {
                if (line.StartsWith("-"))
                {
                    currentActor = new LeadVehicleConfig();
                    currentActor.enabled = true;
                    config.trafficActors.Add(currentActor);
                    string remainder = line.Substring(1).Trim();
                    if (!string.IsNullOrEmpty(remainder))
                        ParseLeadVehicleKeyValue(currentActor, remainder);
                }
                else if (currentActor != null)
                {
                    ParseLeadVehicleKeyValue(currentActor, line);
                }
                continue;
            }

            if (inLeadVehicle)
            {
                ParseLeadVehicleKeyValue(config.leadVehicle, line);
            }
            else if (inSegments)
            {
                if (line.StartsWith("-"))
                {
                    currentSegment = new TrackSegment();
                    config.segments.Add(currentSegment);
                    string remainder = line.Substring(1).Trim();
                    if (!string.IsNullOrEmpty(remainder))
                    {
                        ParseSegmentKeyValue(currentSegment, remainder);
                    }
                }
                else if (currentSegment != null)
                {
                    ParseSegmentKeyValue(currentSegment, line);
                }
            }
            else
            {
                ParseConfigKeyValue(config, line);
            }
        }

        if (config.speedLimit <= 0f)
        {
            float fallbackLimit = 0f;
            bool inSegmentsFallback = false;
            foreach (string rawLine in lines)
            {
                string fallbackLine = StripComment(rawLine).Trim();
                if (string.IsNullOrEmpty(fallbackLine))
                {
                    continue;
                }
                if (fallbackLine.StartsWith("segments:"))
                {
                    inSegmentsFallback = true;
                    continue;
                }
                if (inSegmentsFallback)
                {
                    if (fallbackLine.StartsWith("-"))
                    {
                        // new segment; stay in segments block
                    }
                    continue;
                }
                if (TrySplitKeyValue(fallbackLine, out string key, out string value))
                {
                    if (key == "speed_limit_mph" && TryParseFloat(value, out float mphValue))
                    {
                        fallbackLimit = MphToMps(mphValue);
                        break;
                    }
                    if (key == "speed_limit" && TryParseFloat(value, out float mpsValue))
                    {
                        fallbackLimit = mpsValue;
                        break;
                    }
                }
            }
            if (fallbackLimit > 0f)
            {
                config.speedLimit = fallbackLimit;
                Debug.Log($"TrackLoader: Parsed fallback speed limit {fallbackLimit:F2} m/s");
            }
        }
        if (config.speedLimit <= 0f)
        {
            float maxSegmentLimit = 0f;
            foreach (var segment in config.segments)
            {
                if (segment != null && segment.speedLimit > maxSegmentLimit)
                {
                    maxSegmentLimit = segment.speedLimit;
                }
            }
            if (maxSegmentLimit > 0f)
            {
                config.speedLimit = maxSegmentLimit;
                Debug.LogWarning($"TrackLoader: Default speed limit missing; using max segment limit {maxSegmentLimit:F2} m/s");
            }
        }
        if (config.speedLimit > 0f)
        {
            foreach (var segment in config.segments)
            {
                if (segment != null && segment.speedLimit <= 0f)
                {
                    segment.speedLimit = config.speedLimit;
                }
            }
        }

        // Lane layout defaults (Phase 1): 2 lanes of roadWidth/2 — exactly what GroundTruthReporter derived before the keys existed.
        if (config.lanes <= 0) config.lanes = 2;
        if (config.laneWidthM <= 0f) config.laneWidthM = config.roadWidth / config.lanes;
        // An actor authored by lane INDEX gets its metre offset derived: (i − (N−1)/2)·laneWidth (+right).
        if (config.leadVehicle != null && config.leadVehicle.laneIndex >= 0)
        {
            config.leadVehicle.laneOffsetM = (config.leadVehicle.laneIndex - (config.lanes - 1) * 0.5f) * config.laneWidthM;
        }
        foreach (LeadVehicleConfig actor in config.trafficActors)   // Phase 4: every listed actor by lane index
        {
            if (actor != null && actor.laneIndex >= 0)
                actor.laneOffsetM = (actor.laneIndex - (config.lanes - 1) * 0.5f) * config.laneWidthM;
        }
        return config;
    }

    private static void ApplyStartOverrides(string[] args, TrackConfig config)
    {
        string startT = GetArgValue(args, "--start-t");
        if (!string.IsNullOrEmpty(startT) && TryParseFloat(startT, out float startTVal))
        {
            config.startT = startTVal;
        }

        string startDistance = GetArgValue(args, "--start-distance");
        if (!string.IsNullOrEmpty(startDistance) && TryParseFloat(startDistance, out float startDistVal))
        {
            config.startDistance = startDistVal;
        }

        string startRandom = GetArgValue(args, "--start-random");
        if (!string.IsNullOrEmpty(startRandom))
        {
            config.startRandom = startRandom == "true" || startRandom == "1";
        }
    }

    private static void ParseConfigKeyValue(TrackConfig config, string line)
    {
        if (!TrySplitKeyValue(line, out string key, out string value))
        {
            return;
        }

        switch (key)
        {
            case "name":
                config.name = Unquote(value);
                break;
            case "template":
                config.template = Unquote(value).ToLowerInvariant();
                break;
            case "road_width":
                if (TryParseFloat(value, out float rw)) config.roadWidth = rw;
                break;
            case "lanes":
                if (int.TryParse(value.Trim(), out int ln)) config.lanes = ln;
                break;
            case "lane_width_m":
                if (TryParseFloat(value, out float lwm)) config.laneWidthM = lwm;
                break;
            case "ego_lane":
                if (int.TryParse(value.Trim(), out int el)) config.egoLane = el;
                break;
            case "driver_signal_probe_lane":
                if (!int.TryParse(value.Trim(), out config.driverSignalProbeLane)) throw new ArgumentException("Invalid signal probe lane");
                break;
            case "driver_signal_probe_station_m":
                if (!TryParseFloat(value, out config.driverSignalProbeStationM)) throw new ArgumentException("Invalid signal probe station");
                break;
            case "lane_change_permitted":
                config.laneChangePermitted = value.Trim().ToLowerInvariant().StartsWith("t") || value.Trim() == "1";
                break;
            case "lane_line_width":
                if (TryParseFloat(value, out float lw)) config.laneLineWidth = lw;
                break;
            case "sample_spacing":
                if (TryParseFloat(value, out float ss)) config.sampleSpacing = ss;
                break;
            case "loop":
                config.loop = value == "true" || value == "1";
                break;
            case "start_t":
                if (TryParseFloat(value, out float st)) config.startT = st;
                break;
            case "start_distance":
                if (TryParseFloat(value, out float sd)) config.startDistance = sd;
                break;
            case "start_random":
                config.startRandom = value == "true" || value == "1";
                break;
            case "start_x":
                if (TryParseFloat(value, out float sx)) config.startX = sx;
                break;
            case "start_y":
                if (TryParseFloat(value, out float sy)) config.startY = sy;
                break;
            case "start_z":
                if (TryParseFloat(value, out float sz)) config.startZ = sz;
                break;
            case "start_heading_deg":
                if (TryParseFloat(value, out float sh)) config.startHeadingDeg = sh;
                break;
            case "straight_length":
                if (TryParseFloat(value, out float sl)) config.straightLength = sl;
                break;
            case "turn_radius":
                if (TryParseFloat(value, out float tr)) config.turnRadius = tr;
                break;
            case "offset_x":
            case "track_offset_x":
                if (TryParseFloat(value, out float ox)) config.offsetX = ox;
                break;
            case "offset_y":
            case "track_offset_y":
                if (TryParseFloat(value, out float oy)) config.offsetY = oy;
                break;
            case "offset_z":
            case "track_offset_z":
                if (TryParseFloat(value, out float oz)) config.offsetZ = oz;
                break;
            case "loop_connector":
                if (TryParseBool(value, out bool loopConnector)) config.loopConnector = loopConnector;
                break;
            case "speed_limit":
                if (TryParseFloat(value, out float speedLimit)) config.speedLimit = speedLimit;
                break;
            case "speed_limit_mph":
                if (TryParseFloat(value, out float speedLimitMph)) config.speedLimit = MphToMps(speedLimitMph);
                break;
        }
    }

    private static void ParseLeadVehicleKeyValue(LeadVehicleConfig lv, string line)
    {
        if (!TrySplitKeyValue(line, out string key, out string value))
            return;

        switch (key)
        {
            case "enabled":
                if (TryParseBool(value, out bool en)) lv.enabled = en;
                break;
            case "start_distance_m":
                if (TryParseFloat(value, out float sd)) lv.startDistanceM = sd;
                break;
            case "travel_direction":
                lv.travelDirection = Unquote(value).ToLowerInvariant();
                break;
            case "speed_profile":  // "type: …" nested block — handled on next line
            case "type":
                lv.speedProfileType = Unquote(value).ToLowerInvariant();
                break;
            case "speed_mps":
                if (TryParseFloat(value, out float sp)) lv.speedMps = sp;
                break;
            case "brake_at_time_s":
                if (TryParseFloat(value, out float bat)) lv.brakeAtTimeS = bat;
                break;
            case "brake_to_speed_mps":
                if (TryParseFloat(value, out float bts)) lv.brakeToSpeedMps = bts;
                break;
            case "stop_go_period_s":
                if (TryParseFloat(value, out float sgp)) lv.stopGoPeriodS = sgp;
                break;
            case "stop_go_top_speed_mps":
                if (TryParseFloat(value, out float sgts)) lv.stopGoTopSpeedMps = sgts;
                break;
            case "accel_at_time_s":   // Phase 4 (2026-11-14): accel_at_time profile
                if (TryParseFloat(value, out float aat)) lv.accelAtTimeS = aat;
                break;
            case "accel_mps2":
                if (TryParseFloat(value, out float am)) lv.accelMps2 = am;
                break;
            case "accel_to_speed_mps":
                if (TryParseFloat(value, out float ats)) lv.accelToSpeedMps = ats;
                break;
            case "accel_delay_s":   // Phase 4: accel_on_ego_commit profile
                if (TryParseFloat(value, out float adl)) lv.accelDelayS = adl;
                break;
            case "vehicle_type":
                lv.vehicleType = value.Trim().Trim('"').ToLowerInvariant();
                break;
            case "gap_response_mode":
                lv.gapResponseMode = Unquote(value).ToLowerInvariant();
                DriverGapResponse.ParseMode(lv.gapResponseMode);
                break;
            case "gap_response_delta_speed_mps":
                if (!TryParseFloat(value, out lv.gapResponseDeltaSpeedMps)) throw new ArgumentException("Invalid gap response delta");
                break;
            case "gap_response_delay_s":
                if (!TryParseFloat(value, out lv.gapResponseDelayS)) throw new ArgumentException("Invalid gap response delay");
                break;
            case "gap_response_rate_mps2":
                if (!TryParseFloat(value, out lv.gapResponseRateMps2)) throw new ArgumentException("Invalid gap response rate");
                break;
            case "gap_response_jerk_mps3":
                if (!TryParseFloat(value, out lv.gapResponseJerkMps3)) throw new ArgumentException("Invalid gap response jerk");
                break;
            case "gap_response_range_m":
                if (!TryParseFloat(value, out lv.gapResponseRangeM)) throw new ArgumentException("Invalid gap response range");
                break;
            case "reaction":        // T-TRAFFIC-REACTIVE-ACTORS (2026-11-15): scripted | idm
                lv.reaction = value.Trim().Trim('"').ToLowerInvariant();
                break;
            case "idm_time_headway_s":
                if (TryParseFloat(value, out float ith)) lv.idmTimeHeadwayS = ith;
                break;
            case "idm_min_gap_m":
                if (TryParseFloat(value, out float img)) lv.idmMinGapM = img;
                break;
            case "idm_comfortable_decel_mps2":
                if (TryParseFloat(value, out float icd)) lv.idmComfortableDecelMps2 = icd;
                break;
            case "idm_max_accel_mps2":
                if (TryParseFloat(value, out float ima)) lv.idmMaxAccelMps2 = ima;
                break;
            case "lane_offset_m":
                if (TryParseFloat(value, out float lom)) lv.laneOffsetM = lom;
                break;
            case "lane":
                if (int.TryParse(value.Trim(), out int li)) lv.laneIndex = li;
                break;
        }
    }

    private static void ParseSegmentKeyValue(TrackSegment segment, string line)
    {
        if (!TrySplitKeyValue(line, out string key, out string value))
        {
            return;
        }

        switch (key)
        {
            case "type":
                segment.type = Unquote(value).ToLowerInvariant();
                break;
            case "length":
                if (TryParseFloat(value, out float len)) segment.length = len;
                break;
            case "radius":
                if (TryParseFloat(value, out float rad)) segment.radius = rad;
                break;
            case "angle_deg":
            case "angle":
                if (TryParseFloat(value, out float ang)) segment.angleDeg = ang;
                break;
            case "direction":
                segment.direction = Unquote(value).ToLowerInvariant();
                break;
            case "grade":
                if (TryParseFloat(value, out float grade)) segment.grade = grade;
                break;
            case "speed_limit":
                if (TryParseFloat(value, out float limit)) segment.speedLimit = limit;
                break;
            case "speed_limit_mph":
                if (TryParseFloat(value, out float limitMph)) segment.speedLimit = MphToMps(limitMph);
                break;
        }
    }

    private static float MphToMps(float mph)
    {
        return mph * 0.44704f;
    }

    private static string StripComment(string line)
    {
        int idx = line.IndexOf('#');
        if (idx >= 0)
        {
            return line.Substring(0, idx);
        }
        return line;
    }

    private static bool TrySplitKeyValue(string line, out string key, out string value)
    {
        key = null;
        value = null;
        int idx = line.IndexOf(':');
        if (idx < 0)
        {
            return false;
        }

        key = line.Substring(0, idx).Trim();
        value = line.Substring(idx + 1).Trim();
        return true;
    }

    private static string Unquote(string value)
    {
        if (value.StartsWith("\"") && value.EndsWith("\""))
        {
            return value.Substring(1, value.Length - 2);
        }
        if (value.StartsWith("'") && value.EndsWith("'"))
        {
            return value.Substring(1, value.Length - 2);
        }
        return value;
    }

    private static bool TryParseFloat(string value, out float result)
    {
        return float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out result);
    }

    private static bool TryParseBool(string value, out bool result)
    {
        result = false;
        if (string.IsNullOrWhiteSpace(value))
        {
            return false;
        }
        string normalized = value.Trim().ToLowerInvariant();
        if (normalized == "true" || normalized == "1" || normalized == "yes" || normalized == "y")
        {
            result = true;
            return true;
        }
        if (normalized == "false" || normalized == "0" || normalized == "no" || normalized == "n")
        {
            result = false;
            return true;
        }
        return false;
    }

    private static string GetArgValue(string[] args, params string[] keys)
    {
        for (int i = 0; i < args.Length; i++)
        {
            foreach (string key in keys)
            {
                if (args[i] == key && i + 1 < args.Length)
                {
                    return args[i + 1];
                }
            }
        }
        return null;
    }
}
