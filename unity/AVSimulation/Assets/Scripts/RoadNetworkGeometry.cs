using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Security.Cryptography;
using UnityEngine;

/// <summary>
/// Read-only consumer of Python's resolved connected map. This neither changes
/// RoadGenerator nor supplies vehicle/route authority. Plan stations are bounded;
/// an open road's endpoint must never wrap to its beginning.
/// </summary>
public sealed class RoadNetworkGeometry
{
    [Serializable] private sealed class Payload
    {
        public string schema_version;
        public string source_sha256;
        public string source_file_sha256;
        public string root_road_id;
        public bool branch_control_supported;
        public RoadPayload[] roads;
    }
    [Serializable] private sealed class RoadPayload
    {
        public string id;
        public double length_plan_m;
        public Vector3[] points;
        public double[] plan_stations_m;
        public double[] surface_stations_m;
    }

    public sealed class Road
    {
        private readonly Vector3[] points;
        private readonly double[] stations;
        public string Id { get; private set; }
        public double LengthPlanM { get; private set; }
        public int SampleCount { get { return points.Length; } }

        internal Road(string id, double length, Vector3[] samples, double[] plan)
        {
            Id = id;
            LengthPlanM = length;
            points = (Vector3[])samples.Clone();
            stations = (double[])plan.Clone();
        }

        public TrackPath CreateTrackPath(float speedLimit) {
            var xyz=new List<Vector3>(points);var distance=new List<float> {0f};
            for(int i=1;i<points.Length;i++)distance.Add(distance[i-1]+Vector3.Distance(points[i-1],points[i]));
            return new TrackPath(xyz,distance,EnumerableSpeed(points.Length,speedLimit),new List<float>(new float[points.Length])) {
                SampleSpacing=(float)(LengthPlanM/(points.Length-1)) };
        }
        private static List<float> EnumerableSpeed(int count,float speed) {
            var values=new List<float>();for(int i=0;i<count;i++)values.Add(speed);return values;
        }

        public Vector3 PointAtPlanStation(double station)
        {
            if (!Finite(station) || station < -1e-8 || station > LengthPlanM + 1e-8)
                throw new ArgumentException("Plan station outside the explicit road chart.");
            station = Math.Max(0, Math.Min(LengthPlanM, station));
            if (station == 0) return points[0];
            if (station == LengthPlanM) return points[points.Length - 1];
            int found = Array.BinarySearch(stations, station);
            if (found >= 0) return points[found];
            int next = ~found;
            float fraction = (float)((station - stations[next - 1]) / (stations[next] - stations[next - 1]));
            return Vector3.Lerp(points[next - 1], points[next], fraction);
        }
    }

    public IReadOnlyDictionary<string, Road> Roads { get; private set; }
    public string RootRoadId { get; private set; }
    public string SourceFingerprint { get; private set; }
    public bool BranchControlSupported { get { return false; } }

    public static RoadNetworkGeometry LoadFile(string path, string expectedArtifactSha256, string expectedTrackFileSha256)
    {
        RequireHash(expectedArtifactSha256);
        byte[] bytes = File.ReadAllBytes(path);
        string actual;
        using (var sha = SHA256.Create())
            actual = BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
        if (!string.Equals(actual, expectedArtifactSha256, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Resolved map artifact checksum mismatch.");
        return LoadJson(System.Text.Encoding.UTF8.GetString(bytes), expectedTrackFileSha256);
    }

    public static RoadNetworkGeometry LoadJson(string json, string expectedTrackFileSha256)
    {
        RequireHash(expectedTrackFileSha256);
        Payload payload = JsonUtility.FromJson<Payload>(json);
        if (payload == null || payload.schema_version != "road_network_geometry_v1" || payload.branch_control_supported)
            throw new ArgumentException("Unsupported or control-authoritative connected map.");
        RequireHash(payload.source_sha256);
        if (!string.Equals(payload.source_file_sha256, expectedTrackFileSha256, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Resolved map belongs to a different track file.");
        if (payload.roads == null || payload.roads.Length == 0 || string.IsNullOrEmpty(payload.root_road_id))
            throw new ArgumentException("Missing connected roads.");
        var roads = new Dictionary<string, Road>();
        foreach (var road in payload.roads)
        {
            if (road == null || string.IsNullOrEmpty(road.id) || roads.ContainsKey(road.id) || !Finite(road.length_plan_m) || road.length_plan_m <= 0 ||
                road.points == null || road.plan_stations_m == null || road.surface_stations_m == null || road.points.Length < 2 ||
                road.points.Length != road.plan_stations_m.Length || road.points.Length != road.surface_stations_m.Length)
                throw new ArgumentException("Invalid connected road sample contract.");
            int last = road.points.Length - 1;
            if (road.plan_stations_m[0] != 0 || road.surface_stations_m[0] != 0 || road.plan_stations_m[last] != road.length_plan_m)
                throw new ArgumentException("Road samples must cover its explicit plan domain.");
            for (int i = 0; i <= last; i++)
            {
                Vector3 p = road.points[i];
                if (!Finite(p.x) || !Finite(p.y) || !Finite(p.z) || !Finite(road.plan_stations_m[i]) || !Finite(road.surface_stations_m[i]))
                    throw new ArgumentException("Nonfinite road geometry.");
                if (i == 0) continue;
                if (road.plan_stations_m[i] <= road.plan_stations_m[i - 1] || road.surface_stations_m[i] <= road.surface_stations_m[i - 1])
                    throw new ArgumentException("Road stations must increase.");
                double chord = Vector3.Distance(p, road.points[i - 1]);
                double recorded = road.surface_stations_m[i] - road.surface_stations_m[i - 1];
                // Float transport precision, not a physical map-error allowance.
                double scale = Math.Max(1, Math.Max(Math.Abs(p.x), Math.Max(Math.Abs(p.y), Math.Abs(p.z))));
                if (Math.Abs(chord - recorded) > 8 * 1.1920928955078125e-7 * scale)
                    throw new ArgumentException("Surface distance disagrees with transported road samples.");
            }
            roads.Add(road.id, new Road(road.id, road.length_plan_m, road.points, road.plan_stations_m));
        }
        if (!roads.ContainsKey(payload.root_road_id)) throw new ArgumentException("Unknown root road.");
        return new RoadNetworkGeometry { Roads = new ReadOnlyDictionary<string, Road>(roads), RootRoadId = payload.root_road_id,
            SourceFingerprint = payload.source_sha256 };
    }

    private static bool Finite(double value) { return !double.IsNaN(value) && !double.IsInfinity(value); }
    private static void RequireHash(string hash)
    {
        if (hash == null || hash.Length != 64) throw new ArgumentException("Explicit SHA256 required.");
        foreach (char value in hash)
            if (!Uri.IsHexDigit(value)) throw new ArgumentException("Invalid SHA256.");
    }
}
