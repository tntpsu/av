using System.Collections.Generic;
using UnityEngine;

public class TrackPath
{
    public List<Vector3> Points { get; private set; }
    public List<float> Distances { get; private set; }
    public List<float> SpeedLimits { get; private set; }
    public List<float> Grades { get; private set; }
    public float TotalLength { get; private set; }
    public float SampleSpacing { get; set; } = 1f;
    public bool IsClosed => Points != null && Points.Count > 2 && Vector3.Distance(Points[0], Points[Points.Count - 1]) < 0.5f * SampleSpacing;

    public TrackPath(List<Vector3> points, List<float> distances, List<float> speedLimits, List<float> grades = null)
    {
        Points = points;
        Distances = distances;
        SpeedLimits = speedLimits ?? new List<float>();
        Grades = grades ?? new List<float>();
        TotalLength = distances.Count > 0 ? distances[distances.Count - 1] : 0f;
    }

    // Frenet station of a world point: the plan-view foot on the two segments adjacent to the nearest sample, station interpolated
    // along the nearer one. A closed path wraps at the seam; an open one clamps at its ends. Twin: tools/gt_station_replay.py.
    public float ProjectToDistance(Vector3 p)
    {
        int n = Points != null ? Points.Count : 0;
        if (n == 0) return 0f;
        int best = 0;
        float bestSq = float.MaxValue;
        for (int i = 0; i < n; i++)
        {
            float sq = (p - Points[i]).sqrMagnitude;
            if (sq < bestSq) { bestSq = sq; best = i; }
        }
        if (n < 2 || TotalLength <= 0f) return Distances[best];

        int pa, pb, na, nb;
        if (IsClosed)
        {
            pa = best == 0 ? n - 2 : best - 1; pb = best == 0 ? n - 1 : best;
            na = best == n - 1 ? 0 : best;     nb = best == n - 1 ? 1 : best + 1;
        }
        else
        {
            pa = Mathf.Clamp(best - 1, 0, n - 2); pb = Mathf.Clamp(best, 1, n - 1);
            na = Mathf.Clamp(best, 0, n - 2);     nb = Mathf.Clamp(best + 1, 1, n - 1);
        }
        float sPrev, sNext;
        float dPrev = FootOnSegment(p, pa, pb, out sPrev);
        float dNext = FootOnSegment(p, na, nb, out sNext);
        float s = dPrev <= dNext ? sPrev : sNext;
        return IsClosed ? Mathf.Repeat(s, TotalLength) : Mathf.Clamp(s, 0f, TotalLength - 0.001f);
    }

    private float FootOnSegment(Vector3 p, int a, int b, out float station)
    {
        float ax = Points[a].x, az = Points[a].z;
        float abx = Points[b].x - ax, abz = Points[b].z - az;
        float den = abx * abx + abz * abz;
        float u = den > 1e-12f ? Mathf.Clamp01(((p.x - ax) * abx + (p.z - az) * abz) / den) : 0f;
        float fx = ax + u * abx - p.x, fz = az + u * abz - p.z;
        station = Distances[a] + u * (Distances[b] - Distances[a]);
        return fx * fx + fz * fz;
    }

    public Vector3 GetPointAtT(float t)
    {
        return GetPointAtDistance(t * TotalLength);
    }

    public Vector3 GetDirectionAtT(float t)
    {
        return GetDirectionAtDistance(t * TotalLength);
    }

    public Vector3 GetPointAtDistance(float distance)
    {
        if (Points == null || Points.Count == 0)
        {
            return Vector3.zero;
        }

        if (TotalLength <= 0f)
        {
            return Points[0];
        }

        float d = Mathf.Repeat(distance, TotalLength);
        int idx = FindSegmentIndex(d);
        if (idx <= 0)
        {
            return Points[0];
        }
        if (idx >= Points.Count)
        {
            return Points[Points.Count - 1];
        }

        float d0 = Distances[idx - 1];
        float d1 = Distances[idx];
        float t = d1 > d0 ? (d - d0) / (d1 - d0) : 0f;
        return Vector3.Lerp(Points[idx - 1], Points[idx], t);
    }

    public Vector3 GetDirectionAtDistance(float distance)
    {
        if (Points == null || Points.Count < 2)
        {
            return Vector3.forward;
        }

        float d = Mathf.Repeat(distance, TotalLength);
        int idx = FindSegmentIndex(d);
        int a = Mathf.Clamp(idx - 1, 0, Points.Count - 2);
        int b = Mathf.Clamp(idx, 1, Points.Count - 1);
        Vector3 dir = (Points[b] - Points[a]).normalized;
        return dir.sqrMagnitude > 0f ? dir : Vector3.forward;
    }

    public float GetSpeedLimitAtT(float t)
    {
        return GetSpeedLimitAtDistance(t * TotalLength);
    }

    public float GetSpeedLimitAtDistance(float distance)
    {
        if (SpeedLimits == null || SpeedLimits.Count == 0 || TotalLength <= 0f)
        {
            return 0f;
        }
        float d = Mathf.Repeat(distance, TotalLength);
        int idx = FindSegmentIndex(d);
        int a = Mathf.Clamp(idx - 1, 0, SpeedLimits.Count - 1);
        int b = Mathf.Clamp(idx, 0, SpeedLimits.Count - 1);
        float d0 = Distances[a];
        float d1 = Distances[b];
        float t = d1 > d0 ? (d - d0) / (d1 - d0) : 0f;
        return Mathf.Lerp(SpeedLimits[a], SpeedLimits[b], t);
    }

    public float GetGradeAtT(float t)
    {
        return GetGradeAtDistance(t * TotalLength);
    }

    public float GetGradeAtDistance(float distance)
    {
        if (Grades == null || Grades.Count == 0 || TotalLength <= 0f)
        {
            return 0f;
        }
        float d = Mathf.Repeat(distance, TotalLength);
        int idx = FindSegmentIndex(d);
        // Use piecewise-constant lookup (no interpolation — grade is constant per segment)
        return Grades[Mathf.Clamp(idx, 0, Grades.Count - 1)];
    }

    private int FindSegmentIndex(float distance)
    {
        // Binary search on sorted Distances — O(log N) vs the previous O(N) linear scan.
        // Critical for large tracks (e.g. highway_65 with 7012 points).
        int lo = 1, hi = Distances.Count - 1;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (Distances[mid] < distance)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    }

}
