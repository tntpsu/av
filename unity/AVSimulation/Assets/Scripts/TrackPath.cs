using System;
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

    // Geometry only: a conservative hierarchy over every original sample.
    // Public List edits invalidate its enumerator version, including edits
    // that retain Count and edits after the enumerator reaches its end.
    private sealed class PointNode
    {
        public int start,count;
        public Vector3 min,max;
        public PointNode left,right;
    }
    private PointNode pointRoot;
    private List<Vector3> indexedPoints;
    private List<Vector3>.Enumerator pointVersion;
    private bool pointIndexReady,pointIndexFinite;

    public int FindNearestPointIndex(Vector3 p)
    {
        if(Points==null || Points.Count==0)return 0;
        bool rebuild=!pointIndexReady || !object.ReferenceEquals(indexedPoints,Points);
        if(!rebuild)
        {
            try {pointVersion.MoveNext();}
            catch(InvalidOperationException){rebuild=true;}
        }
        if(rebuild)
        {
            indexedPoints=Points;pointIndexReady=true;pointIndexFinite=true;
            for(int i=0;i<Points.Count;i++)if(!FinitePoint(Points[i])){pointIndexFinite=false;break;}
            pointRoot=pointIndexFinite?BuildPointNode(0,Points.Count):null;
            pointVersion=Points.GetEnumerator();
        }
        // Keep the historical linear semantics on unsupported non-finite data.
        if(!pointIndexFinite || !FinitePoint(p))return LinearNearestPoint(p);
        int best=0;float bestSq=float.MaxValue;
        SearchPointNode(pointRoot,p,PointLowerBound(pointRoot,p),ref best,ref bestSq);
        return best;
    }

    private static bool FinitePoint(Vector3 p)
    {
        return !float.IsNaN(p.x)&&!float.IsInfinity(p.x)&&!float.IsNaN(p.y)&&!float.IsInfinity(p.y)&&!float.IsNaN(p.z)&&!float.IsInfinity(p.z);
    }
    private int LinearNearestPoint(Vector3 p)
    {
        int best=0;float bestSq=float.MaxValue;
        for(int i=0;i<Points.Count;i++)
        {
            float sq=(p-Points[i]).sqrMagnitude;
            if(sq<bestSq){bestSq=sq;best=i;}
        }
        return best;
    }
    private PointNode BuildPointNode(int start,int count)
    {
        var node=new PointNode{start=start,count=count,min=Points[start],max=Points[start]};
        for(int i=start+1;i<start+count;i++){node.min=Vector3.Min(node.min,Points[i]);node.max=Vector3.Max(node.max,Points[i]);}
        // Leaf size partitions work only; it does not change query eligibility.
        if(count>16){int half=count/2;node.left=BuildPointNode(start,half);node.right=BuildPointNode(start+half,count-half);}
        return node;
    }
    private static float PointLowerBound(PointNode node,Vector3 p)
    {
        var closest=new Vector3(Mathf.Clamp(p.x,node.min.x,node.max.x),Mathf.Clamp(p.y,node.min.y,node.max.y),Mathf.Clamp(p.z,node.min.z,node.max.z));
        // Same rounded subtraction / square / sum as the original point test.
        // Component-wise clamping gives a conservative bound without epsilon.
        return (p-closest).sqrMagnitude;
    }
    private void SearchPointNode(PointNode node,Vector3 p,float lower,ref int best,ref float bestSq)
    {
        if(lower>bestSq)return; // Equality must remain eligible for earlier ties.
        if(node.left==null)
        {
            for(int i=node.start;i<node.start+node.count;i++)
            {
                float sq=(p-Points[i]).sqrMagnitude;
                if(sq<bestSq || sq==bestSq && i<best){bestSq=sq;best=i;}
            }
            return;
        }
        float l=PointLowerBound(node.left,p),r=PointLowerBound(node.right,p);
        if(l<=r){SearchPointNode(node.left,p,l,ref best,ref bestSq);SearchPointNode(node.right,p,r,ref best,ref bestSq);}
        else {SearchPointNode(node.right,p,r,ref best,ref bestSq);SearchPointNode(node.left,p,l,ref best,ref bestSq);}
    }

    // Frenet station of a world point: the plan-view foot on the two segments adjacent to the nearest sample, station interpolated
    // along the nearer one. A closed path wraps at the seam; an open one clamps at its ends. Twin: tools/gt_station_replay.py.
    public float ProjectToDistance(Vector3 p)
    {
        int n = Points != null ? Points.Count : 0;
        if (n == 0) return 0f;
        int best = FindNearestPointIndex(p);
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

    // Difference of the same interpolated points without first rounding both
    // world positions to Vector3. Short tangent windows far from the origin
    // otherwise lose their motion in the subtraction of large float values.
    public Vector3 GetDisplacementBetweenDistances(float start, float end)
    {
        if (Points == null || Points.Count < 2 || TotalLength <= 0f) return Vector3.zero;
        float da = Mathf.Repeat(start, TotalLength), db = Mathf.Repeat(end, TotalLength);
        int ia = Mathf.Clamp(FindSegmentIndex(da) - 1, 0, Points.Count - 2);
        int ib = Mathf.Clamp(FindSegmentIndex(db) - 1, 0, Points.Count - 2);
        float la = Distances[ia + 1] - Distances[ia], lb = Distances[ib + 1] - Distances[ib];
        float ta = la > 0f ? Mathf.Clamp01((da - Distances[ia]) / la) : 0f;
        float tb = lb > 0f ? Mathf.Clamp01((db - Distances[ib]) / lb) : 0f;
        Vector3 a0 = Points[ia], a1 = Points[ia + 1], b0 = Points[ib], b1 = Points[ib + 1];
        return new Vector3(
            (float)(((double)b0.x - a0.x) + tb * ((double)b1.x - b0.x) - ta * ((double)a1.x - a0.x)),
            (float)(((double)b0.y - a0.y) + tb * ((double)b1.y - b0.y) - ta * ((double)a1.y - a0.y)),
            (float)(((double)b0.z - a0.z) + tb * ((double)b1.z - b0.z) - ta * ((double)a1.z - a0.z)));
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
