using System;
using System.Collections.Generic;
using System.Reflection;
using NUnit.Framework;
using UnityEngine;

// Legacy formulas are retained here as the independent pre-optimization oracle.
public class NativePointIndexParityTests
{
    static TrackPath PathOf(List<Vector3> p)
    {
        var d=new List<float>();var speed=new List<float>();float total=0f;
        for(int i=0;i<p.Count;i++){if(i>0)total+=Vector3.Distance(p[i-1],p[i]);d.Add(total);speed.Add(12f);}
        return new TrackPath(p,d,speed);
    }
    static int Linear(TrackPath path,Vector3 p)
    {
        int best=0;float sqBest=float.MaxValue;
        for(int i=0;i<path.Points.Count;i++){float sq=(p-path.Points[i]).sqrMagnitude;if(sq<sqBest){sqBest=sq;best=i;}}
        return best;
    }
    static float Foot(TrackPath path,Vector3 p,int a,int b,out float station)
    {
        float ax=path.Points[a].x,az=path.Points[a].z;
        float abx=path.Points[b].x-ax,abz=path.Points[b].z-az;
        float den=abx*abx+abz*abz;
        float u=den>1e-12f?Mathf.Clamp01(((p.x-ax)*abx+(p.z-az)*abz)/den):0f;
        float fx=ax+u*abx-p.x,fz=az+u*abz-p.z;
        station=path.Distances[a]+u*(path.Distances[b]-path.Distances[a]);return fx*fx+fz*fz;
    }
    static float LegacyStation(TrackPath path,Vector3 p)
    {
        int n=path.Points!=null?path.Points.Count:0;if(n==0)return 0f;
        int best=Linear(path,p);if(n<2||path.TotalLength<=0f)return path.Distances[best];
        int pa,pb,na,nb;
        if(path.IsClosed){pa=best==0?n-2:best-1;pb=best==0?n-1:best;na=best==n-1?0:best;nb=best==n-1?1:best+1;}
        else{pa=Mathf.Clamp(best-1,0,n-2);pb=Mathf.Clamp(best,1,n-1);na=Mathf.Clamp(best,0,n-2);nb=Mathf.Clamp(best+1,1,n-1);}
        float sPrev,sNext;float dPrev=Foot(path,p,pa,pb,out sPrev),dNext=Foot(path,p,na,nb,out sNext);
        float s=dPrev<=dNext?sPrev:sNext;return path.IsClosed?Mathf.Repeat(s,path.TotalLength):Mathf.Clamp(s,0f,path.TotalLength-.001f);
    }
    static void SameFloat(float expected,float actual,string label)
    {
        Assert.AreEqual(BitConverter.ToInt32(BitConverter.GetBytes(expected),0),BitConverter.ToInt32(BitConverter.GetBytes(actual),0),label);
    }
    static void Compare(TrackPath path,Vector3 p)
    {
        Assert.AreEqual(Linear(path,p),path.FindNearestPointIndex(p),"Nearest index / first tie differs");
        SameFloat(LegacyStation(path,p),path.ProjectToDistance(p),"Projected station bits differ");
    }

    [TestCase(0)][TestCase(1)][TestCase(2)][TestCase(3)]
    public void OriginalSamplesAndStationBitsSurviveCurvesGradesCrossingsAndLargePlacement(int kind)
    {
        var points=new List<Vector3>();
        for(int i=0;i<513;i++)
        {
            float t=i*.03125f;
            Vector3 p=kind==0?new Vector3(i*.6f,3f,i*.8f):kind==1?new Vector3(10*Mathf.Sin(t),2*Mathf.Cos(t),10*Mathf.Sin(2*t)):
                kind==2?new Vector3(10000f+i*.25f,300f+Mathf.Sin(t),20000f+i*.75f):new Vector3(4*Mathf.Cos(t),0,4*Mathf.Sin(t));
            points.Add(p);
        }
        if(kind==3)points[points.Count-1]=points[0];
        var path=PathOf(points);var rng=new System.Random(20261219+kind);
        for(int i=0;i<2500;i++)
        {
            int j=rng.Next(points.Count);var p=points[j]+new Vector3((float)(rng.NextDouble()*8-4),(float)(rng.NextDouble()*2-1),(float)(rng.NextDouble()*8-4));
            Compare(path,p);
            if(i%20==0)Compare(path,Vector3.Lerp(points[j],points[(j+1)%points.Count],.5f));
        }
    }
    [Test]
    public void Actual8001SampleAuthoredRootPreservesEveryQueriedBit()
    {
        var cfg=TrackLoader.LoadFromText("name: point_parity\nlanes: 3\nlane_width_m: 3.6\nroad_width: 10.8\nstart_x: 17\nstart_y: 2\nstart_z: -25\noffset_x: 3\noffset_y: 1\noffset_z: 7\nstart_heading_deg: 37\nloop: false\nsegments:\n- type: straight\n  length: 8000\n");
        var path=TrackBuilder.BuildPath(cfg,new Vector3(cfg.offsetX,cfg.offsetY,cfg.offsetZ));Assert.AreEqual(8001,path.Points.Count);
        for(int i=0;i<path.Points.Count;i+=17){Compare(path,path.Points[i]);Compare(path,path.Points[i]+new Vector3(1.8f,.3f,-2.4f));}
        Compare(path,path.Points[0]-Vector3.forward*100f);Compare(path,path.Points[path.Points.Count-1]+Vector3.forward*100f);
    }
    [Test]
    public void EqualLowerBoundsCannotPruneTheEarlierOriginalTie()
    {
        var p=new List<Vector3>();for(int i=0;i<32;i++)p.Add(Vector3.right);
        p.Add(new Vector3(0,10,0));p.Add(new Vector3(0,-10,0));for(int i=34;i<64;i++)p.Add(Vector3.left);
        var path=PathOf(p);Assert.AreEqual(0,path.FindNearestPointIndex(Vector3.zero));Compare(path,Vector3.zero);
    }
    [Test]
    public void InPlaceEditInvalidatesAfterEnumeratorEndWithoutCountChange()
    {
        var p=new List<Vector3>();for(int i=0;i<64;i++)p.Add(new Vector3(0,0,i));var path=PathOf(p);var q=new Vector3(3,1,30);
        for(int i=0;i<100;i++)Assert.AreEqual(30,path.FindNearestPointIndex(q));
        p[60]=q;Assert.AreEqual(60,path.FindNearestPointIndex(q));Compare(path,q);
        p[60]=new Vector3(0,0,60);Assert.AreEqual(30,path.FindNearestPointIndex(q));Compare(path,q);
    }
    [Test]
    public void GrowthReorderRemovalAndEmptyRefillRetainLiveListSemantics()
    {
        var p=new List<Vector3>();for(int i=0;i<40;i++)p.Add(new Vector3(0,0,i));var path=PathOf(p);var q=new Vector3(2,1,20);
        Assert.AreEqual(Linear(path,q),path.FindNearestPointIndex(q));p.Add(q);Assert.AreEqual(Linear(path,q),path.FindNearestPointIndex(q));
        p.Reverse();Assert.AreEqual(Linear(path,q),path.FindNearestPointIndex(q));p.RemoveAt(0);Assert.AreEqual(Linear(path,q),path.FindNearestPointIndex(q));
        p.Clear();Assert.AreEqual(0,path.FindNearestPointIndex(q));p.Add(Vector3.zero);p.Add(q);Assert.AreEqual(1,path.FindNearestPointIndex(q));
    }
    [Test]
    public void EmptySingleAndUnsupportedNonFiniteInputsPreserveLegacyResults()
    {
        Compare(PathOf(new List<Vector3>()),Vector3.zero);Compare(PathOf(new List<Vector3>{Vector3.one}),Vector3.zero);
        var path=PathOf(new List<Vector3>{Vector3.zero,Vector3.right,new Vector3(1,0,1),Vector3.forward});
        foreach(var p in new[]{new Vector3(float.NaN,0,0),new Vector3(float.PositiveInfinity,0,0),new Vector3(float.MaxValue,0,-float.MaxValue)})Compare(path,p);
        path.Points[1]=new Vector3(float.NaN,0,0);Compare(path,new Vector3(.7f,0,.7f));
        path.Points[1]=Vector3.right;Compare(path,new Vector3(.7f,0,.7f));
    }
    [Test]
    public void ReporterSampleAndContinuousArmsKeepTheirSeparateOriginalDefinitions()
    {
        var road=new GameObject("point-parity-road");var owner=new GameObject("point-parity-reporter");
        try
        {
            var cfg=TrackLoader.LoadFromText("name: parity\nlanes: 3\nroad_width: 10.8\nsegments:\n- type: straight\n  length: 200\n");
            var path=TrackBuilder.BuildPath(cfg,Vector3.zero);var rg=road.AddComponent<RoadGenerator>();rg.generateOnStart=false;rg.SetConnectedReportingPath(path,cfg);
            var gt=owner.AddComponent<GroundTruthReporter>();typeof(GroundTruthReporter).GetField("roadGenerator",BindingFlags.Instance|BindingFlags.NonPublic).SetValue(gt,rg);
            var method=typeof(GroundTruthReporter).GetMethod("FindTOnPath",BindingFlags.Instance|BindingFlags.NonPublic);
            for(int i=0;i<100;i++)
            {
                var p=new Vector3(2.4f,.3f,i+.37f);
                SameFloat(path.Distances[Linear(path,p)]/path.TotalLength,(float)method.Invoke(gt,new object[]{p,false}),"Sample arm differs");
                SameFloat(LegacyStation(path,p)/path.TotalLength,(float)method.Invoke(gt,new object[]{p,true}),"Continuous arm differs");
            }
        }
        finally{UnityEngine.Object.DestroyImmediate(owner);UnityEngine.Object.DestroyImmediate(road);}
    }
}
