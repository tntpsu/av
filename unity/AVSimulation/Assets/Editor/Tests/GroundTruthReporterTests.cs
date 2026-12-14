using NUnit.Framework;
using UnityEngine;
using System.Collections.Generic;

public class GroundTruthReporterTests
{
    static TrackPath PrecisionPath(Vector3 shift)
    {
        return new TrackPath(new List<Vector3> {shift, shift + new Vector3(1,0,1), shift + new Vector3(2,0,3)},
            new List<float> {0,1,2}, new List<float> {12,12,12});
    }

    [Test]
    public void ShortDisplacementPreservesSubMillimetreMotionAtLargeWorldCoordinates()
    {
        var path = PrecisionPath(new Vector3(500,0,600));
        float start=.001f, end=.002f;
        var expected = new Vector3(end-start,0,end-start);
        var stable = path.GetDisplacementBetweenDistances(start,end);
        Assert.Less(Vector3.Distance(stable,expected),1e-8f);
        var rounded = path.GetPointAtDistance(end)-path.GetPointAtDistance(start);
        Assert.Greater(Vector3.Distance(rounded,expected),1e-6f);
    }

    [TestCase(.1f,.2f)]
    [TestCase(.9f,1.1f)]
    [TestCase(1.5f,1.7f)]
    public void LocalDisplacementIsTranslationInvariantWithinAndAcrossSegments(float start,float end)
    {
        var local = PrecisionPath(Vector3.zero).GetDisplacementBetweenDistances(start,end);
        var world = PrecisionPath(new Vector3(10000,300,20000)).GetDisplacementBetweenDistances(start,end);
        Assert.Less(Vector3.Distance(local,world),1e-7f);
        var ordinary = PrecisionPath(Vector3.zero);
        Assert.Less(Vector3.Distance(local, ordinary.GetPointAtDistance(end)-ordinary.GetPointAtDistance(start)),2e-7f);
    }

    [Test]
    public void DisplacementKeepsExistingClosedPathWrapSemantics()
    {
        var path = new TrackPath(new List<Vector3> {Vector3.zero,Vector3.right,new Vector3(1,0,1),Vector3.forward,Vector3.zero},
            new List<float> {0,1,2,3,4},new List<float> {12,12,12,12,12});
        Assert.Less(Vector3.Distance(path.GetDisplacementBetweenDistances(3.9f,.1f),new Vector3(.1f,0,-.1f)),2e-7f);
    }

    [Test]
    public void GetLaneCenterPosition_OffsetsRightAndLeft()
    {
        Vector3 roadCenter = Vector3.zero;
        Vector3 roadDirection = Vector3.forward;
        float roadWidth = 7.2f;

        Vector3 rightLane = GroundTruthReporter.GetLaneCenterPosition(
            roadCenter, roadDirection, roadWidth, 1
        );
        Vector3 leftLane = GroundTruthReporter.GetLaneCenterPosition(
            roadCenter, roadDirection, roadWidth, 0
        );

        Assert.AreEqual(1.8f, rightLane.x, 1e-4f);
        Assert.AreEqual(-1.8f, leftLane.x, 1e-4f);
    }
}
