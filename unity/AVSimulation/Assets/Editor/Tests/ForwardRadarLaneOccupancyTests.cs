using NUnit.Framework;
using UnityEngine;

public class ForwardRadarLaneOccupancyTests
{
    [TestCase(0f, 0f, true)]
    [TestCase(1.8001f, 0f, true)]
    [TestCase(-1.8001f, 0f, true)]
    [TestCase(2.7499f, 0f, true)]
    [TestCase(-2.7499f, 0f, true)]
    [TestCase(2.75f, 0f, false)]
    [TestCase(-2.75f, 0f, false)]
    [TestCase(3.6f, 0f, false)]
    [TestCase(3.6f, 3.6f, true)]
    public void OccupancyKeepsTheOldLaneUntilTheWholeBodyClears(float ego, float center, bool expected)
    {
        Assert.AreEqual(expected, AVBridge.BodyOverlapsLane(ego, center, 3.6f));
    }

    [TestCase(1.8001f, 3.6f, 3.6f, 0f)]
    [TestCase(-1.8001f, -3.6f, -3.6f, 0f)]
    [TestCase(2.75f, 3.6f, 3.6f, 3.6f)]
    [TestCase(-2.75f, -3.6f, -3.6f, 3.6f)]
    public void ConfidenceUsesTheSameOccupiedLaneRule(float ego, float selected, float physical, float expected)
    {
        Assert.AreEqual(expected, AVBridge.ForwardRadarLaneOffsetDelta(0f, selected, physical, ego, 0f, 3.6f));
    }

    [Test]
    public void SelectedLaneRemainsRelevantBeforeItsBodyOverlap()
    {
        Assert.AreEqual(0f, AVBridge.ForwardRadarLaneOffsetDelta(3.6f, 3.6f, 0f, 0f, 3.6f, 3.6f));
    }

    [Test]
    public void WithinLaneOffsetIsStillMeasured()
    {
        Assert.AreEqual(0.2f, AVBridge.ForwardRadarLaneOffsetDelta(0.2f, 3.6f, 3.6f, 1.81f, 0f, 3.6f));
    }

    [Test]
    public void MissingLaneWidthCannotClaimOccupancy()
    {
        Assert.IsFalse(AVBridge.BodyOverlapsLane(0f, 0f, 0f));
    }

    [TestCase(2.85f, 3f, true)]
    [TestCase(2.85f, -3f, true)]
    [TestCase(-2.85f, 3f, true)]
    [TestCase(-2.85f, -3f, true)]
    [TestCase(2.87f, 3f, false)]
    public void YawedBodyOccupiesTheOldLaneAfterAnAlignedBodyWouldClear(float offset, float yaw, bool expected)
    {
        Quaternion pose = Quaternion.Euler(0f, yaw, 0f);
        float extent = AVBridge.ProjectedBodyHalfWidth(pose * Vector3.right, pose * Vector3.forward, 0f);
        Assert.AreEqual(expected, AVBridge.BodyOverlapsLane(offset, 0f, 3.6f, extent));
    }

    [TestCase(0f)]
    [TestCase(37f)]
    [TestCase(-150f)]
    public void ProjectionUsesTheRoadFrame(float roadHeading)
    {
        Quaternion pose = Quaternion.Euler(0f, roadHeading + 3f, 0f);
        float extent = AVBridge.ProjectedBodyHalfWidth(pose * Vector3.right, pose * Vector3.forward, roadHeading);
        float expected = 0.95f * Mathf.Cos(3f * Mathf.Deg2Rad) + 2.215f * Mathf.Sin(3f * Mathf.Deg2Rad);
        Assert.AreEqual(expected, extent, 1e-5f);
    }

    [Test]
    public void RollUsesTheActualBodyAxes()
    {
        Quaternion pose = Quaternion.Euler(0f, 0f, 10f);
        float extent = AVBridge.ProjectedBodyHalfWidth(pose * Vector3.right, pose * Vector3.forward, 0f);
        Assert.AreEqual(0.95f * Mathf.Cos(10f * Mathf.Deg2Rad), extent, 1e-5f);
    }
}
