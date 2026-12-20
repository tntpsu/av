using NUnit.Framework;

public class LaneTrafficTableTests
{
    [Test]
    public void ClosestLeaderKeepsItsOwnSpeedAndDesiredSpeed() {
        var table = new LaneTrafficTable(3);
        table.Consider(2, 20f, 7.5f, 9f, true);
        table.Consider(2, 30f, 14.8f, 15f, true);
        Assert.AreEqual(20f, table.LeaderGap[2]);
        Assert.AreEqual(7.5f, table.LeaderSpeed[2]);
        Assert.AreEqual(9f, table.LeaderDesired[2]);
        table.Consider(2, 5f, 6f, 7f, true);
        Assert.AreEqual(5f, table.LeaderGap[2]);
        Assert.AreEqual(6f, table.LeaderSpeed[2]);
        Assert.AreEqual(7f, table.LeaderDesired[2]);
        Assert.AreEqual(1, table.DesiredSpeedSchema);
    }

    [Test]
    public void CurrentRearSpeedAndDriverPreferenceAreDistinctAndPaired() {
        var table = new LaneTrafficTable(3);
        table.Consider(2, -50f, 14.8f, 15f, true);
        table.Consider(2, -70f, 8f, 9f, true);
        table.Consider(1, 20f, 7.5f, 7.5f, true);
        Assert.AreEqual(50f, table.FollowerGap[2]);
        Assert.AreEqual(14.8f, table.FollowerSpeed[2]);
        Assert.AreEqual(15f, table.FollowerDesired[2]);
        Assert.AreEqual(7.5f, table.LeaderDesired[1]);
        Assert.AreEqual(-1f, table.LeaderDesired[2]);
    }

    [Test]
    public void EmptyLanesUseUnknownSentinelAndZeroPreferenceIsObserved() {
        var table = new LaneTrafficTable(3);
        Assert.AreEqual(-1f, table.FollowerDesired[2]);
        Assert.AreEqual(-1f, table.FollowerSpeed[2]);
        table.Consider(2, -20f, 0f, 0f, true);
        Assert.AreEqual(0f, table.FollowerDesired[2]);
        Assert.AreEqual(1, table.DesiredSpeedSchema);
    }

    [Test]
    public void UnsupportedPreferenceRetainsMeasuredTrafficAndLegacySchema() {
        var scripted = new LaneTrafficTable(3);
        scripted.Consider(2, -30f, 14f, 15f, false);
        Assert.AreEqual(0, scripted.DesiredSpeedSchema);
        Assert.AreEqual(30f, scripted.FollowerGap[2]);
        Assert.AreEqual(14f, scripted.FollowerSpeed[2]);
        var unknown = new LaneTrafficTable(3);
        unknown.Consider(2, -35f, 14f, float.NaN, true);
        Assert.AreEqual(0, unknown.DesiredSpeedSchema);
        Assert.AreEqual(35f, unknown.FollowerGap[2]);
        Assert.AreEqual(14f, unknown.FollowerSpeed[2]);
        Assert.AreEqual(-1f, unknown.FollowerDesired[2]);
    }
}
