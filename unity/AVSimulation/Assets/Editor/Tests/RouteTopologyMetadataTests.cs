using NUnit.Framework;

public class RouteTopologyMetadataTests
{
    private const string Header = "name: original\nlanes: 3\nlane_width_m: 3.6\nroad_width: 10.8\nego_lane: 0\nlane_change_permitted: true\n";
    private const string Segments = "segments:\n  - type: straight\n    length: 1000\n  - type: arc\n    radius: 500\n    angle_deg: 30\n    direction: left\n";
    // The old parser trims indentation; these nested keys used to overwrite the root.
    private const string Metadata = "route_topology:\n  schema_version: road_topology_v1\n  roads:\n    branch:\n      name: poison\n      lanes: 99\n      ego_lane: 42\n      speed_limit: 1\n      segments:\n        - type: straight\n          length: 99999\n      traffic_actors:\n        - enabled: true\n          speed_mps: 100\n";

    [TestCase(0)]
    [TestCase(1)]
    [TestCase(2)]
    public void MetadataPositionCannotChangeRenderedRoot(int position)
    {
        string yaml = position == 0 ? Metadata + Header + Segments :
                      position == 1 ? Header + Metadata + Segments : Header + Segments + Metadata;
        var baseline = TrackLoader.LoadFromText(Header + Segments);
        var actual = TrackLoader.LoadFromText(yaml);
        Assert.AreEqual(baseline.name, actual.name);
        Assert.AreEqual(baseline.lanes, actual.lanes);
        Assert.AreEqual(baseline.egoLane, actual.egoLane);
        Assert.AreEqual(baseline.speedLimit, actual.speedLimit);
        Assert.AreEqual(baseline.trafficActors.Count, actual.trafficActors.Count);
        Assert.AreEqual(2, actual.segments.Count);
        Assert.AreEqual(baseline.segments[0].length, actual.segments[0].length);
        Assert.AreEqual(baseline.segments[1].radius, actual.segments[1].radius);
        Assert.AreEqual(baseline.segments[1].angleDeg, actual.segments[1].angleDeg);
    }

    [Test]
    public void CommentsAndBlankLinesInsideMetadataDoNotEndTheNamespace()
    {
        var config = TrackLoader.LoadFromText(Header + Metadata.Replace("  roads:", "\n# comment\n  roads:") + Segments);
        Assert.AreEqual("original", config.name);
        Assert.AreEqual(3, config.lanes);
        Assert.AreEqual(2, config.segments.Count);
    }
}
