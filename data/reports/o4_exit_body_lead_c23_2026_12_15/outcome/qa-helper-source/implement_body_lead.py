from pathlib import Path
import shutil,uuid
D=Path(__file__).resolve().parent;C=(D/'repo').resolve()
p=C/'behavior/coordinated_prediction.py';s=p.read_text()
needle='NATIVE_RADAR_MIN_ARC_AHEAD_M = 1.0\n';assert s.count(needle)==1;s=s.replace(needle,needle+'NATIVE_EGO_HALF_WIDTH_M = 0.95\n')
s=s.replace('Both\n    physical and selected lanes are candidates.', 'Both\n    body-occupied and selected lanes are candidates.')
old='''    physical = max(0, min(lane_count-1, round(offset/lane_width+(lane_count-1)/2)))
    front = min((a for a in actors if a.station_m > station and a.lane in (physical,target_lane)),
                key=lambda a:a.station_m, default=None)
'''
new='''    front = min((a for a in actors if a.station_m > station and
                 (a.lane == target_lane or
                  abs(offset-lane_center_offset(a.lane,lane_count,lane_width))
                  < lane_width/2 + NATIVE_EGO_HALF_WIDTH_M)),
                key=lambda a:a.station_m, default=None)
'''
assert s.count(old)==1;s=s.replace(old,new);compile(s,str(p),'exec');p.write_text(s)
p=C/'unity/AVSimulation/Assets/Scripts/AVBridge.cs';s=p.read_text()
needle='    private LeadVehicle SelectForwardRadarCandidate()\n';assert s.count(needle)==1
helper='''    public static bool BodyOverlapsLane(float egoOffset, float laneCenter, float laneWidth)
    {
        return laneWidth > 0f && Mathf.Abs(egoOffset - laneCenter) < laneWidth * 0.5f + EgoHalfWidthM;
    }

    public static float ForwardRadarLaneOffsetDelta(float leadOffset, float selectedOffset,
        float physicalOffset, float egoOffset, float leadLaneCenter, float laneWidth)
    {
        float delta = Mathf.Min(Mathf.Abs(leadOffset - selectedOffset), Mathf.Abs(leadOffset - physicalOffset));
        if (BodyOverlapsLane(egoOffset, leadLaneCenter, laneWidth))
            delta = Mathf.Min(delta, Mathf.Abs(leadOffset - leadLaneCenter));
        return delta;
    }

'''
s=s.replace(needle,helper+needle)
old='''        int physLane = -1;
        float h1, h2, h3, egoOff, egoArc;
        if (groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(carTx.position, fwd, out h1, out h2, out h3, out egoOff, out egoArc))
        {
            int n = Mathf.Max(1, groundTruthReporter.GetLaneCount()); float w = Mathf.Max(0.1f, groundTruthReporter.GetLaneWidthMeters());
            physLane = Mathf.Clamp(Mathf.RoundToInt(egoOff / w + (n - 1) * 0.5f), 0, n - 1);
        }
'''
new='''        float h1, h2, h3, egoOff, egoArc;
        bool egoFrameValid = groundTruthReporter.TryGetRoadFrameMetricsAtWorldPosition(carTx.position, fwd, out h1, out h2, out h3, out egoOff, out egoArc);
        int laneCount = Mathf.Max(1, groundTruthReporter.GetLaneCount());
        float laneWidth = Mathf.Max(0.1f, groundTruthReporter.GetLaneWidthMeters());
'''
assert s.count(old)==1;s=s.replace(old,new)
old='''            if ((lane == egoLane || lane == physLane) && d < dLane) { dLane = d; bestLane = a; }
'''
new='''            bool bodyLane = egoFrameValid && lane >= 0 && lane < laneCount &&
                BodyOverlapsLane(egoOff, groundTruthReporter.GetLaneCenterOffsetForLane(lane), laneWidth);
            if ((lane == egoLane || bodyLane) && d < dLane) { dLane = d; bestLane = a; }
'''
assert s.count(old)==1;s=s.replace(old,new)
old='''                // Phase 3 (2026-11-12): the scale is ONE lane width (== roadWidth/2 bit for bit on two-lane roads), and during a lane change
                // a lead in the car's PHYSICAL lane counts as same-lane too (the selected lane is the planner's target), so the ACC keeps
                // the old lead until the car has crossed the divider and picks up the new lane's lead at once.
'''
new='''                // A lane still occupied by our body remains relevant after the
                // centre crosses the divider. Use the same body-overlap rule as
                // candidate selection and retain the selected-lane association.
'''
assert s.count(old)==1;s=s.replace(old,new)
old='''                float laneDelta = Mathf.Min(Mathf.Abs(leadRoadLateralOffset - expectedLaneOffset), Mathf.Abs(leadRoadLateralOffset - physicalLaneOffset));
'''
new='''                int leadLane = groundTruthReporter.GetLaneIndexAtOffset(leadRoadLateralOffset);
                float leadLaneCenter = groundTruthReporter.GetLaneCenterOffsetForLane(leadLane);
                float laneDelta = ForwardRadarLaneOffsetDelta(leadRoadLateralOffset, expectedLaneOffset,
                    physicalLaneOffset, egoRoadLateralOffset, leadLaneCenter, laneWidth);
'''
assert s.count(old)==1;s=s.replace(old,new);p.write_text(s)
shutil.copyfile(D/'test_body_lead_radar.py',C/'tests/test_body_lead_radar.py')
test=C/'unity/AVSimulation/Assets/Editor/Tests/ForwardRadarLaneOccupancyTests.cs'
test.write_text('''using NUnit.Framework;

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
}
''')
Path(str(test)+'.meta').write_text('fileFormatVersion: 2\nguid: '+uuid.uuid4().hex+'\n')
print('IMPLEMENTED_NATIVE_AND_PREDICTED_BODY_LEAD_ASSOCIATION')
