from pathlib import Path
import math, shutil

D = Path(__file__).resolve().parent
C = (D / 'repo').resolve()
old = D / 'artifacts/intermediate-axis-player'
assert not old.exists()
(D / 'artifacts/private-player').rename(old)

p = C / 'behavior/coordinated_prediction.py'
s = p.read_text().replace('NATIVE_EGO_HALF_WIDTH_M = 0.95\n',
    'NATIVE_EGO_HALF_WIDTH_M = 0.95\nNATIVE_EGO_HALF_LENGTH_M = 4.43 / 2\n')
needle = '    front = min((a for a in actors if a.station_m > station and\n'
assert s.count(needle) == 1
s = s.replace(needle, '    body_half_width = (NATIVE_EGO_HALF_WIDTH_M * abs(math.cos(heading))\n'
    '                       + NATIVE_EGO_HALF_LENGTH_M * abs(math.sin(heading)))\n' + needle)
s = s.replace('< lane_width/2 + NATIVE_EGO_HALF_WIDTH_M)),', '< lane_width/2 + body_half_width)),')
compile(s, str(p), 'exec')
p.write_text(s)

p = C / 'unity/AVSimulation/Assets/Scripts/AVBridge.cs'
s = p.read_text()
old = '''    /// <summary>Phase 4 (2026-11-14): the forward radar's candidate among N actors — a collided actor first, else the nearest ahead in the ego's physical
    /// or target lane, else the nearest ahead anywhere (a single-actor track reproduces the pre-Phase-4 behaviour: that actor, whatever its lane).</summary>
    public static bool BodyOverlapsLane(float egoOffset, float laneCenter, float laneWidth)
'''
new = '''    // Project the existing rectangular plan-view footprint onto road-right.
    // Native pose includes yaw/roll; the straight-level predictor uses its 2D yaw.
    public static float ProjectedBodyHalfWidth(Vector3 egoRight, Vector3 egoForward, float roadHeadingDeg)
    {
        float heading = roadHeadingDeg * Mathf.Deg2Rad;
        Vector3 roadRight = new Vector3(Mathf.Cos(heading), 0f, -Mathf.Sin(heading));
        return EgoHalfWidthM * Mathf.Abs(Vector3.Dot(egoRight, roadRight)) +
            TrafficBumperOffsetM * 0.5f * Mathf.Abs(Vector3.Dot(egoForward, roadRight));
    }

    public static bool BodyOverlapsLane(float egoOffset, float laneCenter, float laneWidth,
        float bodyHalfWidth = EgoHalfWidthM)
'''
assert s.count(old) == 1
s = s.replace(old, new)
s = s.replace('laneWidth * 0.5f + EgoHalfWidthM;', 'laneWidth * 0.5f + bodyHalfWidth;', 1)
s = s.replace('float physicalOffset, float egoOffset, float leadLaneCenter, float laneWidth)\n',
    'float physicalOffset, float egoOffset, float leadLaneCenter, float laneWidth,\n'
    '        float bodyHalfWidth = EgoHalfWidthM)\n', 1)
s = s.replace('BodyOverlapsLane(egoOffset, leadLaneCenter, laneWidth))',
              'BodyOverlapsLane(egoOffset, leadLaneCenter, laneWidth, bodyHalfWidth))', 1)
needle = '    private LeadVehicle SelectForwardRadarCandidate()\n'
s = s.replace(needle, "    /// <summary>Collided actor first, then nearest ahead in a body-occupied or selected lane,\n"
    "    /// else nearest ahead anywhere. Visibility is applied after selection.</summary>\n" + needle)
needle = '        LeadVehicle bestLane = null, bestAny = null; float dLane = float.MaxValue, dAny = float.MaxValue;\n'
assert s.count(needle) == 1
s = s.replace(needle, '        float bodyHalfWidth = ProjectedBodyHalfWidth(carTx.right, fwd, h1);\n' + needle)
s = s.replace('BodyOverlapsLane(egoOff, groundTruthReporter.GetLaneCenterOffsetForLane(lane), laneWidth);',
    'BodyOverlapsLane(egoOff, groundTruthReporter.GetLaneCenterOffsetForLane(lane), laneWidth, bodyHalfWidth);')
s = s.replace('physicalLaneOffset, egoRoadLateralOffset, leadLaneCenter, laneWidth);',
    'physicalLaneOffset, egoRoadLateralOffset, leadLaneCenter, laneWidth,\n'
    '                    ProjectedBodyHalfWidth(carTx.right, egoForward, egoRoadHeadingDeg));')
p.write_text(s)

p = C / 'tests/test_body_lead_radar.py'
s = p.read_text().replace('(-1.8001,0.)])', '(-1.8001,0.),(2.85,math.radians(3.))])')
compile(s, str(p), 'exec')
p.write_text(s)
shutil.copyfile(p, D / p.name)

p = C / 'unity/AVSimulation/Assets/Editor/Tests/ForwardRadarLaneOccupancyTests.cs'
s = p.read_text().replace('using NUnit.Framework;', 'using NUnit.Framework;\nusing UnityEngine;')
extra = '''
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
'''
assert s.endswith('}\n')
p.write_text(s[:-2] + extra + '}\n')
print('ROTATED_FOOTPRINT_IMPLEMENTED; intermediate axis-only player retained')
