using System;
using NUnit.Framework;
using UnityEngine;

public class ResponseNoRequestControlTests
{
    private static TrackConfig World() => new TrackConfig {
        lanes = 3, egoLane = 1, laneChangePermitted = true, driverSignalProbeLane = -1
    };
    private static ResponseNoRequestControl Guard() => ResponseNoRequestControl.Create(
        "1", World(), false, "mainline", new string('a', 64), true);

    [Test]
    public void DisabledIsNotAnAuthorityAndExplicitLockAllowsOnlyOriginalLaneCommands()
    {
        Assert.IsNull(ResponseNoRequestControl.Create(null, null, false, null, null, false));
        var guard = Guard();
        foreach (int lane in new[] { -1, 1 })
            Assert.DoesNotThrow(() => guard.RequireCommand(new ControlCommand { target_lane_index = lane }));
        Assert.DoesNotThrow(() => guard.RequireCommand(new ControlCommand {
            target_lane_index = 1, route_road_id = "mainline", route_track_sha256 = new string('a', 64),
            steering = .1f, throttle = .3f, brake = .2f, feedback_deadline_enabled = true, feedback_deadline_physics_s = 10
        }));
    }

    [TestCase("flag")] [TestCase("permission")] [TestCase("probe")] [TestCase("origin")]
    [TestCase("single")] [TestCase("roadRule")] [TestCase("branch")] [TestCase("road")] [TestCase("hash")]
    public void InvalidStartupCannotAdmitTheReactiveWorld(string fault)
    {
        var world = World(); string flag = "1", road = "mainline", hash = new string('a', 64); bool root = true, permission = false;
        if (fault == "flag") flag = "true";
        if (fault == "permission") permission = true;
        if (fault == "probe") world.driverSignalProbeLane = 2;
        if (fault == "origin") world.egoLane = -1;
        if (fault == "single") world.lanes = 1;
        if (fault == "roadRule") world.laneChangePermitted = false;
        if (fault == "branch") root = false;
        if (fault == "road") road = "";
        if (fault == "hash") hash = new string('a', 63);
        Assert.Throws<ArgumentException>(() => ResponseNoRequestControl.Create(flag, world, permission, road, hash, root));
    }

    [TestCase("left")] [TestCase("right")] [TestCase("invalidTarget")]
    [TestCase("signal")] [TestCase("unlitTarget")] [TestCase("side")] [TestCase("hold")]
    [TestCase("branch")] [TestCase("world")] [TestCase("connection")] [TestCase("qualification")]
    [TestCase("epoch")] [TestCase("gt")] [TestCase("teleport")]
    public void EveryManeuverOrAlternativeOwnerIsRejectedBeforeApplication(string fault)
    {
        var command = new ControlCommand { target_lane_index = 1 };
        if (fault == "left") command.target_lane_index = 0;
        if (fault == "right") command.target_lane_index = 2;
        if (fault == "invalidTarget") command.target_lane_index = -2;
        if (fault == "signal") command.indication_enabled = true;
        if (fault == "unlitTarget") command.indication_target_lane = 2;
        if (fault == "side") command.indication_side = 1;
        if (fault == "hold") command.indication_hold_applied = true;
        if (fault == "branch") command.route_road_id = "exit";
        if (fault == "world") { command.route_road_id = "mainline"; command.route_track_sha256 = new string('b', 64); }
        if (fault == "connection") command.route_connection_id = "exit-connection";
        if (fault == "qualification") command.response_qualification_sha256 = new string('a', 64);
        if (fault == "epoch") command.response_path_epoch = "new-owner";
        if (fault == "gt") command.ground_truth_mode = true;
        if (fault == "teleport") command.randomize_start = true;
        Assert.Throws<ArgumentException>(() => Guard().RequireCommand(command));
    }

    [Test]
    public void ActualCarBoundaryRejectsDirectSignalInjectionWithoutChangingThePreviousCommand()
    {
        var go = new GameObject("no-request-car"); go.SetActive(false);
        try {
            var car = go.AddComponent<CarController>();
            car.BindResponseNoRequestControl(Guard());
            car.SetAVControls(.1f, .3f, .2f, "original", 1, 10);
            Assert.Throws<ArgumentException>(() => car.SetAVControls(.9f, .9f, .9f, "foreign", 2, 100,
                true, 2, 1, 3));
            foreach (var pair in new[] { ("avSteering", .1f), ("avThrottle", .3f), ("avBrake", .2f) })
                Assert.AreEqual(pair.Item2, (float)typeof(CarController).GetField(pair.Item1,
                    System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance).GetValue(car));
            Assert.IsFalse(car.AppliedIndication.EverRequested);
            Assert.Throws<ArgumentException>(() => car.BindResponseNoRequestControl(null));
        }
        finally { UnityEngine.Object.DestroyImmediate(go); }
    }

    [Test]
    public void ActualReporterCannotSelectAnotherLaneOrUnbindTheLock()
    {
        var go = new GameObject("no-request-reporter"); go.SetActive(false);
        try {
            var reporter = go.AddComponent<GroundTruthReporter>();
            reporter.laneCount = 3; reporter.configuredEgoLane = 1;
            reporter.BindResponseNoRequestControl(Guard());
            reporter.SetSelectedLane(1);
            Assert.Throws<ArgumentException>(() => reporter.SetSelectedLane(2));
            Assert.Throws<ArgumentException>(() => reporter.SetSelectedLane(-1));
            Assert.AreEqual(1, reporter.GetSelectedLaneIndex());
            Assert.Throws<ArgumentException>(() => reporter.BindResponseNoRequestControl(null));
        }
        finally { UnityEngine.Object.DestroyImmediate(go); }
    }

    [Test]
    public void DefaultBridgeStartupDoesNotReadAnUninstalledConnectedRuntime()
    {
        string old = Environment.GetEnvironmentVariable(ResponseNoRequestControl.EnvironmentName);
        var road = new GameObject("no-request-default-road"); var go = new GameObject("no-request-default-bridge");
        try {
            Environment.SetEnvironmentVariable(ResponseNoRequestControl.EnvironmentName, null);
            var generator = road.AddComponent<RoadGenerator>(); generator.generateOnStart = false;
            typeof(RoadGenerator).GetField("activeTrackConfig", System.Reflection.BindingFlags.NonPublic |
                System.Reflection.BindingFlags.Instance).SetValue(generator, World());
            road.AddComponent<ConnectedRoadRuntime>(); // present, but no manifest installed
            var bridge = go.AddComponent<AVBridge>();
            typeof(AVBridge).GetMethod("SpawnLeadVehicle", System.Reflection.BindingFlags.NonPublic |
                System.Reflection.BindingFlags.Instance).Invoke(bridge, null);
            Assert.AreEqual(0, bridge.trafficActors.Count);
        }
        finally {
            Environment.SetEnvironmentVariable(ResponseNoRequestControl.EnvironmentName, old);
            UnityEngine.Object.DestroyImmediate(go); UnityEngine.Object.DestroyImmediate(road);
        }
    }


    private static AppliedIndicationPacket Packet(AppliedLaneIndication source, double time = 10, int frame = 500)
        => JsonUtility.FromJson<AppliedIndicationPacket>(source.Snapshot(time, frame));

    [TestCase(true, true, 10.0, true)]
    [TestCase(false, true, 10.0, false)]
    [TestCase(true, false, 10.0, false)]
    [TestCase(true, true, 12.1, false)]
    public void InactiveHistoryUsesOriginalCopyPhysicsOwnerAndNeverRequestsASignal(bool available, bool owns, double time, bool accepted)
    {
        var source = new AppliedLaneIndication();
        source.Receive(false, -1, 0, "actual-control-session", 7, 12, 3);
        source.CopyInput(owns);
        source.UsePhysics(available, time, 500, observeInactiveControlSource:true);
        var p = Packet(source, time);
        Assert.IsFalse(source.EverRequested); Assert.IsFalse(source.Probe);
        Assert.AreEqual("actual-control-session", p.trace_session); Assert.AreEqual(7, p.trace_seq);
        Assert.AreEqual(12, p.feedback_deadline_physics_s); Assert.AreEqual(accepted, p.accepted);
        Assert.AreEqual(accepted, p.source_fresh); Assert.AreEqual(time, p.physics_time_s);
        Assert.AreEqual(-1, p.target_lane); Assert.AreEqual(0, p.side);
        Assert.AreEqual(-1, p.episode_start_physics_s); Assert.AreEqual(0, p.state_change_physics_s);
        Assert.AreEqual(0, p.last_event_seq); Assert.AreEqual(0, p.events.Count);
    }

    [Test]
    public void InactiveSourceDoesNotInventACommandOrChangeTheDefaultPath()
    {
        var startup = new AppliedLaneIndication();
        startup.CopyInput(true); startup.UsePhysics(true, 1, 50, observeInactiveControlSource:true);
        var p = Packet(startup, 1, 50);
        Assert.AreEqual("", p.trace_session); Assert.AreEqual(0, p.trace_seq);
        Assert.AreEqual(-1, p.feedback_deadline_physics_s); Assert.IsFalse(p.accepted); Assert.AreEqual("", p.reason);
        var ordinary = new AppliedLaneIndication();
        ordinary.Receive(false, -1, 0, "ordinary", 4, 12, 3); ordinary.CopyInput(true);
        ordinary.UsePhysics(true, 10, 500); // opt-in is absent
        Assert.AreEqual("", Packet(ordinary).trace_session); Assert.IsFalse(ordinary.EverRequested);
    }

    [Test]
    public void InactiveSourceCannotRenewAnExistingIdentityDeadline()
    {
        var source = new AppliedLaneIndication();
        source.Receive(false, -1, 0, "actual", 7, 12, 3);
        source.Receive(false, -1, 0, "actual", 7, 100, 3);
        source.CopyInput(true); source.UsePhysics(true, 12.1, 501, observeInactiveControlSource:true);
        var p = Packet(source, 12.1, 501);
        Assert.AreEqual(12, p.feedback_deadline_physics_s); Assert.IsFalse(p.accepted);
        Assert.AreEqual("physics_source_unavailable", p.reason); Assert.AreEqual(0, p.events.Count);
        Assert.IsFalse(source.EverRequested);
    }

    [Test]
    public void ExportOriginalNativeInactivePacketsForStrictPythonInterop()
    {
        string output = Environment.GetEnvironmentVariable("AV_NO_REQUEST_TEST_OUTPUT");
        var source = new AppliedLaneIndication();
        string startup = source.Snapshot(1, 50);
        source.Receive(false, -1, 0, "actual-native-control", 7, 12, 3);
        source.CopyInput(true); source.UsePhysics(true, 10, 500, observeInactiveControlSource:true);
        string fresh = source.Snapshot(10, 500);
        source.UsePhysics(false, 12.1, 605, observeInactiveControlSource:true);
        string expired = source.Snapshot(12.1, 605);
        Assert.IsFalse(source.EverRequested); Assert.AreEqual(0, Packet(source, 12.1, 605).events.Count);
        if (!String.IsNullOrEmpty(output)) {
            Assert.IsFalse(System.IO.File.Exists(output), "Retain prior native interop output");
            System.IO.File.WriteAllText(output, "{\"schema\":\"native_no_request_original_controls_v1\",\"startup\":" + startup +
                ",\"fresh\":" + fresh + ",\"expired\":" + expired + "}\n");
        }
    }

}
