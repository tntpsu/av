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

}
