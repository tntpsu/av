using System;
using System.Reflection;
using NUnit.Framework;
using UnityEngine;

public class RenderClockTests
{
    private int frameRate, vSync, quality;
    private bool background;
    private RunInBackground.RenderClock clock;

    [SetUp] public void SaveSettings()
    {
        frameRate = Application.targetFrameRate;
        vSync = QualitySettings.vSyncCount;
        quality = QualitySettings.GetQualityLevel();
        background = Application.runInBackground;
        clock = RunInBackground.Clock;
    }

    [TearDown] public void RestoreSettings()
    {
        RunInBackground.ConfigureRenderClock(new[] { "--render-clock", clock == RunInBackground.RenderClock.Display ? "display" : "software" });
        QualitySettings.SetQualityLevel(quality, true);
        QualitySettings.vSyncCount = vSync;
        Application.targetFrameRate = frameRate;
        Application.runInBackground = background;
    }

    [TestCase(37, 37)]
    [TestCase(-1, 60)]
    [TestCase(0, 60)]
    public void DefaultKeepsOriginalSoftwarePolicyAndPhysicsStep(int initial, int expected)
    {
        float physicsStep = Time.fixedDeltaTime;
        Application.targetFrameRate = initial;
        RunInBackground.ConfigureRenderClock(new[] { "player", "--track-yaml", "world.yml" });
        Assert.AreEqual(RunInBackground.RenderClock.Software, RunInBackground.Clock);
        Assert.AreEqual(0, QualitySettings.vSyncCount);
        Assert.AreEqual(expected, Application.targetFrameRate);
        Assert.IsTrue(Application.runInBackground);
        Assert.AreEqual(physicsStep, Time.fixedDeltaTime);
    }

    [Test] public void DisplayClockSurvivesActualCameraQualityResetForBothCameras()
    {
        float physicsStep = Time.fixedDeltaTime;
        RunInBackground.ConfigureRenderClock(new[] { "--render-clock", "display" });
        foreach (string name in new[] { "front", "top-down" })
        {
            var obj = new GameObject("RenderClockTest-" + name);
            try
            {
                var capture = obj.AddComponent<CameraCapture>();
                capture.enforceQualityLevel = true;
                capture.qualityLevelIndex = 0;
                capture.enforceScreenResolution = false;
                capture.enforceCameraFov = false;
                capture.enforceCameraAspect = false;
                QualitySettings.vSyncCount = 0;
                typeof(CameraCapture).GetMethod("ApplyRuntimeConsistency", BindingFlags.Instance | BindingFlags.NonPublic).Invoke(capture, null);
                Assert.AreEqual(1, QualitySettings.vSyncCount);
                Assert.AreEqual(physicsStep, Time.fixedDeltaTime);
            }
            finally { UnityEngine.Object.DestroyImmediate(obj); }
        }
    }

    [Test] public void SoftwareClockDoesNotAddAQualityOverride()
    {
        RunInBackground.ConfigureRenderClock(new[] { "--render-clock", "software" });
        QualitySettings.vSyncCount = 2;
        RunInBackground.ReapplyDisplayClock();
        Assert.AreEqual(2, QualitySettings.vSyncCount);
    }

    [TestCase("missing")]
    [TestCase("unknown")]
    [TestCase("duplicate")]
    [TestCase("equals")]
    public void InvalidRequestDoesNotChangeAlreadyConfiguredClock(string fault)
    {
        RunInBackground.ConfigureRenderClock(new[] { "--render-clock", "display" });
        string[] args = fault == "missing" ? new[] { "--render-clock" }
            : fault == "unknown" ? new[] { "--render-clock", "fast" }
            : fault == "duplicate" ? new[] { "--render-clock", "display", "--render-clock", "software" }
            : new[] { "--render-clock=display" };
        Assert.Throws<ArgumentException>(() => RunInBackground.ConfigureRenderClock(args));
        Assert.AreEqual(RunInBackground.RenderClock.Display, RunInBackground.Clock);
        Assert.AreEqual(1, QualitySettings.vSyncCount);
    }
}
