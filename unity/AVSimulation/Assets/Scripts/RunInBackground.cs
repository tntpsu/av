using System;
using UnityEngine;

/// <summary>
/// Ensures the Unity player continues running when the app is not focused.
/// </summary>
public static class RunInBackground
{
    public enum RenderClock { Software, Display }
    public static RenderClock Clock { get; private set; } = RenderClock.Software;

    public static RenderClock ParseRenderClock(string[] args)
    {
        if (args == null) throw new ArgumentNullException(nameof(args));
        RenderClock clock = RenderClock.Software;
        bool seen = false;
        for (int i = 0; i < args.Length; i++)
        {
            if (args[i] != "--render-clock")
            {
                if (args[i] != null && args[i].StartsWith("--render-clock=", StringComparison.Ordinal))
                    throw new ArgumentException("Use --render-clock software|display as two arguments");
                continue;
            }
            if (seen || i + 1 >= args.Length)
                throw new ArgumentException("Exactly one render-clock value is required");
            seen = true;
            string value = args[++i];
            if (value == "software") clock = RenderClock.Software;
            else if (value == "display") clock = RenderClock.Display;
            else throw new ArgumentException("Render clock must be software or display");
        }
        return clock;
    }

    public static void ConfigureRenderClock(string[] args)
    {
        // Validate before changing any live setting. A display-clock request
        // cannot silently fall back to the old software timer.
        RenderClock clock = ParseRenderClock(args);
        Clock = clock;
        Application.runInBackground = true;
        QualitySettings.vSyncCount = clock == RenderClock.Display ? 1 : 0;
        if (Application.targetFrameRate <= 0) Application.targetFrameRate = 60;
    }

    public static void ReapplyDisplayClock()
    {
        // SetQualityLevel also restores its vSyncCount. Only the explicitly
        // requested display mode overrides that subsequent quality reset.
        if (Clock == RenderClock.Display) QualitySettings.vSyncCount = 1;
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
    private static void EnableRunInBackground()
    {
        try
        {
            ConfigureRenderClock(Environment.GetCommandLineArgs());
        }
        catch (ArgumentException)
        {
            Application.Quit(2);
            throw;
        }

        Debug.Log($"RunInBackground: runInBackground={Application.runInBackground}, " +
                  $"targetFrameRate={Application.targetFrameRate}, vSyncCount={QualitySettings.vSyncCount}, renderClock={Clock}");
    }
}
