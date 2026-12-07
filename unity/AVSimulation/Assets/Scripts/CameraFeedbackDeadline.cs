using System;
using UnityEngine;

// Absolute physics-epoch validity. HTTP polling never renews the deadline.
public class CameraFeedbackDeadline
{
    private float lastFreshSteering;
    public const float StopBrake = 0.5f; // Existing brake-deceleration map: 2.5m/s^2.
    public bool Apply(double deadline, double physicsTime, ref float steering, ref float throttle, ref float brake)
    {
        if (deadline < 0) return false; // Legacy commands have no camera contract.
        bool expired = Double.IsNaN(deadline) || Double.IsInfinity(deadline) || physicsTime > deadline + 1e-9;
        if (!expired) { lastFreshSteering = steering; return false; }
        steering = lastFreshSteering;
        throttle = 0f;
        brake = Mathf.Max(brake, StopBrake);
        return true;
    }
}
