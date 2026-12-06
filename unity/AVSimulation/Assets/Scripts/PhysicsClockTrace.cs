using System;
using UnityEngine;

[Serializable]
public class PhysicsClockSnapshot
{
    public string schema = "unity_physics_clock_v1";
    public string source_kind;
    public int source_frame_id;
    public int unity_frame_count;
    public double simulation_time_s;
    public double physics_time_s;
    public double fixed_delta_time_s;
    public bool in_fixed_step;
    public int interpolation_mode;
    public bool direct_body_attachment;
    public bool ground_truth_mode;
    public bool body_is_kinematic;
    public bool pose_clock_supported;
}

public static class PhysicsClockTrace
{
    public static string Snapshot(string sourceKind, int sourceFrameId, Rigidbody body,
                                  bool directBodyAttachment, bool groundTruthMode)
    {
        bool linked = body != null && directBodyAttachment;
        int interpolation = body != null ? (int)body.interpolation : -1;
        bool kinematic = body == null || body.isKinematic;
        bool fixedStep = Time.inFixedTimeStep;
        bool supported = (sourceKind == "camera" || sourceKind == "vehicle") &&
                         linked && interpolation == 0 && !kinematic &&
                         !groundTruthMode && !fixedStep;
        return JsonUtility.ToJson(new PhysicsClockSnapshot
        {
            source_kind = sourceKind,
            source_frame_id = sourceFrameId,
            unity_frame_count = Time.frameCount,
            simulation_time_s = Time.timeAsDouble,
            physics_time_s = Time.fixedTimeAsDouble,
            fixed_delta_time_s = Time.fixedDeltaTime,
            in_fixed_step = fixedStep,
            interpolation_mode = interpolation,
            direct_body_attachment = linked,
            ground_truth_mode = groundTruthMode,
            body_is_kinematic = kinematic,
            pose_clock_supported = supported
        });
    }
}
