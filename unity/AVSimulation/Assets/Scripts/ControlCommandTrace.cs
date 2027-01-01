using System;
using System.Collections.Generic;
using UnityEngine;

[Serializable]
public class ControlTraceEvent
{
    public long event_seq;
    public string stage;
    public string session;
    public long command_seq;
    public double simulation_time_s;
    public double physics_time_s;
    public int unity_frame_count;
    public bool in_fixed_step;
    public double deadline_physics_s = -1;
    public float steering;
    public float throttle;
    public float brake;
}

[Serializable]
public class ControlTraceBatch
{
    public string schema = "unity_control_events_v1";
    public long last_event_seq;
    public long dropped_before_seq;
    public bool physics_av_owned;
    public bool physics_source_available;
    public string active_physics_session = "";
    public long active_physics_command_seq;
    public double latest_physics_time_s;
    public int latest_physics_unity_frame_count;
    public string physics_mode = "not_used";
    public string reporting_road_id = "";
    public string connected_track_sha256 = "";
    public List<ControlTraceEvent> events = new List<ControlTraceEvent>();
}

public class ControlCommandTrace
{
    public const int Capacity = 64;
    // Only signal the first recorded, unsuppressed fixed-step use of each copied input.
    public event Action<string, long, double, double> PhysicsInput;
    private string pendingSession = "";
    private long pendingSeq;
    private string copiedSession = "";
    private long copiedSeq;
    private string physicsSession = "";
    private long physicsSeq;
    private float pendingSteering, pendingThrottle, pendingBrake;
    private double pendingDeadline = -1, copiedDeadline = -1;
    private string expiredSession = "";
    private long expiredSeq;
    private bool copiedOwns;
    private string suppressionReason = "";
    private bool dirty = true;
    private ControlTraceBatch batch = new ControlTraceBatch();
    private string cachedJson = "";

    public void SetReportingRoad(string roadId,string trackSha) {
        if(batch.reporting_road_id==roadId && batch.connected_track_sha256==trackSha)return;
        batch.reporting_road_id=roadId;batch.connected_track_sha256=trackSha;dirty=true;
    }

    public bool PhysicsSourceAvailable => batch.physics_source_available;
    public bool TryGetLastPhysicsSource(out string session,out long sequence,out double physicsTime) {
        session=batch.active_physics_session;sequence=batch.active_physics_command_seq;physicsTime=batch.latest_physics_time_s;
        return batch.physics_av_owned&&batch.physics_source_available&&batch.physics_mode=="av"&&
            !String.IsNullOrEmpty(session)&&sequence>0&&!Double.IsNaN(physicsTime)&&!Double.IsInfinity(physicsTime)&&physicsTime>=0;
    }

    public string EventsJson {
        get {
            if (dirty) { cachedJson = JsonUtility.ToJson(batch); dirty = false; }
            return cachedJson;
        }
    }

    private void Add(string stage, string session, long seq, double simulation, double physics,
                     int frame, bool fixedStep, float steering, float throttle, float brake, double deadline = -1)
    {
        if (String.IsNullOrEmpty(session) || seq <= 0) return;
        batch.last_event_seq++;
        batch.events.Add(new ControlTraceEvent {
            event_seq = batch.last_event_seq, stage = stage, session = session, command_seq = seq,
            simulation_time_s = simulation, physics_time_s = physics, unity_frame_count = frame,
            in_fixed_step = fixedStep, steering = steering, throttle = throttle, brake = brake, deadline_physics_s = deadline
        });
        if (batch.events.Count > Capacity) {
            batch.dropped_before_seq = batch.events[0].event_seq;
            batch.events.RemoveAt(0);
        }
        dirty = true;
    }

    public void Receive(string session, long seq, double simulation, double physics, int frame,
                        bool fixedStep, float steering, float throttle, float brake, double deadline = -1)
    {
        session = session ?? "";
        if (session == pendingSession && seq == pendingSeq) {
            if (steering != pendingSteering || throttle != pendingThrottle || brake != pendingBrake || deadline != pendingDeadline)
                Add("receipt_conflict", session, seq, simulation, physics, frame, fixedStep, steering, throttle, brake, deadline);
            return;
        }
        pendingSession = session; pendingSeq = seq;
        pendingSteering = steering; pendingThrottle = throttle; pendingBrake = brake; pendingDeadline = deadline;
        Add("received", session, seq, simulation, physics, frame, fixedStep, steering, throttle, brake, deadline);
    }

    public void CopyInput(bool ownsControls, double simulation, double physics, int frame,
                          bool fixedStep, float steering, float throttle, float brake)
    {
        copiedOwns = ownsControls;
        copiedDeadline = ownsControls ? pendingDeadline : -1;
        suppressionReason = "";
        string session = ownsControls ? pendingSession : "";
        long seq = ownsControls ? pendingSeq : 0;
        if (session == copiedSession && seq == copiedSeq) return;
        copiedSession = session; copiedSeq = seq;
        Add("input_update", session, seq, simulation, physics, frame, fixedStep, steering, throttle, brake, copiedDeadline);
    }

    // A network completion can precede FixedUpdate in the very same frame.
    // The actuator still owns the previous input until Update calls CopyInput.
    public bool HasCameraLaunchInput(string session, long seq, double nextPhysicsTime)
    {
        return copiedOwns && !String.IsNullOrEmpty(session) && seq > 0 &&
               session == pendingSession && seq == pendingSeq &&
               session == copiedSession && seq == copiedSeq &&
               pendingThrottle > 0.05f && pendingBrake == 0f &&
               pendingDeadline == copiedDeadline && !Double.IsInfinity(copiedDeadline) &&
               nextPhysicsTime >= 0 && nextPhysicsTime <= copiedDeadline + 1e-9;
    }

    public void SuppressPhysics()
    {
        // Retain the discarded command's cause identity for a later deadline
        // event. Suppression never grants it physics-source availability.
        suppressionReason = "stale_command_fallback";
    }

    public void MarkFeedbackExpired(double simulation, double physics, int frame, bool fixedStep,
                                    float steering, float throttle, float brake)
    {
        suppressionReason = "camera_feedback_deadline_exceeded";
        if (expiredSession == copiedSession && expiredSeq == copiedSeq) return;
        expiredSession = copiedSession; expiredSeq = copiedSeq;
        Add("feedback_expired", copiedSession, copiedSeq, simulation, physics, frame, fixedStep,
            steering, throttle, brake, copiedDeadline);
    }

    public void UsePhysics(double simulation, double physics, int frame, bool fixedStep,
                           float steering, float throttle, float brake)
    {
        batch.physics_av_owned = copiedOwns;
        batch.physics_source_available = copiedOwns && !String.IsNullOrEmpty(copiedSession) && copiedSeq > 0 &&
                                         String.IsNullOrEmpty(suppressionReason);
        batch.active_physics_session = copiedSession;
        batch.active_physics_command_seq = copiedSeq;
        batch.latest_physics_time_s = physics;
        batch.latest_physics_unity_frame_count = frame;
        batch.physics_mode = !String.IsNullOrEmpty(suppressionReason) ? suppressionReason :
                             (!copiedOwns ? "manual" : (batch.physics_source_available ? "av" : "missing_trace"));
        dirty = true;
        if (!String.IsNullOrEmpty(suppressionReason)) return;
        if (physicsSession == copiedSession && physicsSeq == copiedSeq) return;
        physicsSession = copiedSession; physicsSeq = copiedSeq;
        Add("physics_input", copiedSession, copiedSeq, simulation, physics, frame, fixedStep, steering, throttle, brake, copiedDeadline);
        if (fixedStep && batch.physics_source_available)
            PhysicsInput?.Invoke(copiedSession, copiedSeq, physics, copiedDeadline);
    }
}
