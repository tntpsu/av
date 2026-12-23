using System;
using System.Collections.Generic;
using UnityEngine;

[Serializable]
public class AppliedIndicationEvent
{
    public long event_seq;
    public double physics_time_s;
    public int unity_frame_count,target_lane=-1,side;
    public bool accepted;
    public string trace_session="",reason="";
    public long trace_seq;
    public double feedback_deadline_physics_s=-1;
}

[Serializable]
public class AppliedIndicationPacket
{
    public string schema="native_applied_indication_v1",origin="accepted_command",trace_session="",reason="";
    public double physics_time_s,state_change_physics_s,episode_start_physics_s=-1,feedback_deadline_physics_s=-1;
    public int unity_frame_count,target_lane=-1,side;
    public bool accepted,source_fresh;
    public long trace_seq,last_event_seq,dropped_before_seq;
    public List<AppliedIndicationEvent> events=new List<AppliedIndicationEvent>();
}

/// <summary>Intention follows the same receive/copy/physics owner as controls.
/// It never changes a selected lane, steering, throttle, brake or path authority.</summary>
public sealed class AppliedLaneIndication
{
    private struct Request
    {
        public bool valid,holdApplied;
        public int target,side;
        public string session;
        public long seq;
        public double deadline;
    }
    private Request pending,copied;
    private bool copiedOwns;
    private readonly AppliedIndicationPacket packet=new AppliedIndicationPacket();
    public bool EverRequested {get;private set;}
    public bool Probe {get;private set;}
    public event Action<int,int> Changed;
    public int TargetLane => packet.target_lane;
    public int Side => packet.side;

    public void Receive(bool enabled,int target,int side,string session,long seq,double deadline,int laneCount,bool holdApplied=false)
    {
        EverRequested|=enabled;
        session=session??"";
        bool identity=!String.IsNullOrEmpty(session)&&seq>0&&!Double.IsNaN(deadline)&&!Double.IsInfinity(deadline)&&deadline>=0;
        bool fields=laneCount>0 && (target==-1 ? side==0 : target>=0&&target<laneCount&&(side==-1||side==1));
        if(holdApplied && (target!=-1 || side!=0))fields=false;
        if(session==pending.session&&seq==pending.seq)
        {
            if(deadline!=pending.deadline || (enabled&&fields&&identity)!=pending.valid || target!=pending.target || side!=pending.side || holdApplied!=pending.holdApplied)
                pending.valid=false; // a reused identity cannot renew or create intention
            return;
        }
        pending=new Request {valid=enabled&&fields&&identity&&!Probe,holdApplied=holdApplied,target=target,side=side,session=session,seq=seq,deadline=deadline};
    }

    public void CopyInput(bool ownsControls)
    {
        copiedOwns=ownsControls;
        copied=pending;
    }

    public void UsePhysics(bool sourceAvailable,double physicsTime,int frame,bool observeInactiveControlSource=false)
    {
        if((!EverRequested&&!observeInactiveControlSource)||Probe)return;
        // Explicit no-request controls still expose the original receive/copy/
        // physics owner. Before that first identity, retain the exact startup
        // default. This never creates a request, signal, event or new deadline.
        if(!EverRequested&&(String.IsNullOrEmpty(copied.session)||copied.seq<=0))return;
        bool fresh=sourceAvailable&&copiedOwns&&!String.IsNullOrEmpty(copied.session)&&copied.seq>0&&
            !Double.IsNaN(copied.deadline)&&!Double.IsInfinity(copied.deadline)&&copied.deadline>=0&&physicsTime<=copied.deadline+1e-9;
        packet.source_fresh=fresh;
        if(copied.holdApplied && copied.valid && copiedOwns)
        {
            // This operation cannot start an indication, replace its source,
            // extend a deadline, or keep an intention from another session.
            if(packet.accepted && packet.target_lane>=0 && packet.trace_session==copied.session)
            {
                packet.source_fresh=sourceAvailable && physicsTime<=packet.feedback_deadline_physics_s+1e-9;
                packet.reason=packet.source_fresh ? "accepted_command" : "held_accepted_intention";
                return;
            }
            packet.origin="accepted_command";packet.trace_session=copied.session??"";packet.trace_seq=copied.seq;
            packet.feedback_deadline_physics_s=copied.deadline;packet.accepted=false;packet.source_fresh=false;
            packet.reason="physics_source_unavailable";Apply(-1,0,physicsTime,frame);return;
        }
        // Intention is a latched vehicle state. A feedback pause may not start,
        // change or renew it; it also need not turn a valid signal into a new
        // cancellation/reaction episode. Manual override still clears it.
        // The original accepted event, identity and deadline remain intact.
        if(!fresh&&copiedOwns&&packet.target_lane>=0){packet.reason="held_accepted_intention";return;}
        int target=fresh&&copied.valid ? copied.target : -1;
        int side=target>=0 ? copied.side : 0;
        string reason=!fresh ? "physics_source_unavailable" : !copied.valid ? "indication_disabled_or_rejected" : target<0 ? "command_cancel" : "accepted_command";
        packet.origin="accepted_command";packet.trace_session=copied.session??"";packet.trace_seq=copied.seq;
        packet.feedback_deadline_physics_s=copied.deadline;packet.accepted=fresh;packet.reason=reason;
        Apply(target,side,physicsTime,frame);
    }

    public void UseProbe(int target,int side,double physicsTime,int frame)
    {
        if(target<-1 || (target<0 ? side!=0 : side!=-1&&side!=1))throw new ArgumentException("Invalid explicit probe");
        EverRequested=true;Probe=true;packet.origin="native_probe";packet.accepted=true;packet.source_fresh=true;
        packet.trace_session="";packet.trace_seq=0;packet.feedback_deadline_physics_s=-1;packet.reason="native_probe";
        Apply(target,side,physicsTime,frame);
    }

    private void Apply(int target,int side,double physicsTime,int frame)
    {
        if(Double.IsNaN(physicsTime)||Double.IsInfinity(physicsTime)||physicsTime<0||frame<0)throw new ArgumentException("Native indication body epoch required");
        if(target==packet.target_lane&&side==packet.side)return;
        packet.target_lane=target;packet.side=side;packet.state_change_physics_s=physicsTime;
        packet.episode_start_physics_s=target>=0 ? physicsTime : -1;
        Changed?.Invoke(target,side);
        packet.last_event_seq++;
        packet.events.Add(new AppliedIndicationEvent {event_seq=packet.last_event_seq,physics_time_s=physicsTime,unity_frame_count=frame,
            target_lane=target,side=side,accepted=packet.accepted,trace_session=packet.trace_session,trace_seq=packet.trace_seq,
            feedback_deadline_physics_s=packet.feedback_deadline_physics_s,reason=packet.reason});
        if(packet.events.Count>64){packet.dropped_before_seq=packet.events[0].event_seq;packet.events.RemoveAt(0);}
    }

    public string Snapshot(double physicsTime,int frame)
    {
        packet.physics_time_s=physicsTime;packet.unity_frame_count=frame;
        return JsonUtility.ToJson(packet);
    }
}
