using NUnit.Framework;
using UnityEngine;

public class AppliedLaneIndicationTests
{
    private static AppliedLaneIndication Ready()
    {
        var r=new AppliedLaneIndication();r.Receive(true,2,1,"s",1,10.2,3);return r;
    }
    [Test] public void ReceiveAndCopyDoNotApplyAnIndication()
    {var r=Ready();Assert.AreEqual(-1,r.TargetLane);r.CopyInput(true);Assert.AreEqual(-1,r.TargetLane);r.UsePhysics(true,10,500);Assert.AreEqual(2,r.TargetLane);}
    [Test] public void RenderChangesOccurOnActualPhysicsApplicationAndFreshCancellation()
    {
        var r=Ready();int changes=0,lane=-1;r.Changed+=(target,side)=>{changes++;lane=target;};
        r.CopyInput(true);Assert.AreEqual(0,changes);r.UsePhysics(true,10,500);Assert.AreEqual(2,lane);Assert.AreEqual(1,changes);
        r.UsePhysics(false,10.22,511);Assert.AreEqual(2,lane);Assert.AreEqual(1,changes);
        r.Receive(true,-1,0,"s",2,10.5,3);r.CopyInput(true);r.UsePhysics(true,10.24,512);Assert.AreEqual(-1,lane);Assert.AreEqual(2,changes);
    }
    [TestCase(false,true)] [TestCase(true,false)]
    public void SuppressedOrUnownedPhysicsCannotIndicate(bool source,bool owner)
    {var r=Ready();r.CopyInput(owner);r.UsePhysics(source,10,500);Assert.AreEqual(-1,r.TargetLane);}
    [Test] public void ControlExpiryCannotStartOrRenewAnExistingIntention()
    {
        var r=Ready();r.CopyInput(true);r.UsePhysics(true,10,500);Assert.AreEqual(2,r.TargetLane);
        r.UsePhysics(false,10.22,511);Assert.AreEqual(2,r.TargetLane);
        var p=JsonUtility.FromJson<AppliedIndicationPacket>(r.Snapshot(10.22,511));
        Assert.AreEqual(1,p.events.Count);Assert.IsTrue(p.accepted);Assert.IsFalse(p.source_fresh);Assert.AreEqual(10,p.episode_start_physics_s);
        Assert.AreEqual("held_accepted_intention",p.reason);Assert.AreEqual(1,p.trace_seq);Assert.AreEqual(10.2,p.feedback_deadline_physics_s);
    }
    [Test] public void RepeatedRequestsCannotRenewADeadlineOrRestartTheEpisode()
    {
        var r=Ready();r.CopyInput(true);r.UsePhysics(true,10,500);
        r.Receive(true,2,1,"s",1,10.2,3);r.CopyInput(true);r.UsePhysics(true,10.1,505);
        var p=JsonUtility.FromJson<AppliedIndicationPacket>(r.Snapshot(10.1,505));
        Assert.AreEqual(10,p.episode_start_physics_s);Assert.AreEqual(1,p.events.Count);
        r.Receive(true,2,1,"s",1,20,3);r.CopyInput(true);r.UsePhysics(true,10.3,515);
        p=JsonUtility.FromJson<AppliedIndicationPacket>(r.Snapshot(10.3,515));Assert.AreEqual(2,r.TargetLane);Assert.AreEqual(10.2,p.feedback_deadline_physics_s);Assert.AreEqual(1,p.events.Count);
    }
    [Test] public void ReceivingANewPendingIntentDoesNotRewriteTheCopiedCommand()
    {
        var r=Ready();r.CopyInput(true);r.Receive(true,0,-1,"s",2,10.3,3);r.UsePhysics(true,10,500);Assert.AreEqual(2,r.TargetLane);
        r.CopyInput(true);r.UsePhysics(true,10.02,501);Assert.AreEqual(0,r.TargetLane);
    }
    [Test] public void EveryShortCancellationAndRestartIsRetained()
    {
        var r=Ready();r.CopyInput(true);r.UsePhysics(true,10,500);
        r.Receive(true,-1,0,"s",2,10.3,3);r.CopyInput(true);r.UsePhysics(true,10.05,503);
        r.Receive(true,2,1,"s",3,10.3,3);r.CopyInput(true);r.UsePhysics(true,10.07,504);
        var p=JsonUtility.FromJson<AppliedIndicationPacket>(r.Snapshot(10.07,504));
        Assert.AreEqual(3,p.events.Count);Assert.AreEqual(-1,p.events[1].target_lane);Assert.AreEqual(2,p.events[2].target_lane);
    }
    [Test] public void BoundedHistoryDisclosesDroppedEvents()
    {
        var r=new AppliedLaneIndication();
        for(int i=1;i<=70;i++){r.Receive(true,i%2==1?2:-1,i%2==1?1:0,"s",i,i+1,3);r.CopyInput(true);r.UsePhysics(true,i,i);}
        var p=JsonUtility.FromJson<AppliedIndicationPacket>(r.Snapshot(70,70));Assert.AreEqual(64,p.events.Count);
        Assert.AreEqual(6,p.dropped_before_seq);Assert.AreEqual(7,p.events[0].event_seq);Assert.AreEqual(70,p.last_event_seq);
    }
    [Test] public void AProbeCannotImpersonateCommandAcceptance()
    {
        var r=new AppliedLaneIndication();r.UseProbe(2,1,10,500);r.Receive(true,0,-1,"s",1,11,3);r.CopyInput(true);r.UsePhysics(true,10.02,501);
        var p=JsonUtility.FromJson<AppliedIndicationPacket>(r.Snapshot(10.02,501));
        Assert.AreEqual("native_probe",p.origin);Assert.AreEqual("",p.trace_session);Assert.AreEqual(0,p.trace_seq);Assert.AreEqual(2,p.target_lane);
    }
    [Test] public void ManualOverrideClearsAnExistingIntention()
    {var r=Ready();r.CopyInput(true);r.UsePhysics(true,10,500);r.CopyInput(false);r.UsePhysics(false,10.02,501);Assert.AreEqual(-1,r.TargetLane);}
    [TestCase(true,-1,1)] [TestCase(true,2,0)] [TestCase(false,2,1)] [TestCase(true,3,1)]
    public void InvalidOrDisabledRequestsCannotCreateAnIndication(bool enabled,int target,int side)
    {var r=new AppliedLaneIndication();r.Receive(enabled,target,side,"s",1,10.2,3);r.CopyInput(true);r.UsePhysics(true,10,500);Assert.AreEqual(-1,r.TargetLane);Assert.AreEqual(0,r.Side);}

    [Test] public void PendingHoldCannotStartOrApplyAnUnconsumedCandidate()
    {
        var r=Ready();r.Receive(true,-1,0,"s",2,10.5,3,true);r.CopyInput(true);r.UsePhysics(true,10.1,505);
        var p=JsonUtility.FromJson<AppliedIndicationPacket>(r.Snapshot(10.1,505));
        Assert.AreEqual(-1,p.target_lane);Assert.AreEqual(0,p.side);Assert.AreEqual(0,p.events.Count);Assert.IsFalse(p.accepted);
        var empty=new AppliedLaneIndication();empty.Receive(true,-1,0,"s",1,10.5,3,true);empty.CopyInput(true);empty.UsePhysics(true,10,500);
        Assert.AreEqual(-1,empty.TargetLane);
    }
    [Test] public void PendingHoldRetainsOnlyTheOriginalAppliedIdentityAndDeadline()
    {
        var r=Ready();int changes=0;r.Changed+=(target,side)=>changes++;
        r.CopyInput(true);r.UsePhysics(true,10,500);
        r.Receive(true,-1,0,"s",2,20,3,true);r.CopyInput(true);r.UsePhysics(true,10.3,515);
        var p=JsonUtility.FromJson<AppliedIndicationPacket>(r.Snapshot(10.3,515));
        Assert.AreEqual(2,p.target_lane);Assert.AreEqual(1,p.side);Assert.AreEqual("s",p.trace_session);
        Assert.AreEqual(1,p.trace_seq);Assert.AreEqual(10.2,p.feedback_deadline_physics_s);Assert.AreEqual(10,p.episode_start_physics_s);
        Assert.AreEqual(1,p.events.Count);Assert.AreEqual(1,changes);Assert.IsTrue(p.accepted);Assert.IsFalse(p.source_fresh);
        Assert.AreEqual("held_accepted_intention",p.reason);
    }
    [Test] public void PendingHoldDoesNotCrossAnAppliedSession()
    {
        var r=Ready();r.CopyInput(true);r.UsePhysics(true,10,500);
        r.Receive(true,-1,0,"other",2,20,3,true);r.CopyInput(true);r.UsePhysics(true,10.1,505);
        var p=JsonUtility.FromJson<AppliedIndicationPacket>(r.Snapshot(10.1,505));
        Assert.AreEqual(-1,p.target_lane);Assert.AreEqual(2,p.events.Count);Assert.IsFalse(p.accepted);
    }
    [Test] public void ManualOverrideStillClearsAPendingHold()
    {
        var r=Ready();r.CopyInput(true);r.UsePhysics(true,10,500);
        r.Receive(true,-1,0,"s",2,20,3,true);r.CopyInput(false);r.UsePhysics(false,10.1,505);Assert.AreEqual(-1,r.TargetLane);
    }
    [Test] public void ExplicitCancellationStillClearsAfterPendingHold()
    {
        var r=Ready();r.CopyInput(true);r.UsePhysics(true,10,500);
        r.Receive(true,-1,0,"s",2,20,3,true);r.CopyInput(true);r.UsePhysics(true,10.1,505);Assert.AreEqual(2,r.TargetLane);
        r.Receive(true,-1,0,"s",3,20,3);r.CopyInput(true);r.UsePhysics(true,10.12,506);
        var p=JsonUtility.FromJson<AppliedIndicationPacket>(r.Snapshot(10.12,506));
        Assert.AreEqual(-1,p.target_lane);Assert.AreEqual(2,p.events.Count);Assert.AreEqual("command_cancel",p.events[1].reason);
    }
    [Test] public void PendingHoldCannotRequestANewTarget()
    {
        var r=new AppliedLaneIndication();r.Receive(true,2,1,"s",1,20,3,true);r.CopyInput(true);r.UsePhysics(true,10,500);
        Assert.AreEqual(-1,r.TargetLane);
    }


    [Test] public void CommandJsonPreservesHoldWithoutInventingATarget()
    {
        var command=JsonUtility.FromJson<ControlCommand>("{\"indication_enabled\":true,\"indication_hold_applied\":true,\"indication_target_lane\":-1,\"indication_side\":0}");
        Assert.IsTrue(command.indication_enabled);Assert.IsTrue(command.indication_hold_applied);
        Assert.AreEqual(-1,command.indication_target_lane);Assert.AreEqual(0,command.indication_side);
        Assert.IsFalse(new ControlCommand().indication_hold_applied);
    }

}
