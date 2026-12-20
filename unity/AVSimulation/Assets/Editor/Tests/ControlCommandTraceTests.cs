using NUnit.Framework;
using UnityEngine;

public class ControlCommandTraceTests
{
    private ControlTraceBatch Read(ControlCommandTrace trace) {
        return JsonUtility.FromJson<ControlTraceBatch>(trace.EventsJson);
    }
    [Test]
    public void HeldCommandDoesNotRefreshItsFirstApplicationEpoch() {
        var trace = new ControlCommandTrace();
        trace.Receive("s", 1, 1.01, 1.00, 60, false, .2f, .3f, 0f);
        trace.CopyInput(true, 1.02, 1.00, 61, false, .1f, .3f, 0f);
        trace.UsePhysics(1.04, 1.04, 62, true, .1f, .3f, 0f);
        trace.Receive("s", 1, 1.05, 1.04, 63, false, .2f, .3f, 0f);
        trace.CopyInput(true, 1.06, 1.04, 64, false, .2f, .3f, 0f);
        trace.UsePhysics(1.08, 1.08, 65, true, .2f, .3f, 0f);
        var batch = Read(trace);
        Assert.AreEqual(3, batch.events.Count);
        Assert.AreEqual(1.04, batch.events[2].physics_time_s);
        Assert.AreEqual(1.08, batch.latest_physics_time_s);
        Assert.IsTrue(batch.physics_source_available);
    }
    [Test]
    public void ReceiveAfterUpdateDoesNotRelabelAnOlderPhysicsInput() {
        var trace = new ControlCommandTrace();
        trace.Receive("s", 1, 1, 1, 1, false, .1f, .3f, 0f);
        trace.CopyInput(true, 1, 1, 1, false, .1f, .3f, 0f);
        trace.Receive("s", 2, 1.01, 1, 1, false, .2f, .3f, 0f);
        trace.UsePhysics(1.02, 1.02, 2, true, .1f, .3f, 0f);
        Assert.AreEqual(1, Read(trace).active_physics_command_seq);
        trace.CopyInput(true, 1.03, 1.02, 2, false, .2f, .3f, 0f);
        trace.UsePhysics(1.04, 1.04, 3, true, .2f, .3f, 0f);
        Assert.AreEqual(2, Read(trace).active_physics_command_seq);
    }
    [Test]
    public void SupersededBeforeUpdateIsNotReportedAsPhysicsApplied() {
        var trace = new ControlCommandTrace();
        trace.Receive("s", 1, 1, 1, 1, false, .1f, .3f, 0f);
        trace.Receive("s", 2, 1, 1, 1, false, .2f, .3f, 0f);
        trace.CopyInput(true, 1, 1, 1, false, .2f, .3f, 0f);
        trace.UsePhysics(1.02, 1.02, 2, true, .2f, .3f, 0f);
        Assert.AreEqual(2, Read(trace).events[3].command_seq);
    }
    [Test]
    public void MissingIdentityManualAndStaleFallbackStayUnavailable() {
        var trace = new ControlCommandTrace();
        trace.Receive("", 0, 1, 1, 1, false, .1f, .3f, 0f);
        trace.CopyInput(true, 1, 1, 1, false, .1f, .3f, 0f);
        trace.UsePhysics(1.02, 1.02, 2, true, .1f, .3f, 0f);
        Assert.IsFalse(Read(trace).physics_source_available);
        Assert.AreEqual("missing_trace", Read(trace).physics_mode);
        trace.Receive("s", 1, 1.03, 1.02, 3, false, .1f, .3f, 0f);
        trace.CopyInput(true, 1.03, 1.02, 3, false, .1f, .3f, 0f);
        trace.SuppressPhysics();
        trace.UsePhysics(1.04, 1.04, 4, true, 0f, 0f, .5f);
        Assert.IsFalse(Read(trace).physics_source_available);
        Assert.AreEqual("stale_command_fallback", Read(trace).physics_mode);
        trace.CopyInput(false, 1.05, 1.04, 4, false, .3f, .4f, 0f);
        trace.UsePhysics(1.06, 1.06, 5, true, .3f, .4f, 0f);
        Assert.IsFalse(Read(trace).physics_av_owned);
    }
    [Test]
    public void BoundedJournalExposesItsDroppedSequencePrefix() {
        var trace = new ControlCommandTrace();
        for (int i = 1; i <= 70; i++) trace.Receive("s", i, i, i, i, false, .1f, .3f, 0f);
        var batch = Read(trace);
        Assert.AreEqual(ControlCommandTrace.Capacity, batch.events.Count);
        Assert.AreEqual(6, batch.dropped_before_seq);
        Assert.AreEqual(7, batch.events[0].event_seq);
        Assert.AreEqual(70, batch.last_event_seq);
    }
    [Test]
    public void ReusingIdentityWithDifferentControlsIsVisible() {
        var trace = new ControlCommandTrace();
        trace.Receive("s", 1, 1, 1, 1, false, .1f, .3f, 0f);
        trace.Receive("s", 1, 1.01, 1, 1, false, .2f, .3f, 0f);
        Assert.AreEqual("receipt_conflict", Read(trace).events[1].stage);
    }
    [Test]
    public void ExpiredCauseSurvivesEarlierStaleSuppressionWithoutBecomingFresh() {
        var trace = new ControlCommandTrace();
        trace.Receive("s", 7, 1.0, 1.0, 60, false, .1f, .3f, 0f, 1.2);
        trace.CopyInput(true, 1.0, 1.0, 60, false, .1f, .3f, 0f);
        trace.SuppressPhysics();
        trace.UsePhysics(1.22, 1.22, 72, true, 0f, 0f, .5f);
        var stale = Read(trace);
        Assert.IsFalse(stale.physics_source_available);
        Assert.AreEqual("stale_command_fallback", stale.physics_mode);
        Assert.AreEqual(2, stale.events.Count);
        trace.MarkFeedbackExpired(1.24, 1.24, 73, true, 0f, 0f, .5f);
        trace.UsePhysics(1.24, 1.24, 73, true, 0f, 0f, .5f);
        var expired = Read(trace);
        Assert.IsFalse(expired.physics_source_available);
        Assert.AreEqual("camera_feedback_deadline_exceeded", expired.physics_mode);
        Assert.AreEqual("s", expired.active_physics_session);
        Assert.AreEqual(7, expired.active_physics_command_seq);
        Assert.AreEqual("feedback_expired", expired.events[2].stage);
        Assert.AreEqual(7, expired.events[2].command_seq);
        Assert.AreEqual(1.2, expired.events[2].deadline_physics_s);
    }
    [Test]
    public void NewCopiedCommandRestoresAvailabilityAfterSuppression() {
        var trace = new ControlCommandTrace();
        trace.Receive("s", 1, 1.0, 1.0, 60, false, .1f, .3f, 0f, 1.2);
        trace.CopyInput(true, 1.0, 1.0, 60, false, .1f, .3f, 0f);
        trace.SuppressPhysics();
        trace.MarkFeedbackExpired(1.24, 1.24, 73, true, 0f, 0f, .5f);
        trace.UsePhysics(1.24, 1.24, 73, true, 0f, 0f, .5f);
        trace.Receive("s", 2, 1.25, 1.24, 74, false, .2f, .4f, 0f, 1.44);
        trace.CopyInput(true, 1.25, 1.24, 74, false, .2f, .4f, 0f);
        trace.UsePhysics(1.26, 1.26, 75, true, .2f, .4f, 0f);
        var batch = Read(trace);
        Assert.IsTrue(batch.physics_source_available);
        Assert.AreEqual("av", batch.physics_mode);
        Assert.AreEqual(2, batch.active_physics_command_seq);
        Assert.AreEqual("physics_input", batch.events[batch.events.Count - 1].stage);
    }
}
