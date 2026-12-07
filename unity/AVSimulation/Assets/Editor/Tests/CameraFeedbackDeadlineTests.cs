using NUnit.Framework;
using UnityEngine;

public class CameraFeedbackDeadlineTests
{
    [Test]
    public void RepeatedHeldAbsoluteDeadlineCannotRenewExpiredCameraInput()
    {
        var guard = new CameraFeedbackDeadline();
        float steer=.1f, throttle=.4f, brake=0f;
        Assert.IsFalse(guard.Apply(10.2,10.18,ref steer,ref throttle,ref brake));
        steer=.3f; throttle=.8f;
        Assert.IsTrue(guard.Apply(10.2,10.22,ref steer,ref throttle,ref brake));
        Assert.AreEqual(.1f,steer); Assert.AreEqual(0f,throttle); Assert.AreEqual(.5f,brake);
        steer=.7f; throttle=.8f; brake=.8f;
        Assert.IsTrue(guard.Apply(10.2,10.24,ref steer,ref throttle,ref brake));
        Assert.AreEqual(.1f,steer); Assert.AreEqual(.8f,brake);
        steer=.2f; throttle=.3f; brake=0f;
        Assert.IsFalse(guard.Apply(10.5,10.26,ref steer,ref throttle,ref brake));
        Assert.AreEqual(.2f,steer); Assert.AreEqual(.3f,throttle); Assert.AreEqual(0f,brake);
    }
    [Test]
    public void LegacyInputAndValidBoundaryRemainUnchanged()
    {
        var guard=new CameraFeedbackDeadline();
        float steer=-.3f, throttle=.4f, brake=.2f;
        Assert.IsFalse(guard.Apply(-1,1000,ref steer,ref throttle,ref brake));
        Assert.AreEqual(-.3f,steer); Assert.AreEqual(.4f,throttle); Assert.AreEqual(.2f,brake);
        Assert.IsFalse(guard.Apply(1000,1000,ref steer,ref throttle,ref brake));
    }
    [Test]
    public void ExpirationIsDistinctFromFreshPhysicsAttribution()
    {
        var trace=new ControlCommandTrace();
        trace.Receive("test",1,10.0,9.98,10,false,.1f,.4f,0f,10.2);
        trace.CopyInput(true,10.0,9.98,10,false,.1f,.4f,0f);
        trace.UsePhysics(10.02,10.02,11,true,.1f,.4f,0f);
        trace.MarkFeedbackExpired(10.22,10.22,12,true,.1f,0f,.5f);
        trace.UsePhysics(10.22,10.22,12,true,.1f,0f,.5f);
        trace.MarkFeedbackExpired(10.24,10.24,13,true,.1f,0f,.5f);
        var batch=JsonUtility.FromJson<ControlTraceBatch>(trace.EventsJson);
        Assert.IsFalse(batch.physics_source_available);
        Assert.AreEqual("camera_feedback_deadline_exceeded",batch.physics_mode);
        Assert.AreEqual(1,batch.events.FindAll(e=>e.stage=="physics_input").Count);
        Assert.AreEqual(1,batch.events.FindAll(e=>e.stage=="feedback_expired").Count);
        Assert.AreEqual(10.2,batch.events.Find(e=>e.stage=="received").deadline_physics_s);
    }
}
