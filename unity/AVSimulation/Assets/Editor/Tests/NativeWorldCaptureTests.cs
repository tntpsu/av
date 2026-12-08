using System;
using System.IO;
using NUnit.Framework;
using UnityEngine;

public class NativeWorldCaptureTests {
    private GameObject root,extra;
    [TearDown]public void Cleanup(){if(root!=null)UnityEngine.Object.DestroyImmediate(root);if(extra!=null)UnityEngine.Object.DestroyImmediate(extra);}
    [Test]public void ObservationPreservesBodyPoseVelocityAndReadsActualColliderCorners(){
        root=new GameObject("NativeObservationTest");var box=root.AddComponent<BoxCollider>();
        box.center=new Vector3(.1f,.4f,-.2f);box.size=new Vector3(1.9f,1.5f,4.43f);
        root.transform.position=new Vector3(11,3,27);root.transform.rotation=Quaternion.Euler(4,37,2);
        var rb=root.AddComponent<Rigidbody>();rb.useGravity=false;rb.linearVelocity=new Vector3(3,0,9);
        var position=root.transform.position;var rotation=root.transform.rotation;var velocity=rb.linearVelocity;
        var value=NativeWorldCapture.ObserveBody(root,"ego","main",-1,velocity,12,true);
        Assert.IsTrue(value.valid);Assert.AreEqual(8,value.world_corners.Length);
        Assert.AreEqual(position,root.transform.position);Assert.AreEqual(rotation,root.transform.rotation);Assert.AreEqual(velocity,rb.linearVelocity);
        foreach(var corner in value.world_corners){var local=root.transform.InverseTransformPoint(corner)-box.center;
            Assert.AreEqual(box.size.x*.5f,Mathf.Abs(local.x),1e-5);Assert.AreEqual(box.size.y*.5f,Mathf.Abs(local.y),1e-5);Assert.AreEqual(box.size.z*.5f,Mathf.Abs(local.z),1e-5);}
        Assert.AreEqual(root.transform.InverseTransformDirection(Vector3.up),value.gravity_up_body);
    }
    [Test]public void ZeroActorsRequiresAnActuallyEmptyScene(){
        Assert.IsTrue(NativeWorldCapture.CompleteRegistry(new LeadVehicle[0],new LeadVehicle[0],0));
        root=new GameObject("UnexpectedNativeActor");var actor=root.AddComponent<LeadVehicle>();
        Assert.IsFalse(NativeWorldCapture.CompleteRegistry(new LeadVehicle[0],new[]{actor},0));
        Assert.IsFalse(NativeWorldCapture.CompleteRegistry(new[]{actor},new[]{actor},0));
    }
    [Test]public void MissingDuplicateOrInactiveActorsCannotEarnCoverage(){
        root=new GameObject("ActorA");extra=new GameObject("ActorB");var a=root.AddComponent<LeadVehicle>();var b=extra.AddComponent<LeadVehicle>();
        Assert.IsFalse(NativeWorldCapture.CompleteRegistry(new[]{a},new[]{a,b},2));
        Assert.IsFalse(NativeWorldCapture.CompleteRegistry(new[]{a,a},new[]{a,b},2));
        Assert.IsTrue(NativeWorldCapture.CompleteRegistry(new[]{b,a},new[]{a,b},2));
        root.SetActive(false);Assert.IsFalse(NativeWorldCapture.CompleteRegistry(new[]{a,b},new[]{a,b},2));
    }
    [Test]public void FollowerEpochIsTaggedEvenWhileHeldWithoutChangingItsPose(){
        root=new GameObject("HeldActor");var follower=root.AddComponent<TrackWaypointFollower>();
        var position=root.transform.position;var rotation=root.transform.rotation;
        typeof(TrackWaypointFollower).GetMethod("FixedUpdate",System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.NonPublic).Invoke(follower,null);
        Assert.AreEqual(Time.fixedTimeAsDouble,follower.LastStatePhysicsTimeS);
        Assert.AreEqual(position,root.transform.position);Assert.AreEqual(rotation,root.transform.rotation);
    }
    [Test]public void MissingOrNonObserverManifestIsRejected(){
        Assert.Throws<ArgumentException>(()=>NativeWorldCapture.ValidateManifest(null,new string[0]));
        Assert.Throws<ArgumentException>(()=>NativeWorldCapture.ValidateManifest(new NativeWorldCapture.Manifest{observer_only=false},new string[0]));
    }
}
