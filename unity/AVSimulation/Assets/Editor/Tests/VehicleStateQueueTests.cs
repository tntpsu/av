using System.Collections;
using System.Reflection;
using NUnit.Framework;
using UnityEngine;

// Exercise the actual sender queue without opening a socket or advancing Unity time.
public class VehicleStateQueueTests
{
    const BindingFlags Hidden = BindingFlags.Instance | BindingFlags.NonPublic;
    GameObject car;
    AVBridge bridge;

    [SetUp]
    public void SetUp()
    {
        car = new GameObject("vehicle queue test");
        bridge = car.AddComponent<AVBridge>();
    }

    [TearDown]
    public void TearDown() => Object.DestroyImmediate(car);

    FieldInfo Field(string name) => typeof(AVBridge).GetField(name, Hidden);
    IEnumerator Worker() => (IEnumerator)typeof(AVBridge).GetMethod("VehicleStateSendWorker", Hidden)
        .Invoke(bridge, null);

    [Test]
    public void SecondWorkerCannotStealPendingReceiptsOrReleaseTheOwner()
    {
        Field("vehicleSenderActive").SetValue(bridge, true);
        var enqueue = typeof(AVBridge).GetMethod("EnqueueVehicleStateSend", Hidden);
        var packets = new SyncPacketSourceBundleContext[5];
        for (int i = 0; i < packets.Length; i++)
        {
            packets[i] = new SyncPacketSourceBundleContext { packetKey = "test-" + i };
            enqueue.Invoke(bridge, new object[] { new VehicleState { requestId = i }, i, packets[i] });
        }
        Assert.IsFalse(Worker().MoveNext());
        Assert.IsTrue((bool)Field("vehicleSenderActive").GetValue(bridge));
        Assert.AreEqual(4, Field("stateQueueHighWater").GetValue(bridge));
        Assert.AreEqual(1, Field("stateSuperseded").GetValue(bridge));
        Assert.IsTrue(packets[0].supersededBeforeSend);
        Assert.AreEqual("vehicle_superseded_before_send", packets[0].closeReason);
        int next = 1;
        foreach (var pending in (IEnumerable)Field("pendingVehicleStateSends").GetValue(bridge))
        {
            var bundle = pending.GetType().GetField("bundle").GetValue(pending);
            Assert.AreSame(packets[next], bundle);
            Assert.IsFalse(packets[next].vehicleStateSent);
            Assert.IsFalse(packets[next++].supersededBeforeSend);
        }
        Assert.AreEqual(5, next);
    }

    [Test]
    public void EmptyDrainRelinquishesOwnership()
    {
        Assert.IsFalse(Worker().MoveNext());
        Assert.IsFalse((bool)Field("vehicleSenderActive").GetValue(bridge));
    }
}
