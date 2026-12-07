using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using NUnit.Framework;
using UnityEngine;

public class RoadNetworkGeometryTests
{
    private static string SourceHash = new string('b', 64);
    private static string TinyJson()
    {
        return "{\"schema_version\":\"road_network_geometry_v1\",\"source_sha256\":\"" + new string('a',64) +
            "\",\"source_file_sha256\":\"" + SourceHash + "\",\"root_road_id\":\"road\",\"branch_control_supported\":false," +
            "\"roads\":[{\"id\":\"road\",\"length_plan_m\":20,\"points\":[{\"x\":0,\"y\":0,\"z\":0},{\"x\":0,\"y\":0,\"z\":10},{\"x\":0,\"y\":0,\"z\":20}]," +
            "\"plan_stations_m\":[0,10,20],\"surface_stations_m\":[0,10,20]}]}";
    }
    private static string Hash(byte[] bytes)
    {
        using(var sha = SHA256.Create())
            return BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
    }

    [Test]
    public void OpenEndpointDoesNotWrapAndRoadsAreReadOnly()
    {
        var network = RoadNetworkGeometry.LoadJson(TinyJson(), SourceHash);
        var road = network.Roads["road"];
        Assert.AreEqual(20, road.PointAtPlanStation(20).z);
        Assert.AreEqual(20, road.PointAtPlanStation(20 + 1e-10).z);
        Assert.AreEqual(5, road.PointAtPlanStation(5).z);
        Assert.Throws<ArgumentException>(() => road.PointAtPlanStation(20.001));
        Assert.Throws<ArgumentException>(() => road.PointAtPlanStation(-.001));
        Assert.Throws<ArgumentException>(() => road.PointAtPlanStation(double.NaN));
        Assert.Throws<NotSupportedException>(() => ((IDictionary<string,RoadNetworkGeometry.Road>)network.Roads).Add("other", road));
        Assert.IsFalse(network.BranchControlSupported);
    }

    [TestCase("schema")]
    [TestCase("authority")]
    [TestCase("plan")]
    [TestCase("surface")]
    [TestCase("source")]
    public void InvalidGeometryOrSourceNeverLoads(string defect)
    {
        string json=TinyJson();
        if(defect=="schema") json=json.Replace("road_network_geometry_v1", "future_schema");
        else if(defect=="authority") json=json.Replace("branch_control_supported\":false", "branch_control_supported\":true");
        else if(defect=="plan") json=json.Replace("plan_stations_m\":[0,10,20]", "plan_stations_m\":[0,0,20]");
        else if(defect=="surface") json=json.Replace("surface_stations_m\":[0,10,20]", "surface_stations_m\":[0,9,20]");
        else json=json.Replace(SourceHash,new string('c',64));
        Assert.Throws<ArgumentException>(() => RoadNetworkGeometry.LoadJson(json,SourceHash));
    }

    [Test]
    public void PythonExportHasTheSameUnityWorldAxesAndConnectedLaneOrigin()
    {
        string root=Path.GetFullPath(Path.Combine(Application.dataPath,"../../.."));
        string path=Path.Combine(root,"tests/fixtures/o4_road_network_geometry.json");
        string yaml=Path.Combine(root,"tests/fixtures/o4_road_network_geometry.yml");
        var network=RoadNetworkGeometry.LoadFile(path,Hash(File.ReadAllBytes(path)),Hash(File.ReadAllBytes(yaml)));
        Assert.AreEqual(3,network.Roads.Count);
        float angle=37*Mathf.Deg2Rad;
        Vector3 forward=new Vector3(Mathf.Sin(angle),0,Mathf.Cos(angle));
        Vector3 right=new Vector3(Mathf.Cos(angle),0,-Mathf.Sin(angle));
        Vector3 origin=new Vector3(20,3,-18);
        Vector3 expected=origin+800*forward+3.6f*right;
        Assert.Less(Vector3.Distance(expected,network.Roads["exit"].PointAtPlanStation(0)),.002f);
        Assert.Less(Vector3.Distance(origin+800*forward,network.Roads["main"].PointAtPlanStation(800)),.002f);
        Assert.Less(Vector3.Distance(expected+20*forward,network.Roads["exit"].PointAtPlanStation(20)),.002f);
        Assert.Throws<ArgumentException>(() => RoadNetworkGeometry.LoadFile(path,new string('0',64),Hash(File.ReadAllBytes(yaml))));
    }
}
