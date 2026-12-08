using System;
using System.IO;
using NUnit.Framework;
using UnityEngine;
public class JunctionMountedCameraTests {
 [Test] public void ActualRuntimeOpticsOverrideBareCameraWithoutChangingScreenFlag() {
  var obj=new GameObject("StaticCameraTest");var camera=obj.AddComponent<Camera>();var capture=obj.AddComponent<CameraCapture>();
  try {capture.targetCamera=camera;camera.fieldOfView=50;capture.cameraFieldOfView=84.93f;capture.captureWidth=640;capture.captureHeight=480;capture.enforceQualityLevel=false;capture.enforceScreenResolution=true;
   int w=Screen.width,h=Screen.height;JunctionMountedCameraCLI.ApplyActualOptics(capture);
   Assert.AreEqual(84.93f,camera.fieldOfView);Assert.AreEqual(4f/3,camera.aspect);Assert.IsTrue(capture.enforceScreenResolution);Assert.AreEqual(w,Screen.width);Assert.AreEqual(h,Screen.height);
  } finally {UnityEngine.Object.DestroyImmediate(obj);}
 }
 [Test] public void ChangedProducerSourceNeverValidates() {
  string path=Path.Combine(Path.GetTempPath(),"o4-source-"+Guid.NewGuid()+".txt");
  try {File.WriteAllText(path,"before");var sources=new JunctionMountedCameraCLI.Sources {unity_version=Application.unityVersion,files=new[]{new JunctionMountedCameraCLI.FilePin {path=path,sha256=RoadJunctionSurface.Sha256(File.ReadAllBytes(path))}}};JunctionMountedCameraCLI.VerifySources(sources);File.WriteAllText(path,"after");Assert.Throws<ArgumentException>(()=>JunctionMountedCameraCLI.VerifySources(sources));}
  finally {if(File.Exists(path))File.Delete(path);}
 }
 [Test] public void SourceManifestRequiresExactUnityVersionAndPins() {
  Assert.Throws<ArgumentException>(()=>JunctionMountedCameraCLI.VerifySources(null));
  Assert.Throws<ArgumentException>(()=>JunctionMountedCameraCLI.VerifySources(new JunctionMountedCameraCLI.Sources {unity_version="other",files=new JunctionMountedCameraCLI.FilePin[0]}));
 }
}
