using System;
using System.IO;
using System.Globalization;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
[InitializeOnLoad]
public static class C31ParameterBuildHarness
{
    [Serializable] public sealed class FilePin { public string relative_path,sha256; }
    [Serializable] public sealed class OperatingPin {
        public string schema="unity_departure_operating_parameters_v1",engine_version,car_name;
        public double maximum_own_speed_mps,physics_step_s;
        public bool source_is_editor=true,play_mode,drive_started=false,corrected_input_native_parse_pass;
        public FilePin[] files;
    }
    static C31ParameterBuildHarness() { CancelAutoPlay(); }
    private static void CancelAutoPlay() {
        var flags=System.Reflection.BindingFlags.NonPublic|System.Reflection.BindingFlags.Static;
        typeof(AutoPlayScene).GetField("autoPlayEnabled",flags).SetValue(null,false);
        typeof(AutoPlayScene).GetField("hasAutoPlayed",flags).SetValue(null,true);
        var method=typeof(AutoPlayScene).GetMethod("EnterPlayMode",flags);
        EditorApplication.delayCall-=(EditorApplication.CallbackFunction)Delegate.CreateDelegate(typeof(EditorApplication.CallbackFunction),method);
        if(EditorApplication.isPlaying||EditorApplication.isPlayingOrWillChangePlaymode)
            throw new Exception("Non-driving harness refuses play mode");
    }
    public static void Build() {
        CancelAutoPlay();
        Debug.Log("C31_BUILD_NON_DRIVING play_mode="+EditorApplication.isPlaying);
        BuildPlayerCLI.BuildMacPlayer();
    }
    private static string R(double value) => value.ToString("R",CultureInfo.InvariantCulture);
    public static void Run()
    {
        try {
            CancelAutoPlay();
            string path=Environment.GetEnvironmentVariable("AV_DEPARTURE_PROBE_MANIFEST");
            string raw=File.ReadAllText(path);
            var p=JsonUtility.FromJson<ResponseDepartureExperiment.Manifest>(raw);
            EditorSceneManager.OpenScene("Assets/Scenes/OvalTrackScene.unity");
            var cars=UnityEngine.Object.FindObjectsByType<CarController>(FindObjectsInactive.Include,FindObjectsSortMode.None);
            if(cars.Length!=1)throw new Exception("Expected one instantiated car, got "+cars.Length);
            var car=cars[0];
            Debug.Log("DEPARTURE_DIAG actual_own="+R(car.maxSpeed)+" registered_own="+R(p.maximum_own_speed_mps)+
                " actual_dt="+R(Time.fixedDeltaTime)+" registered_dt="+R(p.physics_step_s));
            Debug.Log("DEPARTURE_DIAG own_error="+R(p.own_station_error_m)+" expected="+R(.1)+
                " actor_error="+R(p.actor_station_error_m)+" horizon="+R(p.horizon_s));
            Debug.Log("DEPARTURE_DIAG equality own="+(p.maximum_own_speed_mps==car.maxSpeed)+
                " dt="+(p.physics_step_s==(double)Time.fixedDeltaTime)+" own_error="+(p.own_station_error_m==.1)+
                " actor_error="+(p.actor_station_error_m==1)+" horizon="+(p.horizon_s==12));
            Debug.Log("DEPARTURE_DIAG window="+R(p.signal_start_time_s)+","+R(p.start_time_s)+","+R(p.end_time_s)+","+R(p.signal_end_time_s));
            Debug.Log("DEPARTURE_DIAG parsed_manifest="+JsonUtility.ToJson(p));
            string trackPath=Environment.GetEnvironmentVariable("AV_DEPARTURE_PROBE_TRACK");
            var track=TrackLoader.LoadFromText(File.ReadAllText(trackPath));
            try {
                ResponseDepartureExperiment.Parse(raw,RoadJunctionSurface.Sha256(System.Text.Encoding.UTF8.GetBytes(raw)),
                    track,p.track_sha256,p.surface_sha256,p.native_tree,car.maxSpeed,Time.fixedDeltaTime);
                Debug.Log("DEPARTURE_DIAG Parse PASS");
            } catch(Exception error) {Debug.Log("DEPARTURE_DIAG Parse REJECT: "+error);}
            p.physics_step_s=(double)Time.fixedDeltaTime;
            p.maximum_own_speed_mps=(double)car.maxSpeed;
            string corrected=JsonUtility.ToJson(p);
            ResponseDepartureExperiment.Parse(corrected,RoadJunctionSurface.Sha256(System.Text.Encoding.UTF8.GetBytes(corrected)),
                track,p.track_sha256,p.surface_sha256,p.native_tree,car.maxSpeed,Time.fixedDeltaTime);
            Debug.Log("DEPARTURE_DIAG corrected exact native values Parse PASS");
            string root=Directory.GetParent(Application.dataPath).FullName;
            string[] files={"Assets/Scripts/CarController.cs","Assets/Scripts/CarController.cs.meta",
                "Assets/Prefabs/CarPrefab.prefab","Assets/Prefabs/CarPrefab.prefab.meta","Assets/Scenes/OvalTrackScene.unity",
                "ProjectSettings/TimeManager.asset","ProjectSettings/EditorBuildSettings.asset","ProjectSettings/ProjectVersion.txt"};
            var pins=new FilePin[files.Length];
            for(int i=0;i<files.Length;i++)pins[i]=new FilePin { relative_path=files[i],sha256=RoadJunctionSurface.Sha256(File.ReadAllBytes(Path.Combine(root,files[i]))) };
            var receipt=new OperatingPin {engine_version=Application.unityVersion,car_name=car.name,
                maximum_own_speed_mps=car.maxSpeed,physics_step_s=Time.fixedDeltaTime,play_mode=EditorApplication.isPlaying,
                corrected_input_native_parse_pass=true,files=pins};
            string output=Environment.GetEnvironmentVariable("AV_DEPARTURE_PROBE_OUTPUT");
            if(File.Exists(output))throw new Exception("Probe output already exists");
            File.WriteAllText(output,JsonUtility.ToJson(receipt,true));
            File.WriteAllText(output+".corrected-input.json",corrected);
        } catch(Exception error) {Debug.LogError("DEPARTURE_DIAG probe failed: "+error);EditorApplication.Exit(1);return;}
        EditorApplication.Exit(0);
    }
}
