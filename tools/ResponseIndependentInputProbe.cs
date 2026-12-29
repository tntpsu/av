#if UNITY_EDITOR
using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using UnityEngine;
using UnityEditor;

// Editor-only input/mechanism preflight, copied to an isolated project.
// No play mode, camera, native player build, control command or driving credit.
public static class ResponseIndependentInputProbe
{
    private static string Arg(string name)
    {
        var args=Environment.GetCommandLineArgs();
        for(int i=0;i+1<args.Length;i++)if(args[i]==name)return args[i+1];
        throw new ArgumentException("Missing probe argument "+name);
    }

    public static void Run()
    {
        string output=Arg("-probeOutput");
        try
        {
            if(EditorApplication.isPlayingOrWillChangePlaymode || Application.isPlaying)
                throw new InvalidOperationException("Non-driving editor context required");
            var roster=JObject.Parse(File.ReadAllText(Arg("-probeRoster")));
            var worlds=new JArray();
            foreach(var item in (JArray)roster["worlds"])
            {
                string path=(string)item["track"];
                var cfg=TrackLoader.LoadFromText(File.ReadAllText(path));
                var native=TrackBuilder.BuildPath(cfg,Vector3.zero);
                var limits=new JArray();
                foreach(var station in (JArray)item["limit_sample_stations_m"])
                    limits.Add(new JObject {["station_m"]=(double)station,
                        ["speed_limit_mps"]=native.GetSpeedLimitAtDistance((float)station)});
                worlds.Add(new JObject {["scene_key"]=(string)item["scene_key"],
                    ["track"]=path,["parsed_config"]=JObject.FromObject(cfg),
                    ["native_path_length_m"]=native.TotalLength,
                    ["native_path_points"]=native.Points.Count,["speed_limit_samples"]=limits});
            }
            var responses=new JArray();
            double dt=(double)roster["physics_step_s"];
            foreach(string mode in new[]{"open","hold","close"})foreach(int role in new[]{-1,1})
            {
                var r=new DriverGapResponse(DriverGapResponse.ParseMode(mode),1.5,.75,1,2,75);
                var phases=new HashSet<int>();float speed=9f;float speed8=9f;
                double maxOffset=0;int initialRole=0;
                for(int i=0;i<(int)Math.Ceiling(45/dt);i++)
                {
                    double t=i*dt;
                    r.Observe(t<20,t<20?2:-1,2,true,role*30.0);
                    float desired=r.Step(9f,dt);phases.Add(r.Phase);
                    if(t<8)initialRole=r.Role;
                    float accel=TrackWaypointFollower.IdmAcceleration(speed,desired,1e6f,0,1.5f,2f,2f,3f);
                    speed=Mathf.Max(0,speed+accel*(float)dt);
                    if(t<=8)speed8=speed;
                    maxOffset=Math.Max(maxOffset,Math.Abs(r.OffsetMps));
                }
                responses.Add(new JObject {["mode"]=mode,["initial_role"]=role,
                    ["observed_initial_role"]=initialRole,["speed_change_8s"]=speed8-9f,
                    ["phases"]=new JArray(phases.OrderBy(x=>x)),["maximum_absolute_offset_mps"]=maxOffset,
                    ["final_phase"]=r.Phase,["final_offset_mps"]=r.OffsetMps});
            }
            var result=new JObject {["schema"]="native_independent_input_probe_v1",
                ["status"]="NATIVE_PARSE_AND_MECHANISM_POTENTIAL_ONLY",
                ["play_mode"]=EditorApplication.isPlayingOrWillChangePlaymode,
                ["drive_started"]=false,["worlds"]=worlds,["responses"]=responses,
                ["actual_driving_or_camera_feasibility_proven"]=false,
                ["qualification_issued"]=false};
            if(File.Exists(output))throw new IOException("Probe output must be new");
            File.WriteAllText(output,result.ToString()+"\n");
            EditorApplication.Exit(0);
        }
        catch(Exception error)
        {
            Debug.LogException(error);
            if(!File.Exists(output))File.WriteAllText(output,new JObject {
                ["schema"]="native_independent_input_probe_v1",["status"]="FAILED",
                ["error"]=error.ToString(),["drive_started"]=false,["qualification_issued"]=false}.ToString());
            EditorApplication.Exit(2);
        }
    }
}
#endif
