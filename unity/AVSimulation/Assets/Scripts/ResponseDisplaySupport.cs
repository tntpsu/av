using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using Newtonsoft.Json.Linq;
using UnityEngine;

/// <summary>Read-only host observations for the explicitly scoped response gate.</summary>
public sealed class ResponseDisplaySupport
{
    public const string EnvironmentName="AV_RESPONSE_OPERATING_PROFILE";
    public const string EnvironmentHash="AV_RESPONSE_OPERATING_PROFILE_SHA256";
    // Canonical sorted JSON; its hash is identical to the Python profile digest.
    public const string ProfileJson="{\"all_online_displays_awake_required\":true,\"cadence_policy\":\"original_awake_acquisition_and_current_feedback_deadlines\",\"console_unlocked_required\":true,\"display_regimes\":[\"awake\"],\"maximum_observation_age_s\":0.2,\"name\":\"b05_current_speed_display_on_v1\",\"render_clock\":\"display\",\"schema\":\"response_operating_profile_v1\",\"v_sync_count\":1}";
    public static string ProfileSha=>RoadJunctionSurface.Sha256(System.Text.Encoding.UTF8.GetBytes(ProfileJson));
    public sealed class Observation {
        public double started,completed;
        public bool available,consoleUnlocked,displayClock;
        public uint mainDisplay;
        public uint[] awakeDisplays;
        public string reason;
    }
    [Serializable] public sealed class Receipt {
        public string schema="native_response_operating_support_v1",operating_profile_sha256=ProfileSha;
        public double physics_time_s,operating_observation_age_s;
        public int unity_frame_count;
        public long operating_observation_seq;
        public bool operating_support_valid,command_authority=false,qualification_issued=false;
    }
    private Observation latest;
    private uint main;
    private uint[] topology;
    private long sequence;
    private bool valid;
    public long Sequence=>sequence;
    public double Age(double now)=>latest==null ? -1 : now-latest.started;
    public bool Supported(double now)=>valid&&Finite(now)&&Finite(Age(now))&&Age(now)>=0&&Age(now)<=.2;
    public Receipt Current(double physicsTime,int frame,double now)=>new Receipt {
        physics_time_s=physicsTime,unity_frame_count=frame,operating_observation_age_s=Age(now),
        operating_observation_seq=Sequence,operating_support_valid=Supported(now)};
    private static bool Finite(double value)=>!Double.IsNaN(value)&&!Double.IsInfinity(value);

    public void Observe(Observation observation)
    {
        sequence++;
        var previous=latest;latest=observation;
        valid=observation!=null&&observation.available&&observation.consoleUnlocked&&observation.displayClock&&
            Finite(observation.started)&&Finite(observation.completed)&&observation.started>=0&&
            observation.completed>=observation.started&&observation.completed-observation.started<=.2&&
            (previous==null||observation.started>previous.started&&observation.started-previous.started<=.2)&&observation.mainDisplay>0&&
            observation.awakeDisplays!=null&&observation.awakeDisplays.Length>0&&
            observation.awakeDisplays.All(x=>x>0)&&observation.awakeDisplays.Distinct().Count()==observation.awakeDisplays.Length&&
            observation.awakeDisplays.Contains(observation.mainDisplay);
        if(!valid)return;
        var ids=observation.awakeDisplays.OrderBy(x=>x).ToArray();
        if(topology==null){topology=ids;main=observation.mainDisplay;}
        else if(main!=observation.mainDisplay||!topology.SequenceEqual(ids))valid=false;
    }

    public static void VerifyProfile(JObject value,string hash)
    {
        if(value==null||!JToken.DeepEquals(value,JObject.Parse(ProfileJson))||hash!=ProfileSha)
            throw new ArgumentException("Exact supported display-on operating profile required");
    }
    public static bool SelectedEnvironment()
    {
        string name=Environment.GetEnvironmentVariable(EnvironmentName),hash=Environment.GetEnvironmentVariable(EnvironmentHash);
        if(String.IsNullOrEmpty(name)&&String.IsNullOrEmpty(hash))return false;
        if(name!="b05_current_speed_display_on_v1"||hash!=ProfileSha)
            throw new ArgumentException("Complete exact native operating profile environment required");
        return true;
    }
    public static ResponseDisplaySupport LoadEnvironment()
    {
        if(!SelectedEnvironment())return null;
        var result=new ResponseDisplaySupport();result.Observe(Capture());
        if(!result.Supported(Time.realtimeSinceStartupAsDouble))throw new ArgumentException("Current display-on console/clock support required");
        return result;
    }

    public static Observation Capture()
    {
        var sample=new Observation {started=Time.realtimeSinceStartupAsDouble,reason="host_state_unavailable"};
        try {
            if(Application.platform!=RuntimePlatform.OSXPlayer&&Application.platform!=RuntimePlatform.OSXEditor)return sample;
            sample.displayClock=RunInBackground.Clock==RunInBackground.RenderClock.Display&&QualitySettings.vSyncCount==1;
            var ids=new uint[32];uint count;
            if(CGGetOnlineDisplayList((uint)ids.Length,ids,out count)!=0||count==0||count>=ids.Length)return sample;
            sample.mainDisplay=CGMainDisplayID();
            sample.awakeDisplays=ids.Take((int)count).ToArray();
            if(sample.awakeDisplays.Any(id=>CGDisplayIsOnline(id)==0||CGDisplayIsAsleep(id)!=0)||
                CGDisplayIsActive(sample.mainDisplay)==0)return sample;
            sample.consoleUnlocked=UnlockedConsole();
            sample.available=true;sample.reason="actual_display_and_console_observed";
            return sample;
        }
        catch(Exception error) {sample.reason=error.GetType().Name;return sample;}
        finally {sample.completed=Time.realtimeSinceStartupAsDouble;}
    }

    // CoreGraphics and IOKit calls only read current state; no focus, power or
    // authentication API is invoked. Each copied CF object/root handle is freed.
    // https://developer.apple.com/documentation/iokit/1514878-ioregistrygetrootentry
    // https://developer.apple.com/documentation/coregraphics/cggetonlinedisplaylist(_:_:_:)
    private const string CG="/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics";
    private const string CF="/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation";
    private const string IO="/System/Library/Frameworks/IOKit.framework/IOKit";
    [DllImport(CG)] private static extern int CGGetOnlineDisplayList(uint maximum,[Out] uint[] ids,out uint count);
    [DllImport(CG)] private static extern uint CGMainDisplayID();
    [DllImport(CG)] private static extern uint CGDisplayIsOnline(uint id);
    [DllImport(CG)] private static extern uint CGDisplayIsAsleep(uint id);
    [DllImport(CG)] private static extern uint CGDisplayIsActive(uint id);
    [DllImport(IO)] private static extern uint IORegistryGetRootEntry(uint port);
    [DllImport(IO)] private static extern IntPtr IORegistryEntryCreateCFProperty(uint entry,IntPtr key,IntPtr allocator,uint options);
    [DllImport(IO)] private static extern int IOObjectRelease(uint entry);
    [DllImport(CF)] private static extern void CFRelease(IntPtr value);
    [DllImport(CF)] private static extern byte CFEqual(IntPtr first,IntPtr second);
    [DllImport(CF)] private static extern ulong CFGetTypeID(IntPtr value);
    [DllImport(CF)] private static extern ulong CFBooleanGetTypeID();
    [DllImport(CF)] private static extern byte CFBooleanGetValue(IntPtr value);
    [DllImport(CF)] private static extern ulong CFNumberGetTypeID();
    [DllImport(CF)] [return: MarshalAs(UnmanagedType.I1)] private static extern bool CFNumberGetValue(IntPtr value,int type,out long number);
    [DllImport(CF)] private static extern ulong CFArrayGetTypeID();
    [DllImport(CF)] private static extern long CFArrayGetCount(IntPtr value);
    [DllImport(CF)] private static extern IntPtr CFArrayGetValueAtIndex(IntPtr value,long index);
    [DllImport(CF)] private static extern ulong CFDictionaryGetTypeID();
    [DllImport(CF)] private static extern IntPtr CFDictionaryGetValue(IntPtr value,IntPtr key);
    [DllImport(CF)] private static extern IntPtr CFStringCreateWithCString(IntPtr allocator,string text,uint encoding);
    [DllImport("/usr/lib/libSystem.B.dylib")] private static extern uint getuid();
    private static IntPtr Get(IntPtr dictionary,string name)
    {
        if(dictionary==IntPtr.Zero||CFGetTypeID(dictionary)!=CFDictionaryGetTypeID())throw new ArgumentException("Host dictionary unavailable");
        IntPtr key=CFStringCreateWithCString(IntPtr.Zero,name,0x08000100);
        if(key==IntPtr.Zero)throw new ArgumentException("Host field unavailable");
        try{return CFDictionaryGetValue(dictionary,key);}finally{CFRelease(key);}
    }
    private static bool? Flag(IntPtr dictionary,string name)
    {
        return FlagValue(Get(dictionary,name));
    }
    private static bool? FlagValue(IntPtr value)
    {
        if(value==IntPtr.Zero)return null;
        if(CFGetTypeID(value)!=CFBooleanGetTypeID())throw new ArgumentException("Explicit host boolean required");
        return CFBooleanGetValue(value)!=0;
    }
    private static IntPtr CopyConsoleProperty(uint root,string name)
    {
        IntPtr key=CFStringCreateWithCString(IntPtr.Zero,name,0x08000100);
        if(key==IntPtr.Zero)throw new ArgumentException("Host field unavailable");
        try{return IORegistryEntryCreateCFProperty(root,key,IntPtr.Zero,0);}finally{CFRelease(key);}
    }
    private static bool SameProperty(IntPtr first,IntPtr second)=>
        first==IntPtr.Zero||second==IntPtr.Zero ? first==second : CFEqual(first,second)!=0;
    private static bool StableConsoleProperties(IntPtr users,IntPtr rootLock,IntPtr nextUsers,IntPtr nextLock)=>
        SameProperty(users,nextUsers)&&SameProperty(rootLock,nextLock);
    private static bool UnlockedConsole()
    {
        uint root=IORegistryGetRootEntry(0);if(root==0)return false;
        IntPtr users=IntPtr.Zero,rootLock=IntPtr.Zero,nextUsers=IntPtr.Zero,nextLock=IntPtr.Zero;
        try {
            // Copy only the two properties used below. Copying the entire Root
            // registry costs milliseconds per frame on the actual host. Read
            // both twice, without caching, and refuse a transition/mixed sample.
            users=CopyConsoleProperty(root,"IOConsoleUsers");rootLock=CopyConsoleProperty(root,"IOConsoleLocked");
            nextUsers=CopyConsoleProperty(root,"IOConsoleUsers");nextLock=CopyConsoleProperty(root,"IOConsoleLocked");
            if(!StableConsoleProperties(users,rootLock,nextUsers,nextLock))return false;
            return ConsolePropertiesUnlocked(nextUsers,nextLock);
        }
        finally {
            foreach(var value in new[]{users,rootLock,nextUsers,nextLock})if(value!=IntPtr.Zero)CFRelease(value);
            IOObjectRelease(root);
        }
    }
    private static bool ConsolePropertiesUnlocked(IntPtr users,IntPtr rootLockValue)
    {
            if(users==IntPtr.Zero||CFGetTypeID(users)!=CFArrayGetTypeID())return false;
            long count=CFArrayGetCount(users);if(count<1||count>128)return false;
            int active=0;IntPtr current=IntPtr.Zero;
            for(long i=0;i<count;i++) {
                var row=CFArrayGetValueAtIndex(users,i);
                if(Flag(row,"kCGSSessionOnConsoleKey")!=true)continue;
                active++;
                var id=Get(row,"kCGSSessionUserIDKey");long uid;
                if(id!=IntPtr.Zero&&CFGetTypeID(id)==CFNumberGetTypeID()&&CFNumberGetValue(id,4,out uid)&&uid==getuid())current=row;
            }
            if(active!=1||current==IntPtr.Zero)return false;
            var rootLock=FlagValue(rootLockValue);var sessionLock=Flag(current,"CGSSessionScreenIsLocked");
            if(!rootLock.HasValue&&!sessionLock.HasValue)return false;
            if(!sessionLock.HasValue&&Flag(current,"kCGSessionLoginDoneKey")!=true)return false;
            return rootLock!=true&&sessionLock!=true;
    }
}
