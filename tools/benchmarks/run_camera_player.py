"""Build or run only the no-control standalone camera laboratory on macOS."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from tools.benchmarks.run_surround_budget import measure, prepare
from tools.benchmarks.surround_budget import HERE, SOURCES, TRACK, require, sha

APP = "CameraBudgetLab.app"
LAB = ("StandaloneCameraBuild.cs", "StandaloneCameraProbe.cs")
ORDER = ("front", "staggered", "staggered", "front")


def digest_tree(path):
    return {str(p.relative_to(path)): sha(p) for p in sorted(path.rglob("*")) if p.is_file()}


def build(out, editor, library, limit):
    require(limit-time.time() > 420 and editor.is_file() and library.is_file(), "build preflight")
    out.mkdir()
    project = out/"project"
    prepare(project, out)
    scripts = project/"Assets/Scripts"
    plugins = project/"Assets/Plugins"
    plugins.mkdir(exist_ok=True)
    shutil.copy2(library, plugins/"libCameraWorker.dylib")
    (project/"CameraLab.private").touch()
    (scripts/"Editor/CameraWorker.cs").rename(scripts/"CameraWorker.cs")
    for name in LAB:
        shutil.copy2(HERE/name, out/name)
        shutil.copy2(out/name, (scripts/"Editor" if name == LAB[0] else scripts)/name)
    subprocess.run(["/usr/bin/clang", "-O2", "-Wall", "-Werror", "-framework", "IOKit",
                    "-framework", "CoreFoundation", str(out/"surround_host.c"), "-o",
                    str(out/"monitor")], check=True, timeout=45)
    cmd = [str(editor.resolve()), "-batchmode", "-projectPath", str(project), "-logFile",
           str(out/"build.log"), "-executeMethod", "StandaloneCameraBuild.Build",
           "-budgetTrack", str(TRACK), "-labOutput", str(out/APP)]
    measure(cmd, out, min(limit, time.time()+390), prefix="build-")
    app = out/APP
    exe, = (app/"Contents/MacOS").glob("*")
    plugin, = app.rglob("libCameraWorker.dylib")
    require(exe.is_file() and plugin.is_file(), "incomplete player")
    record = dict(authority=False, files=digest_tree(app), library=sha(library), track=sha(TRACK),
                  sources={name: sha(out/name) for name in (*SOURCES, *LAB)},
                  exe=str(exe.relative_to(app)), plugin=str(plugin.relative_to(app)), monitor=sha(out/"monitor"))
    (out/"build.json").write_text(json.dumps(record, indent=2))
    print("Standalone player built", exe, flush=True)


def check_build(lab):
    record = json.loads((lab/"build.json").read_text())
    require(record["authority"] is False and record["files"] == digest_tree(lab/APP)
            and record["track"] == sha(TRACK) and record["monitor"] == sha(lab/"monitor")
            and record["sources"] == {name: sha(HERE/name) for name in (*SOURCES, *LAB)},
            "standalone build or measurement inputs changed")
    return record


def compare(lab, out, limit, smoke):
    from tools.benchmarks.camera_player_memory import audit_arm, reference_differences, summarize
    order = ORDER[:2] if smoke else ORDER
    warmup, seconds = (2, 4) if smoke else (10, 110)
    duration = warmup + seconds
    require(limit-time.time() >= (duration+60)*len(order), "insufficient measurement window")
    out.mkdir()
    code = {name: sha(HERE/name) for name in ("observe_camera.py", "camera_pipeline.py",
            "camera_readiness.py", "camera_player_memory.py", "run_camera_player.py")}
    plan = dict(build=sha(lab/"build.json"), order=order, warmup=warmup, seconds=seconds,
                page_size=os.sysconf("SC_PAGE_SIZE"), code=code, smoke=smoke, command_authority=False)
    (out/"plan.json").write_text(json.dumps(plan, indent=2))
    results = []
    for i, arm in enumerate(order):
        require(time.time()+duration+60 < limit and sha(lab/"build.json") == plan["build"]
                and all(sha(HERE/name) == h for name, h in code.items()), "window or source changed")
        build_record = check_build(lab)
        run = out/f"{i}-{arm}"
        run.mkdir()
        shutil.copy2(lab/"monitor", run/"monitor")
        token = uuid4().hex
        cmd = [str(lab/APP/build_record["exe"]), "-batchmode", "-screen-fullscreen", "0",
               "-screen-width", "1280", "-screen-height", "720", "-logFile", str(run/"player.log"),
               "-labArm", arm, "-labDuration", str(duration), "-budgetOutput", str(run/"render"),
               "-budgetObserver", token]
        observer = [sys.executable, "-B", "-m", "tools.benchmarks.observe_camera", str(run),
                    str(lab/APP/build_record["plugin"]), "--standalone", "--token", token]
        print("Starting", run.name, duration, "seconds", flush=True)
        measure(cmd, run, min(limit, time.time()+duration+60), observer=observer)
        check_build(lab)
        result = audit_arm(run, lab, plan, arm)
        (run/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        results.append(result)
        print(run.name, "peak MiB", round(result["combined_peak"]/2**20, 1),
              "warning", result["pressure_max"], "stale", result["stale"], flush=True)
        if i+1 != len(order):
            time.sleep(3)
    summary = summarize(results, plan, reference_differences(out, order))
    (out/"comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print("Memory screen", summary["memory_clear"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "smoke", "compare"))
    parser.add_argument("lab", type=Path)
    parser.add_argument("--editor", type=Path)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--stop-by", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    lab = args.lab.resolve()
    limit = args.stop_by.timestamp()-30
    require(not lab.is_relative_to(HERE.parents[1]), "use a private folder outside the checkout")
    if args.action == "build":
        require(args.editor and args.library and not args.out, "specify editor and codec")
        build(lab, args.editor, args.library, limit)
    else:
        require(args.out and not args.editor and not args.library, "specify new --out")
        out = args.out.resolve()
        require(not out.is_relative_to(HERE.parents[1]) and not out.is_relative_to(lab),
                "use a fresh external folder")
        compare(lab, out, limit, args.action == "smoke")


if __name__ == "__main__":
    main()
