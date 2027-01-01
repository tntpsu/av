"""Explicit, single static graphics probe in a fresh, disposable macOS project."""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import json
import os
import sys
import shutil
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

from tools.benchmarks.surround_budget import HERE, TRACK, SOURCES, audit

PROJECT = HERE.parents[1] / "unity/AVSimulation"


def timebase():
    """Convert proc_pid_rusage CPU ticks using the acquisition Mac's Mach clock."""
    class Timebase(ctypes.Structure):
        _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]

    scale = Timebase()
    if ctypes.CDLL(None).mach_timebase_info(ctypes.byref(scale)) != 0 or not scale.denom:
        raise RuntimeError("Cannot read Mach timebase")
    return {"numer": scale.numer, "denom": scale.denom}


def prepare(project: Path, out: Path):
    """Never edit the checked-in project. -executeMethod otherwise schedules Play Mode."""
    project.mkdir()
    for folder in ("Assets", "Packages", "ProjectSettings"):
        shutil.copytree(PROJECT / folder, project / folder,
                        ignore=shutil.ignore_patterns("AutoPlayScene.cs", "AutoPlayScene.cs.meta"))
    for name in SOURCES:
        shutil.copy2(HERE / name, out / name)
    for source in SOURCES:
        if source.endswith(".cs"):
            shutil.copy2(out / source, project / "Assets/Scripts/Editor" / source)


def stop_owned(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=4)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def measure(cmd, out: Path, deadline: float, *, observer=None, prefix=""):
    """Start the observer only when the warmed editor requests a calibration."""
    (out / (prefix+"invocation.json")).write_text(json.dumps(cmd, indent=2))
    if time.time() >= deadline:
        raise TimeoutError("Launch window closed")
    with ExitStack() as scope:
        children = {}

        def save_exit():
            status = {key: child.poll() for key, child in children.items()}
            (out / (prefix+"exit.json")).write_text(json.dumps(status))

        scope.callback(save_exit)

        def tracked(name, command, log):
            stream = scope.enter_context((out/log).open("x"))
            process = subprocess.Popen(command)
            scope.callback(stop_owned, process)
            children[name] = process
            meter = subprocess.Popen([str(out/"monitor"), str(process.pid)], stdout=stream)
            scope.callback(stop_owned, meter)
            children["monitor" if name == "editor" else name+"_monitor"] = meter

        tracked("editor", cmd, prefix+"host.csv")
        while True:
            if time.time() >= deadline:
                raise TimeoutError("Probe reached cutoff")
            if observer and "observer" not in children and (out/"render/prime-request.txt").exists():
                tracked("observer", observer, "observer-host.csv")
            status = {key: p.poll() for key, p in children.items()}
            if any(code not in (None, 0) for code in status.values()):
                raise RuntimeError(f"Probe process failed {status}")
            for key in ("editor", "observer"):
                monitor = "monitor" if key == "editor" else "observer_monitor"
                if status.get(monitor) == 0 and children[key].poll() is None:
                    raise RuntimeError(f"{key} monitor stopped early")
            if observer and status["editor"] == 0 and "observer" not in children:
                raise RuntimeError("Editor ended without a readiness request")
            if observer and status.get("observer") == 0 and not (out/"render/finished.txt").exists():
                raise RuntimeError("Observer stopped early")
            if all(code == 0 for code in status.values()):
                break
            time.sleep(.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="unused local folder outside the repository")
    parser.add_argument("--editor", required=True, type=Path)
    parser.add_argument("--seconds", required=True, type=int, choices=range(1, 11))
    parser.add_argument("--stop-by", required=True, type=datetime.fromisoformat,
                        help="local or offset timestamp before the next protected window")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--jpeg", action="store_true")
    mode.add_argument("--worker-library", type=Path)
    mode.add_argument("--serial-library", type=Path)
    parser.add_argument("--producer-only", action="store_true",
                        help="explicit codec control, without the lane observer or readiness credit")
    args = parser.parse_args()
    observe = bool(args.worker_library or args.serial_library) and not args.producer_only
    out = args.out.resolve()
    stop = args.stop_by.timestamp()
    if out.is_relative_to(HERE.parents[1]) or not args.editor.is_file():
        parser.error("Use an external scratch location and the matching Unity Editor executable")
    if stop - time.time() < (180 if observe else 120) + 12 * (args.seconds + 1):
        parser.error("Insufficient time for import and both passes")
    out.mkdir()
    project = out / "project"
    prepare(project, out)
    (out / "timebase.json").write_text(json.dumps(timebase()))
    subprocess.run(["/usr/bin/clang", "-O2", "-Wall", "-Werror", "-framework", "IOKit",
                    "-framework", "CoreFoundation", str(out / SOURCES[1]), "-o", str(out / "monitor")],
                   check=True)
    cmd = [str(args.editor.resolve()), "-batchmode", "-projectPath", str(project),
           "-logFile", str(out / "editor.log"), "-executeMethod", "SurroundBudgetCLI.Measure",
           "-budgetOutput", str(out / "render"), "-budgetSeconds", str(args.seconds),
           "-budgetTrack", str(TRACK)]
    if args.jpeg:
        cmd.append("-budgetEncode")
    library = args.worker_library or args.serial_library
    if library:
        plugins = project / "Assets/Plugins"
        plugins.mkdir(exist_ok=True)
        shutil.copy2(library, plugins / "libCameraWorker.dylib")
        shutil.copy2(HERE / "camera_worker.cpp", out / "camera_worker.cpp")
        cmd += ["-budgetNative", "native-worker" if args.worker_library else "native-sync"]
    observer = None
    deadline = min(stop - 15, time.time() + 360)
    if observe:
        # Release the import process and its temporary allocations before loading torch.
        bootstrap = cmd[:cmd.index("-logFile")] + ["-logFile", str(out/"import.log"), "-quit"]
        measure(bootstrap, out, deadline, prefix="import-")
        if deadline - time.time() < 60 + 12*(args.seconds+1):
            raise TimeoutError("Insufficient time after import")
        token = uuid4().hex
        cmd += ["-budgetObserver", token]
        observer = [sys.executable, "-B", "-m", "tools.benchmarks.observe_camera", str(out),
                    str(plugins / "libCameraWorker.dylib"), "--seconds", str(args.seconds),
                    "--token", token]
    measure(cmd, out, deadline, observer=observer)
    result = audit(out, args.seconds)
    (out / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if observe:
        from tools.benchmarks.camera_readiness import review
        check = review(out, token, os.sysconf("SC_PAGE_SIZE"))
        (out/"readiness.json").write_text(json.dumps(check, indent=2))
        print("Startup and memory screen", "PASS" if check["startup_and_memory_pass"] else "HOLD")
    print(out / "audit.json")


if __name__ == "__main__":
    main()
