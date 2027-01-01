"""Explicit, single static graphics probe in a fresh, disposable macOS project."""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import time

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


def measure(cmd, out: Path, deadline: float):
    (out / "invocation.json").write_text(json.dumps(cmd, indent=2))
    if time.time() >= deadline:
        raise TimeoutError("Launch window closed")
    with (out / "host.csv").open("x") as stream, subprocess.Popen(cmd) as editor:
        monitor = None
        try:
            monitor = subprocess.Popen([str(out / "monitor"), str(editor.pid)], stdout=stream)
            while editor.poll() is None:
                if monitor.poll() is not None and editor.poll() is None:
                    raise RuntimeError("Monitor ended before the editor")
                if time.time() >= deadline:
                    raise RuntimeError("Editor reached cutoff")
                time.sleep(.25)
        finally:
            if editor.poll() is None:
                editor.terminate()
                try:
                    editor.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    editor.kill()
                    editor.wait()
            if monitor:
                try:
                    monitor.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()
        (out / "exit.json").write_text(json.dumps(
            {"editor": editor.returncode, "monitor": monitor.returncode}))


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
    args = parser.parse_args()
    out = args.out.resolve()
    stop = args.stop_by.timestamp()
    if out.is_relative_to(HERE.parents[1]) or not args.editor.is_file():
        parser.error("Use an external scratch location and the matching Unity Editor executable")
    if stop - time.time() < 120 + 12 * (args.seconds + 1):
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
    measure(cmd, out, min(stop - 15, time.time() + 360))
    result = audit(out, args.seconds)
    (out / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(out / "audit.json")


if __name__ == "__main__":
    main()
