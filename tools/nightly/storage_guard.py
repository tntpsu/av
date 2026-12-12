"""Reserve capture space and supervise only the process group this helper starts.

The estimate includes full-rate images even for strided maintenance captures.
It is an admission estimate, not an APFS quota. Actual free space is polled during
the run; an interrupted recording is retained and the helper returns nonzero.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

GIB = 2**30
CAPTURE_BYTES_PER_SECOND = 3_630_000  # 3.3 MB/s plus ten percent, without float rounding


def option(args: list[str], name: str, default: str | None = None) -> str | None:
    value = default
    for i, arg in enumerate(args):
        if arg == name:
            if i + 1 == len(args):
                raise ValueError(f"Missing value for {name}")
            value = args[i + 1]
        elif arg.startswith(name + "="):
            value = arg.split("=", 1)[1]
    return value


def require_external_mount(path: Path) -> None:
    if path.is_absolute() and len(path.parts) >= 3 and path.parts[1] == "Volumes":
        mount = Path(*path.parts[:3])
        if not mount.is_mount():
            raise OSError(f"External recording volume is not mounted: {mount}")


def existing_volume(path: Path) -> Path:
    require_external_mount(path)
    while not path.exists():
        if path.is_symlink():
            raise ValueError(f"Recording destination is an unavailable symlink: {path}")
        path = path.parent
    require_external_mount(path.resolve())
    return path


def destination_free(path: Path) -> int:
    # Recheck on every poll, including mount roots left behind after an eject.
    require_external_mount(path.resolve(strict=True))
    return shutil.disk_usage(path).free


def capture_budget(args: list[str], env: dict[str, str]) -> tuple[int, int]:
    floor = option(args, "--min-free-gb", env.get("AV_MIN_FREE_GB", "15"))
    if floor is None or not floor.isdecimal():
        raise ValueError("--min-free-gb must be a nonnegative whole number")
    duration = option(args, "--duration")
    seconds = float(duration) if duration is not None else None
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("--duration must be finite and positive")
    if seconds is None and env.get("AV_NIGHTLY_RUN") == "1":
        raise ValueError("Nightly captures require an explicit positive --duration")
    return int(floor) * GIB, math.ceil((seconds or 0) * CAPTURE_BYTES_PER_SECOND)


def stop_group(proc: subprocess.Popen, grace: float = 20) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=grace)
            # A launcher may exit before its recorder/bridge descendants do.
            os.killpg(proc.pid, 0)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            if proc.poll() is not None:
                return
        if sig == signal.SIGTERM:
            time.sleep(0.1)


def supervise(command: list[str], *, volume: Path, reserve: int, budget: int,
              env: dict[str, str], free=None, poll_s: float = 1.0) -> int:
    free = free or (lambda: destination_free(volume))
    try:
        available = free()
    except OSError as error:
        print(f"CAPTURE_STORAGE refused: cannot measure free space: {error}", flush=True)
        return 3
    if reserve and available < reserve + budget:
        print(f"CAPTURE_STORAGE refused: free={available/GIB:.3f}GiB "
              f"reserve={reserve/GIB:.3f}GiB capture_budget={budget/GIB:.3f}GiB", flush=True)
        return 3
    print(f"CAPTURE_STORAGE admitted: free={available/GIB:.3f}GiB "
          f"reserve={reserve/GIB:.3f}GiB capture_budget={budget/GIB:.3f}GiB", flush=True)
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    interrupted = []
    previous = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous[sig] = signal.signal(sig, lambda received, frame: interrupted.append(received))
    reason = None
    try:
        while proc.poll() is None:
            if interrupted:
                reason = "interrupted"
                break
            try:
                if reserve and free() < reserve:
                    reason = "disk_reserve"
                    break
            except OSError:
                reason = "disk_measurement_unavailable"
                break
            time.sleep(poll_s)
        if reason:
            print(f"CAPTURE_STORAGE stopped: {reason}; retain interrupted recording", flush=True)
            stop_group(proc)
            return 128 + interrupted[0] if interrupted else 3
        return proc.returncode if proc.returncode >= 0 else 128 - proc.returncode
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if proc.poll() is None:
            stop_group(proc)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def preflight_pool(path: Path) -> Path:
    if path.name != "preflight_recordings" or path.is_symlink():
        raise ValueError("Only the dedicated, nonsymlink preflight_recordings pool is managed")
    return path.resolve()


def mark_preflight(pool: Path, started: float, dt_p95: int, returncode: int, log: Path) -> list[str]:
    """Only newly measured healthy smoke captures become disposable later."""
    if not math.isfinite(started) or started <= 0:
        raise ValueError("A valid preflight start time is required")
    text = log.read_text()  # Missing/unreadable log never marks anything disposable.
    log_failed = any(s in text for s in ("Traceback (most recent call last)",
                                        "CAPTURE_STORAGE stopped:", "CAPTURE_STORAGE refused:"))
    marked = []
    for p in pool.glob("recording_*.h5"):
        if p.is_symlink() or not p.is_file() or p.stat().st_mtime < started:
            continue
        receipt = p.with_suffix(".preflight.json")
        if receipt.exists():
            continue
        with receipt.open("x") as stream:
            json.dump(dict(schema="nightly_preflight_v1", file=p.name, sha256=digest(p),
                           healthy=returncode == 0 and not log_failed and 0 <= dt_p95 <= 250,
                           dt_p95_ms=dt_p95, returncode=returncode,
                           log_sha256=hashlib.sha256(text.encode()).hexdigest(),
                           recorded_at=p.stat().st_mtime), stream)
        marked.append(p.name)
    return marked


def protected_names(repo: Path) -> set[str]:
    from tools.nightly.prune_recordings import scan_references, _cited
    roots = [Path(line[9:]) for line in subprocess.check_output(
        ["git", "worktree", "list", "--porcelain"], cwd=repo, text=True).splitlines()
        if line.startswith("worktree ")]
    names = set()
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Reference worktree unavailable: {root}")
        # Do not expire a citation when deleting disposable smoke captures.
        names.update(scan_references(root)[0])
        for p in (root / "data/reports").rglob("*.json"):
            if "prune" not in p.parts and "storage" not in p.parts:
                names.update(_cited(p.read_text()))
    return names


def prune_preflight(pool: Path, refs: set[str], *, apply: bool = False,
                    now: float | None = None, max_bytes: int = 512 * 2**20) -> dict:
    now = time.time() if now is None else now
    files = [p for p in pool.glob("recording_*.h5") if p.is_file() and not p.is_symlink()]
    ordered = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
    kept_bytes = sum(p.stat().st_size for p in ordered)
    removed, retained = [], []
    before = shutil.disk_usage(pool).free
    for i, p in reversed(list(enumerate(ordered))):
        receipt = p.with_suffix(".preflight.json")
        eligible = False
        if not receipt.is_symlink() and receipt.is_file():
            try:
                r = json.loads(receipt.read_text())
                eligible = (r.get("schema") == "nightly_preflight_v1" and r.get("file") == p.name
                            and r.get("healthy") is True and r.get("sha256") == digest(p))
            except (ValueError, OSError):
                pass
        age = now - p.stat().st_mtime
        if (not eligible or p.name in refs or i < 6 or age < 600
                or (age <= 14 * 86400 and kept_bytes <= max_bytes)):
            retained.append(p.name)
            continue
        size = p.stat().st_size
        if apply:
            p.unlink()
            receipt.unlink()
        kept_bytes -= size
        removed.append(dict(file=p.name, logical_bytes=size))
    return dict(applied=apply, delete=removed, keep=retained, pool_bytes_after=kept_bytes,
                bound_met=kept_bytes <= max_bytes, actual_free_delta_bytes=shutil.disk_usage(pool).free-before)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--repo", type=Path, required=True)
    run.add_argument("command", nargs=argparse.REMAINDER)
    mark = sub.add_parser("mark-preflight")
    mark.add_argument("--pool", type=Path, required=True)
    mark.add_argument("--started", type=float, required=True)
    mark.add_argument("--dt-p95", type=int, required=True)
    mark.add_argument("--returncode", type=int, required=True)
    mark.add_argument("--log", type=Path, required=True)
    prune = sub.add_parser("prune-preflight")
    prune.add_argument("--pool", type=Path, required=True)
    prune.add_argument("--repo", type=Path, required=True)
    prune.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.action == "run":
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            if not command:
                raise ValueError("Missing capture command")
            env = os.environ.copy()
            reserve, budget = capture_budget(command[1:], env)
            volume = Path(option(command[1:], "--recording_dir", str(args.repo / "data/recordings")))
            if not volume.is_absolute():
                volume = Path.cwd() / volume
            env["AV_STORAGE_GUARD_ACTIVE"] = str(args.repo.resolve())
            return supervise(command, volume=existing_volume(volume), reserve=reserve, budget=budget, env=env)
        pool = preflight_pool(args.pool)
        pool.mkdir(parents=True, exist_ok=True)
        if args.action == "mark-preflight":
            result = dict(marked=mark_preflight(pool, args.started, args.dt_p95, args.returncode, args.log))
        else:
            sys.path.insert(0, str(args.repo))
            result = prune_preflight(pool, protected_names(args.repo), apply=args.apply)
        print("PREFLIGHT_STORAGE " + json.dumps(result), flush=True)
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"CAPTURE_STORAGE refused: {error}", flush=True)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
