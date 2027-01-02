"""Lossless retention of non-qualifying development prediction diagnostics.

Runs after the recorder exits. Only the fresh study's generated diagnostic
pairs are eligible. HDFs, grades, input manifests and logs stay in place.
Raw snapshot bytes are opaque. Never deserialize archived controllers.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import stat
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

MEMBER = re.compile(r"[0-9a-f]{32}-[1-9][0-9]*\.(?:pickle|json)")
NAME = "predictions-v1.zip"
MAX_MEMBER = 64 * 1024**2
INDEX = "manifest.json"


def eligible(registration, cell, receipt):
    return (
        registration.get("partition") == receipt.get("partition") == "development"
        and registration.get("purpose") in {
            "selective_slowing_no_qualification", "pair_only_no_qualification"
        }
        and cell.get("id") == receipt.get("case_id")
        and (cell.get("design_kind", "").startswith("development_selective_")
             or cell.get("design_kind") == "paired_development_exit_entry")
        and receipt.get("qualifying_full_milestone") is False
        and receipt.get("acquisition_valid") is True
        and receipt.get("failures") == []
        and receipt.get("stop_reason") == "duration"
        and receipt.get("process_exit_code") == 0
    )


def _file_id(path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or not 0 < s.st_size <= MAX_MEMBER:
        raise ValueError("Unmanaged diagnostic file")
    return s.st_dev, s.st_ino, s.st_mtime_ns, s.st_size, s.st_ctime_ns


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _member(archive, name):
    if not MEMBER.fullmatch(name) or not 0 < archive.getinfo(name).file_size <= MAX_MEMBER:
        raise ValueError("Invalid diagnostic entry")
    return archive.read(name)


def diagnostic_bytes(path, recording):
    # Preserve all existing loose-file and digest checks, including failures.
    try:
        return path.read_bytes()
    except FileNotFoundError:
        folder = Path(recording).resolve().with_suffix(".coordination")
        bundle = folder / NAME
        if (path.parent != folder or path.is_symlink() or folder.is_symlink()
                or bundle.is_symlink() or not bundle.is_file()):
            raise
        with ZipFile(bundle) as archive:
            return _member(archive, path.name)


def _verify(archive, index):
    if sorted(archive.namelist()) != sorted([INDEX, *index]):
        raise ValueError("Duplicate or missing diagnostic entry")
    for name, digest in index.items():
        if _digest(_member(archive, name)) != digest:
            raise ValueError("Diagnostic archive verification failed")


def pack(recording, reserve_bytes):
    """Pack a freshly owned drive. Verify both representations before pruning."""
    folder = Path(recording).with_suffix(".coordination")
    bundle = folder / NAME
    if (not folder.is_dir() or folder.resolve() != folder or bundle.exists()
            or bundle.is_symlink()):
        return None
    entries = {p.name: p for p in folder.iterdir() if not p.name.startswith("._")}
    if not entries or not all(MEMBER.fullmatch(n) for n in entries):
        return None
    if any(p.with_suffix(ext).name not in entries for p in entries.values()
           for ext in (".json", ".pickle")):
        return None
    ids = {n: _file_id(p) for n, p in entries.items()}
    original = sum(s[3] for s in ids.values())
    # Allow for incompressible inputs, central directory and exFAT allocation.
    if shutil.disk_usage(folder).free < reserve_bytes + 2 * original + 8 * 1024**2:
        return None
    pending = folder / (NAME + ".partial")
    index = {}
    with pending.open("xb") as stream:
        with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            for name, p in entries.items():
                data = p.read_bytes()
                index[name] = _digest(data)
                archive.writestr(name, data)
            archive.writestr(INDEX, json.dumps(index, sort_keys=True).encode())
        stream.flush()
        os.fsync(stream.fileno())
    with ZipFile(pending) as archive:
        if json.loads(archive.read(INDEX)) != index:
            raise ValueError("Index mismatch")
        _verify(archive, index)
    if pending.stat().st_size >= original:
        pending.unlink()  # Our verified scratch copy only.
        return None
    for n, p in entries.items():
        if _file_id(p) != ids[n] or _digest(p.read_bytes()) != index[n]:
            raise ValueError("Diagnostic changed while packing")
    if bundle.exists() or bundle.is_symlink():
        raise FileExistsError(bundle)
    pending.rename(bundle)
    # Publish the complete, durable bundle first. Interruption leaves a mix
    # of identical loose and packed files, both handled by the same reader.
    with bundle.open("rb") as stream:
        bundle_stat = os.fstat(stream.fileno())
        bundle_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    for n, p in entries.items():
        if (_file_id(p) != ids[n] or not os.path.samestat(bundle.lstat(), bundle_stat)
                or bundle.stat().st_mtime_ns != bundle_stat.st_mtime_ns):
            raise ValueError("Diagnostic or published bundle changed")
        p.unlink()
    return dict(path=str(bundle), sha256=bundle_sha, members=len(index),
                original_bytes=original, compressed_bytes=bundle_stat.st_size)


def retain_development(registration, cell, receipt, reserve_bytes):
    """Optional compaction must never turn invalid acquisition into success."""
    if not eligible(registration, cell, receipt):
        return
    try:
        info = pack(Path(receipt["recording"]["path"]), reserve_bytes)
        if info:
            print("DEVELOPMENT_STORAGE " + json.dumps(info), flush=True)
    except (BadZipFile, OSError, ValueError, KeyError) as error:
        print(f"DEVELOPMENT_STORAGE retained evidence, inspect before retry: {error}", flush=True)


def restore(recording):
    """Recreate loose files beside their drive for legacy offline readers."""
    folder = Path(recording).resolve(strict=True).with_suffix(".coordination")
    bundle = folder / NAME
    if bundle.resolve(strict=True) != bundle:
        raise ValueError("Invalid bundle path")
    with ZipFile(bundle) as archive:
        if archive.getinfo(INDEX).file_size > 4 * 1024**2:
            raise ValueError("Excessive index")
        index = json.loads(archive.read(INDEX))
        _verify(archive, index)
        for name, digest in index.items():
            p = folder / name
            if p.is_symlink() or (p.exists() and _digest(p.read_bytes()) != digest):
                raise ValueError("Refusing to replace a different diagnostic")
        for name in index:
            p = folder / name
            if not p.exists():
                data = _member(archive, name)
                with p.open("xb") as stream:
                    stream.write(data)
                if _digest(p.read_bytes()) != index[name]:
                    raise ValueError("Restored diagnostic mismatch")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=restore.__doc__)
    parser.add_argument("--restore", type=Path, required=True)
    restore(parser.parse_args().restore)
