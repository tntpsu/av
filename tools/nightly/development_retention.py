"""Retain only one physical copy of strictly redundant development outputs.

Source recordings, including their acquisition contracts, never expire here.
Small local evidence summaries and all ungraded or failed work remain intact.
Run under the shared Mac capture lock. No simulation or network access.
"""
from collections import defaultdict
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import time
import uuid

DAY = 86400
GIB = 1024**3
CASE = re.compile(r"[a-z0-9_]+")
FILE = re.compile(r"recording_[0-9]{8}_[0-9]{6}\.h5")
DAYS, RECENT = 14, 3


def sha(path):
    with path.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def recorded(path):
    path = Path(path)
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > 16*2**20:
        raise ValueError("Unexpected evidence")
    return json.loads(path.read_bytes())


def check(ok):
    if not ok:
        raise ValueError("Incomplete or protected study")


def candidates(study, captures):
    """An acquisition success alone is insufficient. Require the independent timing result."""
    grade_paths = [study / n for n in ("pair-timing.json", "rerun-timing.json") if (study / n).exists()]
    check(len(grade_paths) == 1)
    grade = recorded(grade_paths[0])
    plan = recorded(study / "study-plan.json")
    check(grade["passed"] is True and grade["qualified"] is False
          and grade["plan_sha256"] == sha(study / "study-plan.json")
          and grade["revision"] == plan["head"] and plan["qualification_credit"] is False)
    launch, outputs = [recorded(study / n) for n in ("launch.json", "outputs.json")]
    for name, key in (("launch.json", "development_launch"), ("outputs.json", "outputs")):
        check(plan[key] == dict(path=str(study/name), sha256=sha(study/name)))
    check(launch["partition"] == "development" and launch["purpose"] == "selective_slowing_no_qualification")
    root = Path(outputs["capture_root"])
    check(root.parent == captures and re.fullmatch(r"unity-[a-z0-9-]+", root.name)
          and root.resolve(strict=True) == root)
    check(len(launch["cells"]) == len(outputs["cells"]) == len(grade["results"]) > 0)
    cases = []
    for entry, cell, result in zip(outputs["cells"], launch["cells"], grade["results"]):
        arm, cid = result["case"], cell["id"]
        check(CASE.fullmatch(arm) and CASE.fullmatch(cid) and entry["id"] == cid
              and cid.endswith("_"+arm) and cell["design_kind"] == "development_selective_"+arm)
        check(result["passed"] is True and result["expirations"] == result["fallback_rows"] == 0)
        base = root / cid
        check(entry["receipt_path"] == str(base/"receipt.json") and entry["recording_directory"] == str(base/"recordings"))
        receipt = recorded(base/"receipt.json")
        motion = recorded(study/(arm+"-results.json"))
        clock = recorded(study/("new-clock-"+arm+".json"))
        check(receipt["schema"] == "driver_response_whole_drive_acquisition_v1"
              and receipt["partition"] == "development" and receipt["case_id"] == cid
              and receipt["registration_sha256"] == plan["development_launch"]["sha256"]
              and receipt["acquisition_contract_sha256"] == plan["outputs"]["sha256"]
              and receipt["prospective_case_sha256"] == cell["validation_case"]["sha256"]
              and receipt["qualifying_full_milestone"] is False and receipt["acquisition_valid"] is True
              and receipt["stop_reason"] == "duration" and receipt["process_exit_code"] == 0
              and receipt["failures"] == [] and not receipt["external_display_interactions"]
              and motion["qualification_credit"] is False and motion["operating_support"] == "PASS"
              and motion["emergency"] is False and motion["lead_collision"] is False
              and motion["native_monitor_violations"] == 0 and clock["metadata_verified"] is True
              and clock["expiry_rows"] == clock["expiry_events"] == 0
              and receipt["recording"] == motion["recording"] == clock["recording"])
        raw = Path(receipt["recording"]["path"])
        check(raw.parent == base/"recordings" and FILE.fullmatch(raw.name)
              and raw.resolve(strict=True) == raw and raw.is_file())
        check(not any((p / "KEEP").exists() for p in (study, base, root)))
        group = (arm, cell["regime"], cell["world"]["sha256"], cell["domain"]["sha256"])
        when = max(p.stat().st_mtime for p in (raw, base/"receipt.json", grade_paths[0]))
        cases.append((group, when, study, base, raw, receipt["recording"]["sha256"]))
    return cases


def relink(copy, source, *, apply, now):
    """Replace only a detached local duplicate, leaving every working path readable."""
    if not copy.exists() or copy.is_symlink() or not source.exists():
        return 0
    left, right = copy.lstat(), source.lstat()
    if (not all(stat.S_ISREG(s.st_mode) and s.st_nlink == 1 for s in (left,right))
            or left.st_size != right.st_size or left.st_size == 0
            or now - max(left.st_mtime, right.st_mtime) < DAYS*DAY
            or copy.resolve(strict=True) != copy or source.resolve(strict=True) != source
            or copy.samefile(source) or sha(copy) != sha(source)):
        return 0
    if apply:
        link = copy.parent / (".storage-" + uuid.uuid4().hex)
        link.symlink_to(source)
        try:
            def stable(s):
                return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_nlink
            check(link.samefile(source) and stable(copy.lstat()) == stable(left)
                  and stable(source.lstat()) == stable(right))
            os.replace(link, copy)
            check(copy.samefile(source))
        finally:
            if link.is_symlink() and os.readlink(link) == str(source):
                link.unlink()
    return left.st_size


def maintain(work, captures, *, apply=False, now=None):
    now = time.time() if now is None else now
    groups = defaultdict(list)
    kept = 0
    for study in work.glob("unity-*"):
        if not study.is_dir() or study.is_symlink():
            continue
        try:
            for entry in candidates(study, captures):
                groups[entry[0]].append(entry)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            kept += 1
    changes = []
    for key, items in groups.items():
        for _, stamp, study, base, raw, digest in sorted(items, key=lambda r: r[1], reverse=True)[RECENT:]:
            if now - stamp < DAYS*DAY or sha(raw) != digest:
                continue
            # Only standalone workspace mirrors. Never follow links into a repo,
            # an experiment's original capture tree, or a training pool.
            for copy, source in [(study/(key[0]+"-bridge.log"), base/"av_bridge.log"),
                                 (study/raw.name, raw)]:
                if copy.suffix == ".h5" and (copy.with_suffix(".coordination").exists()
                                             or raw.with_suffix(".coordination").exists()):
                    continue
                size = relink(copy, source, apply=apply, now=now)
                if size:
                    changes.append(dict(copy=str(copy), retained=str(source), bytes=size))
    free = shutil.disk_usage(captures).free
    return dict(checked_at=now, apply=apply, keep_days=DAYS, keep_newest=RECENT,
                protected_studies=kept, verified_successes=sum(map(len,groups.values())),
                workspace_mirrors=changes, workspace_logical_bytes=sum(c["bytes"] for c in changes),
                ssd_free_bytes=free, ssd_below_28_drive_budget=free < 127*GIB)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--apply",action="store_true")
    args=parser.parse_args()
    from tools.response_native_capture import MOUNT, storage_snapshot
    from tools.response_overnight import nightly_lock
    captures=MOUNT/"AV/captures"
    if not MOUNT.is_mount():
        print("SSD offline, keeping all evidence")
    else:
        with nightly_lock() as owns:
            if not owns:
                print("AV capture busy, skipping storage maintenance")
            else:
                storage_snapshot(captures)
                print(json.dumps(maintain(args.workspace.resolve(strict=True),captures,apply=args.apply)))
