import json
import hashlib
from pathlib import Path
from zipfile import ZipFile

import pytest

from tools import development_storage as storage
from tools.coordinated_prediction_validation import completed_artifact


@pytest.fixture
def drive(tmp_path):
    recording = tmp_path.resolve() / "recording_20261230_111111.h5"
    recording.write_bytes(b"unchanged")
    folder = recording.with_suffix(".coordination")
    folder.mkdir()
    pin = dict(role="ego", source_time_s=5, source_unity_frame_count=42, source_recording_frame=11)
    ref = dict(pin, command_authority=False, qualified_for_admission=False)
    for kind, extension, data in [
        ("artifact", ".json", json.dumps(dict(pin, data=[12] * 4000)).encode()),
        ("input", ".pickle", b"opaque, never unpickle" * 1000),
    ]:
        path = folder / ("f" * 32 + "-1" + extension)
        path.write_bytes(data)
        ref[kind + "_relative_path"] = str(path.relative_to(recording.parent))
        ref[kind + "_sha256"] = hashlib.sha256(data).hexdigest()
    return recording, folder, ref


def metadata(recording):
    return (dict(partition="development", purpose="selective_slowing_no_qualification"),
            dict(id="d", design_kind="development_selective_rear_origin"),
            dict(case_id="d", partition="development", acquisition_valid=True, qualifying_full_milestone=False,
                 failures=[], stop_reason="duration", process_exit_code=0, recording=dict(path=str(recording))))


def test_bundle_exact_results_and_legacy_recovery(drive):
    recording, folder, ref = drive
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    original = completed_artifact(ref, recording)
    storage.retain_development(*metadata(recording), 0)
    bundle = folder / storage.NAME
    assert list(folder.iterdir()) == [bundle]
    assert bundle.stat().st_size < sum(map(len, before.values()))
    assert completed_artifact(ref, recording) == original
    for key in ("artifact_sha256", "input_sha256"):
        with pytest.raises(ValueError, match="hash mismatch"):
            completed_artifact({**ref, key: "0"*64}, recording)
    storage.restore(recording)
    storage.restore(recording)
    assert all((folder / n).read_bytes() == data for n, data in before.items())
    assert recording.read_bytes() == b"unchanged"
    assert storage.pack(recording, 0) is None
    (folder / next(iter(before))).write_bytes(b"changed")
    with pytest.raises(ValueError):
        storage.restore(recording)
    with pytest.raises(ValueError):
        completed_artifact(ref, recording)


@pytest.mark.parametrize("index,key,value", [
    (0,"partition","independent_holdout"), (0,"purpose","qualification"), (1,"design_kind","behind_recovery"),
    (1,"id","other"), (2,"partition","training"), (2,"acquisition_valid",False),
    (2,"qualifying_full_milestone",True), (2,"failures",["monitor"]), (2,"process_exit_code",1),
    (2,"stop_reason","interrupted"),
])
def test_protected_drives(drive, index, key, value):
    rec, folder, ref = drive
    args = metadata(rec)
    args[index][key] = value
    storage.retain_development(*args, 0)
    assert not (folder / storage.NAME).exists()
    assert completed_artifact(ref, rec)


@pytest.mark.parametrize("fault", ["space", "missing", "symlink", "extra", "prior", "partial", "verification"])
def test_dont_prune_under_ambiguity(drive, monkeypatch, fault):
    rec, folder, ref = drive
    one = rec.parent / ref["input_relative_path"]
    other = rec.parent / ref["artifact_relative_path"]
    if fault == "missing":
        one.unlink()
    if fault == "symlink":
        one.unlink()
        one.symlink_to(rec)
    if fault == "extra":
        (folder / "important.txt").write_bytes(b"keep")
    if fault == "prior":
        (folder / storage.NAME).write_bytes(b"keep")
    if fault == "partial":
        (folder / (storage.NAME + ".partial")).write_bytes(b"keep")
    if fault == "verification":
        def bad(*args):
            raise ValueError("verification failed")
        monkeypatch.setattr(storage, "_verify", bad)
    before = {p: p.read_bytes() for p in folder.iterdir()}
    storage.retain_development(*metadata(rec), 2**60 if fault == "space" else 0)
    assert all(p.read_bytes() == raw for p, raw in before.items())
    assert other.exists() and rec.read_bytes() == b"unchanged"


def test_interrupted_prune_remains_readable(drive, monkeypatch):
    rec, folder, ref = drive
    before = completed_artifact(ref, rec)
    original = Path.unlink
    def fail_second(path, *args, **kwargs):
        if len(list(folder.iterdir())) == 2:
            raise OSError("interrupted")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", fail_second)
    storage.retain_development(*metadata(rec), 0)
    assert len(list(folder.iterdir())) == 2
    assert completed_artifact(ref, rec) == before


def test_cannot_extract_unexpected_member(drive):
    rec, folder, ref = drive
    with ZipFile(folder / storage.NAME, "w") as z:
        z.writestr("../escape", b"value")
        z.writestr(storage.INDEX, json.dumps({"../escape": hashlib.sha256(b"value").hexdigest()}))
    with pytest.raises(ValueError):
        storage.restore(rec)
    assert not (folder.parent / "escape").exists()
