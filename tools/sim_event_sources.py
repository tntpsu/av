"""Read-only access to positively identified development recordings."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import h5py


REGISTRY = Path(__file__).with_name("sim_event_sources.json")


def load_registry():
    registry = json.loads(REGISTRY.read_text())
    episodes = registry["episodes"].values()
    hashes = [episode["recording_sha256"] for episode in episodes]
    if len(set(hashes)) != len(hashes) or set(hashes).intersection(registry["protected_sha256"]):
        raise ValueError("Duplicate or protected recording in the development registry")
    return registry


def checked_json(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed source document: {path.name}")
    return json.loads(data)


@contextmanager
def open_episode(captures, case):
    registry = load_registry()
    if case not in registry["episodes"]:
        raise ValueError(f"Unregistered development episode: {case}")
    entry = registry["episodes"][case]
    base = captures / registry["capture_set"]
    receipt = checked_json(base / case / "receipt.json", entry["receipt_sha256"])
    report = checked_json(base / "grades" / case / "design-report.json", entry["report_sha256"])
    raw = receipt["recording"]
    if not (
        receipt["case_id"] == report["id"] == case
        and receipt["partition"] == "development"
        and receipt["qualifying_full_milestone"] is False
        and receipt["acquisition_valid"] is True
        and receipt["registration_sha256"] == registry["registration_sha256"]
        and receipt["prospective_case_sha256"] == entry["case_sha256"]
        and report["schema"] == "response_selective_design_cell_v1"
        and report["independent_qualification_credit"] is False
        and report["driving_release_complete"] is False
        and report["model_qualification_issued"] is False
        and report["acquisition_receipt_sha256"] == entry["receipt_sha256"]
        and raw["sha256"] == report["recording_sha256"] == entry["recording_sha256"]
        and Path(raw["path"]).name == entry["recording_name"]
    ):
        raise ValueError("Recording does not have matching development provenance")
    path = base / case / "recordings" / entry["recording_name"]
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != entry["recording_sha256"]:
            raise ValueError("Recording content differs from the registered development source")
        handle.seek(0)
        with h5py.File(handle, "r") as recording:
            meta = json.loads(recording.attrs["metadata"])
            provenance = meta["recording_provenance"]
            if provenance["track_id"] != case or provenance["git_sha_full"] != entry["source_revision"]:
                raise ValueError("Recorded episode or software identity differs from its registry")
            yield recording, path, {
                **entry, "case_id": case, "registration_sha256": registry["registration_sha256"],
                "lineage": registry["lineage"], "split": "development_review_only",
                "assistance": ["native_simulator_actor_ids_and_motion"],
                "training_eligible": False, "qualification_credit": False,
            }
