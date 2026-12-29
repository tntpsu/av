"""Existing whole-drive gates plus source-replayed early-admission evidence."""
from pathlib import Path
import json
import socket
import sys
import h5py

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D / "repo"))
from tools.exit_yield import analyze
from tools.lane_change_analysis import decision_events
from tools.coordination_replay import replay_commit
from confirmation_evidence import confirmation_evidence

base = Path(sys.argv[1]).resolve()
import tools.exit_yield as yield_tools
yield_tools.REGISTRY=base/'registry.json'
with socket.socket() as s:
    assert s.connect_ex(("127.0.0.1", 8000)) != 0, "No grading during acquisition"
failed = []
for name in sys.argv[2:]:
    out = base / name
    receipt = json.loads((out / "receipt.json").read_text())
    assert receipt["acquisition_valid"]
    cell = receipt["cell"]
    recording = receipt["recordings"][0]["path"]
    report = analyze(recording, case_id="yield_behind", regime=cell["regime"],
                     surface_path=Path(cell["assets"]["native_manifest"]).parent / "surface.json",
                     output=out / "assessment")
    detail = dict(mode=cell["coordination_mode"], scope="targeted design; not full release")
    with h5py.File(recording, "r") as f:
        rows = [json.loads(x) for x in f["control/route_intent_json"][:]]
        commits = [e for e in decision_events(f) if e["kind"] == "commit"]
        if len(commits) != 1:
            report["failures"].append("exactly_one_commit_required")
        else:
            event = commits[0]
            row = rows[event["frame"]]
            detail.update(commit_frame=event["frame"], commit_station_m=row["station_m"],
                          commit_time_s=row["time_s"], navigation_distance_m=row["distance_to_decision_m"],
                          old_preparation_distance_m=row["preparation"]["preparation_distance_m"])
            if cell["coordination_mode"] == "enabled":
                try:
                    detail["independent_replayed_target_time_s"] = replay_commit(f, event, rows)
                    assert detail["independent_replayed_target_time_s"] is not None
                except Exception as error:
                    report["failures"].append("coordinated_commit_replay:" + str(error))
                decision = row.get("coordination_decision", {})
                if decision.get("result") != "pass" or decision.get("original_navigation_state") != "approach":
                    report["failures"].append("new_coordinated_admission_not_exercised")
                if row["distance_to_decision_m"] <= row["preparation"]["preparation_distance_m"]:
                    report["failures"].append("commit_did_not_precede_old_navigation_window")
                try:
                    cfg = json.loads(f["meta/runtime_config_json"][0])
                    detail["current_gap_confirmation"] = confirmation_evidence(
                        rows, event["frame"], event["to"], cfg["behavior"]["lane_change"]["confirm_s"])
                except Exception as error:
                    report["failures"].append("current_gap_confirmation:" + str(error))
                start = event["frame"]
                while start > 0 and rows[start - 1].get("coordination_decision", {}).get("result") == "pass":
                    start -= 1
                detail["continuous_ready_before_commit_s"] = row["time_s"] - rows[start]["time_s"]
            elif any(r.get("coordination_decision", {}).get("result") == "pass" for r in rows):
                report["failures"].append("disabled_mode_has_new_admission")
    report["status"] = "NOT_MET" if report["failures"] else "PASS"
    (out / "assessment/report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "coordination-driving-evidence.json").write_text(json.dumps(detail, indent=2) + "\n")
    print("GRADE", name, report["status"], report["failures"], detail, flush=True)
    if report["status"] != "PASS":
        failed.append(name)
raise SystemExit(3 if failed else 0)
