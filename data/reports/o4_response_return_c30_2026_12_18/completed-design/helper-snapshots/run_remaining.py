"""Run the six unrun original cells sequentially; preserve and stop on failure."""
from pathlib import Path
import json
import subprocess
import sys
import ssd_native_capture_lensfix as capture
from grading_registration import check_registration

D = Path(__file__).resolve().parent


def main():
    reg = json.loads((D / 'grading-plan.json').read_text())
    check_registration(Path(reg['acquisition_base']))
    for name in reg['case_ids'][:2]:
        assert json.loads((D/'assessments'/name/'design-report.json').read_text())['status'] == 'PASS'
    capture.write(D/'remaining-cells-started.json',dict(started_at=capture.now().isoformat(),
        grading_plan_sha256=capture.sha(D/'grading-plan.json'),case_ids=reg['case_ids'][2:]))
    completed=[]
    for name in reg['case_ids'][2:]:
        print('START_CELL',name,capture.now().isoformat(),flush=True)
        result=subprocess.run([sys.executable,'-B',str(D/'run_one_design.py'),name],cwd=(D/'repo').resolve())
        completed.append(dict(case_id=name,returncode=result.returncode,finished_at=capture.now().isoformat()))
        print('FINISHED_CELL',name,result.returncode,flush=True)
        if result.returncode:
            capture.write(D/'remaining-cells-result.json',dict(status='STOPPED_ON_FIRST_NONZERO',completed=completed,
                returncode=result.returncode,unrun=reg['case_ids'][len(completed)+2:]))
            return result.returncode
    capture.write(D/'remaining-cells-result.json',dict(status='ALL_REMAINING_DESIGN_CASES_PASS',completed=completed,
        returncode=0,independent_qualification_credit=False,full_B05_complete=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
