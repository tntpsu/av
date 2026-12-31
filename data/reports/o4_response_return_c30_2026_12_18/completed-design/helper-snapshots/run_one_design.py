"""Resume unchanged acquisitions only after separately corrected prior grades pass."""
from pathlib import Path
import json
import os
import subprocess
import sys
from grading_registration import check_registration
import ssd_native_capture_lensfix as capture
from run_window import fits

D = Path(__file__).resolve().parent


def main(name):
    reg = json.loads((D / 'grading-plan.json').read_text())
    base = Path(reg['acquisition_base'])
    check_registration(base)
    plan = json.loads((base / 'plan.json').read_text())
    cell = next(c for c in plan['cells'] if c['id'] == name)
    for prior in plan['cells'][:plan['cells'].index(cell)]:
        report = D / 'assessments' / prior['id'] / 'design-report.json'
        assert report.is_file() and json.loads(report.read_text())['status'] == 'PASS', 'Prior corrected grade not passed: ' + prior['id']
    assert not (base / name).exists(), 'Never reacquire or overwrite an original attempt'
    assert fits(capture.now(), cell['duration_s'] + 900), 'Protected jobs would overlap'
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg', AV_REQUIRE_ACTOR_KERNEL='1')
    acquirer = Path(reg['unchanged_acquisition_helper'])
    for suffix, args, timeout in [
        ('capture', [acquirer, base, name], cell['duration_s'] + 600),
        ('grade', [D / 'grade_design.py', base, name], 900)]:
        with (D / (name + '-' + suffix + '.log')).open('x') as log:
            result = subprocess.run([sys.executable, '-B', *map(str, args)], cwd=(D / 'repo').resolve(),
                env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
        print(suffix, name, result.returncode, flush=True)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
