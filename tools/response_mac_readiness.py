"""Run all required Mac groups once and retain their original process evidence."""
from datetime import datetime,timezone
from pathlib import Path
import argparse,hashlib,json,os,signal,subprocess,sys
from tools.response_design_inputs import sha,write,git,pytest_summary
from tools.response_overnight import require_source,host_ready,nightly_lock,local_now,fits_window
from tools.response_native_capture import stop_owned,group_alive

ROOT=Path(__file__).resolve().parents[1]
NATIVE_REV='5c6359bf8dfcdc4d39e2c34a4a28aa068d5e218f'
NATIVE_BASE='data/reports/o4_response_holdout_c31_2026_12_18/native-response-initialization/'


def run(head,output):
    if sys.platform!='darwin':raise ValueError('Actual Mac required')
    require_source(head)
    if not fits_window(local_now(),7500) or not host_ready():raise RuntimeError('Required checks wait for a clear host and complete pre-nightly window')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    common=[str(ROOT/'venv/bin/python'),'-m','pytest']
    commands=dict(full_python=common+['tests','-n','4','--dist','loadfile','-m','not solve_timing','-q','--color=no'],
        isolated_timing=common+['tests','-m','solve_timing','-p','no:xdist','-q','--color=no'],
        scoring_comfort=common+['tests/test_scoring_regression.py','tests/test_comfort_gate_replay.py','tests/test_golden_witnesses.py','-n','0','-q','--color=no'])
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1');checks={}
    with nightly_lock() as acquired:
        if not acquired:raise RuntimeError('Existing nightly owner preserved; no checks started')
        for name,command in commands.items():
            require_source(head);log=out/(name+'.log');started=datetime.now(timezone.utc).isoformat()
            with log.open('xb') as stream:
                p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    code=p.wait(timeout=2400)
                    if group_alive(p):raise RuntimeError('Required-check children outlived their launcher')
                except BaseException as error:
                    stop_owned(p)
                    write(out/(name+'-interrupted.json'),dict(command=command,pid=p.pid,error=repr(error),
                        source_revision=head,started_at=started,finished_at=datetime.now(timezone.utc).isoformat()))
                    raise
            row=dict(command=command,pid=p.pid,started_at=started,finished_at=datetime.now(timezone.utc).isoformat(),
                exit_code=code,platform=sys.platform,source_revision=head,log=dict(path=str(log),sha256=sha(log)))
            write(out/(name+'-process.json'),row);checks[name]=row
            result=pytest_summary(log)
            print(json.dumps(dict(check=name,exit_code=code,summary=result)),flush=True)
            if code or result['failed'] or result['errors'] or not result['passed']:
                raise RuntimeError('Required group failed; original output preserved, no subsequent groups started')
    require_source(head);native=dict(source_revision=NATIVE_REV)
    for key,name in [('result','native-tests.xml.gz'),('source_manifest','source-sha256.json')]:
        relative=NATIVE_BASE+name;raw=subprocess.check_output(['git','show',NATIVE_REV+':'+relative],cwd=ROOT)
        if hashlib.sha256(raw).hexdigest()!=sha(ROOT/relative):raise ValueError('Original committed native evidence changed')
        native[key]=dict(relative_path=relative,sha256=sha(ROOT/relative))
    value=dict(schema='response_required_mac_checks_v1',created_at=datetime.now(timezone.utc).isoformat(),
        platform=sys.platform,source_revision=head,checks=checks,native_reuse=native)
    write(out/'local-required-checks.json',value);return value


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--head',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args()
    def interrupted(signum,frame):raise KeyboardInterrupt('Required checks interrupted; stop owned group and retain evidence')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    run(args.head,args.output)


if __name__=='__main__':main()
