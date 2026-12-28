"""Persistent CI-gated independent acquisition; preserves failures and progress.

Run under the saved local LaunchAgent, with a separate immutable campaign.
This program cannot promote runtime defaults or claim the traffic-exit goal.
"""
from contextlib import contextmanager
from datetime import datetime,timedelta,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse,fcntl,json,os,re,signal,subprocess,sys,time

from tools.response_design_inputs import sha,write,read_ref,git
from tools.response_native_capture import fits_window,stop_owned,group_alive
from tools.response_display_bootstrap import decode_power_output

ROOT=Path(__file__).resolve().parents[1]
ZONE=ZoneInfo('America/New_York')
CASE_BUDGET_S=2100
FINAL_BUDGET_S=12*3600
NIGHTLY_LOCK=Path('/Users/philtullai/av_runtime/locks/nightly_job.lock')


def local_now():return datetime.now(ZONE)


def capture_window(when,cutoff_hour=8,seconds=CASE_BUDGET_S):
    if type(cutoff_hour) is not int or not 6<=cutoff_hour<=12:
        raise ValueError('Explicit morning capture cutoff between6and12 required')
    if when.utcoffset() is None:raise ValueError('Aware local clock required')
    local=when.astimezone(ZONE)
    if not (local.hour>=20 or local.hour<cutoff_hour) or not fits_window(local,seconds):return False
    morning=local.replace(hour=cutoff_hour,minute=0,second=0,microsecond=0)
    if local.hour>=20:morning+=timedelta(days=1)
    return local+timedelta(seconds=seconds)<morning


def event(out,status,**details):
    value=dict(local_time=local_now().isoformat(),status=status,**details)
    with (out/'events.jsonl').open('a') as stream:
        stream.write(json.dumps(value,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
    temporary=out/'status.tmp';temporary.write_text(json.dumps(value,indent=2)+'\n');os.replace(temporary,out/'status.json')
    print(json.dumps(value),flush=True)


@contextmanager
def worker_lock(path):
    with Path(path).open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


@contextmanager
def nightly_lock(path=NIGHTLY_LOCK):
    """Use the existing wrappers' lock; never clear someone else's lock."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    try:path.mkdir()
    except FileExistsError:
        yield False  # Includes apparently stale locks: never clear another job.
        return
    identity=path.stat().st_ino
    try:
        (path/'pid').write_text(str(os.getpid())+'\n');(path/'job').write_text('independent-response-qualification\n')
        yield True
    finally:
        if path.is_dir() and path.stat().st_ino==identity:
            for name in ('pid','job'):(path/name).unlink(missing_ok=True)
            path.rmdir()


def require_source(head):
    if git('rev-parse','HEAD')!=head or git('status','--porcelain'):
        raise ValueError('Frozen clean campaign source changed; no captures')
    from tools.response_holdout_qualification import _source_closure
    if any(sha(p)!=h for p,h in _source_closure(ROOT,head).items()):
        raise ValueError('Frozen executable/grader source changed')


def host_ready(regime=None):
    from tools.response_native_capture import exclusive_host,active_remote
    if NIGHTLY_LOCK.exists():return False
    try:exclusive_host()
    except RuntimeError:return False
    lines=subprocess.check_output(['ps','-axo','pid=,command='],text=True).splitlines()
    if any('/av/tools/nightly/' in line or re.search(r'\bpython[^ ]* .* -m pytest\b',line) for line in lines):return False
    if regime=='asleep' and active_remote(decode_power_output(subprocess.check_output(['pmset','-g','assertions']))):return False
    if regime=='awake':
        from tools.response_display_bootstrap import current_console_session
        try:
            if current_console_session()['locked']:return False
        except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):return False
    return True


def api(path):
    """Read GitHub in the unattended local process; never rerun CI."""
    for attempt in range(8):
        p=subprocess.run(['gh','api',path],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=120)
        if not p.returncode:return p.stdout
        message=p.stderr.decode(errors='replace')
        if not any(s in message for s in ('HTTP 502','HTTP 503','HTTP 504','connection reset','TLS handshake timeout')):
            raise RuntimeError(message)
        time.sleep(15)
    raise RuntimeError('Original CI transport unavailable; no freeze or capture')


def verify_ci_logs(head,run,jobs,logs,commit_detail,candidate_tree):
    """Check complete original terminal logs and the actual tested Git tree."""
    if (run.get('head_sha')!=head or run.get('status')!='completed' or run.get('conclusion')!='success'
            or run.get('run_attempt')!=1 or not jobs
            or any(j.get('status')!='completed' or j.get('conclusion')!='success' or not j.get('steps')
                or any(s.get('conclusion')!='success' for s in j['steps']) for j in jobs)):
        raise ValueError('Original first-attempt exact-head all-step CI success required')
    if set(logs)!={j['id'] for j in jobs}:raise ValueError('Every original job log required')
    tested=set()
    for job in jobs:
        text=logs[job['id']].decode('utf-8');lines=text.splitlines()
        summaries=[line for line in lines if re.search(r'Z =+ \d+ passed,',line)]
        if (len(summaries)!=2 or any(re.search(r'\d+ (?:failed|errors?)',line) for line in summaries)
                or not any('Post job cleanup' in line for line in lines)):
            raise ValueError('Complete passing original test/timing/cleanup logs required')
        for i,line in enumerate(lines[:-1]):
            if "git log -1 --format='%H'" in line:
                match=re.search(r"Z '([0-9a-f]{40})'$",lines[i+1])
                if match:tested.add(match.group(1))
    if len(tested)!=1:raise ValueError('Unique actual tested commit required')
    actual=next(iter(tested))
    detail=commit_detail(actual)
    if (detail.get('sha')!=actual or detail['commit']['tree']['sha']!=candidate_tree
            or actual!=head and head not in {p['sha'] for p in detail['parents']}):
        raise ValueError('Actual CI checkout tree differs from frozen full candidate tree')
    return dict(tested_commit=actual,tested_tree=candidate_tree,complete_tree_identical=True)


def poll_ci(head,out):
    terminal=out/'ci.json'
    if terminal.exists():return terminal
    selected=out/'selected-ci-run.json'
    if not selected.exists():
        runs=json.loads(api('repos/tntpsu/av/actions/runs?head_sha='+head+'&per_page=100'))['workflow_runs']
        matching=[r for r in runs if r['head_sha']==head and r['path']=='.github/workflows/tests.yml']
        if not matching:return None
        run=min(matching,key=lambda r:r['id']);write(selected,run)
    original=json.loads(selected.read_bytes())
    run=json.loads(api('repos/tntpsu/av/actions/runs/'+str(original['id'])))
    jobs=json.loads(api('repos/tntpsu/av/actions/runs/'+str(run['id'])+'/jobs?per_page=100'))['jobs']
    if run['status']!='completed' or any(j['status']!='completed' for j in jobs):return None
    logs={j['id']:api('repos/tntpsu/av/actions/jobs/'+str(j['id'])+'/logs') for j in jobs}
    refs=[]
    for jid,raw in logs.items():
        p=out/('ci-job-'+str(jid)+'.log')
        with p.open('xb') as stream:stream.write(raw)
        refs.append(dict(path=str(p),sha256=sha(p),bytes=len(raw),job_id=jid))
    base=dict(schema='verified_exact_head_ci_v1',head_sha=head,workflow_run=run,jobs=jobs,original_job_logs=refs)
    write(out/'ci-original-terminal.json',base)
    audit=verify_ci_logs(head,run,jobs,logs,lambda c:json.loads(api('repos/tntpsu/av/commits/'+c)),git('rev-parse',head+'^{tree}'))
    write(out/'ci-tested-tree.json',dict(audit,head_sha=head))
    write(terminal,base);return terminal


def readiness(campaign,ci,out):
    target=out/'readiness.json'
    if target.exists():return target
    from tools.response_holdout_qualification import _source_closure
    checks=json.loads(read_ref(campaign['local_checks']))
    if checks.get('source_revision')!=campaign['source_revision'] or checks.get('platform')!='darwin':
        raise ValueError('Original complete Mac checks must bind the actual candidate')
    value=dict(checks,schema='response_design_code_readiness_v1',ci=dict(path=str(ci),sha256=sha(ci)),
        source_sha256=_source_closure(ROOT,campaign['source_revision']))
    write(target,value);return target


def run_owned(command,log,timeout):
    with Path(log).open('xb') as stream:
        p=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code=p.wait(timeout=timeout)
            if code:raise RuntimeError('Owned stage failed with exit'+str(code)+'; original log retained: '+str(log))
            if group_alive(p):raise RuntimeError('Owned stage children outlived their launcher; retain output for review')
        finally:
            if p.poll() is None or group_alive(p):stop_owned(p)


def capture_command(plan_path,plan_sha,acquisition_path,acquisition_sha,case_id):
    """Use the actual original capture entrypoint's public case-id argument."""
    return [sys.executable,'-m','tools.response_native_capture','--registration',str(plan_path),
        '--registration-sha256',plan_sha,'--acquisition',str(acquisition_path),
        '--acquisition-sha256',acquisition_sha,'--case-id',case_id]


def verify_completed(record,cell,entry,plan,plan_sha,acquisition,acquisition_sha):
    from tools.response_holdout_qualification import verify_acquisition,original_recording
    receipt=verify_acquisition(cell,entry,acquisition,plan,plan_sha,acquisition_sha)
    raw=original_recording(entry,receipt);report=json.loads(read_ref(record['assessment']))
    if (report.get('status')!='PASS' or report.get('id')!=cell['id'] or report.get('failures')!=[]
            or report.get('recording_sha256')!=sha(raw) or report.get('envelope_violations')!=0
            or report.get('acquisition_receipt_sha256')!=sha(entry['receipt_path'])
            or report.get('prospective_case_sha256')!=cell['validation_case']['sha256']):
        raise ValueError('Original passing assessment/raw/acquisition binding required for resume')
    return report


def run_campaign(campaign_path,campaign_sha):
    from tools.response_native_capture import check_pins,storage_snapshot,require_space,execution_contract
    from tools.response_independent_inputs import freeze_draft
    from tools.response_holdout_registration import load_registration
    from tools.response_holdout_qualification import collection_contract,_acquisition_manifest
    if sha(campaign_path)!=campaign_sha:raise ValueError('Exact prospective saved campaign required')
    campaign=json.loads(Path(campaign_path).read_bytes())
    from behavior.response_operating_profile import registered_profile,verify_profile,PROFILE_FIELDS
    scoped=campaign.get('schema')=='response_independent_overnight_campaign_v2'
    if scoped:
        profile=verify_profile(campaign.get('operating_profile'))
        from behavior.coordination_evidence import digest
        if campaign.get('operating_profile_sha256')!=digest(profile) or campaign.get('capture_cutoff_hour')!=8:
            raise ValueError('Exact display-on overnight profile and8a.m.capture cutoff required')
    elif PROFILE_FIELDS.intersection(campaign):raise ValueError('Legacy campaign cannot grant a scoped operating profile')
    if (campaign.get('schema')!=('response_independent_overnight_campaign_v2' if scoped else 'response_independent_overnight_campaign_v1') or campaign.get('case_count')!=(24 if scoped else 48)
            or campaign.get('source_root')!=str(ROOT) or campaign.get('capture_cutoff_hour') not in range(6,13)):
        raise ValueError('Complete source-bound independent overnight campaign required')
    from tools.response_launch_agent import verify_agent
    verify_agent(campaign,campaign_path,campaign_sha)
    read_ref(campaign['draft']);read_ref(campaign['local_checks'])
    out=Path(campaign['control_root']);out.mkdir(parents=True,exist_ok=True)
    with worker_lock(out/'worker.lock'):
        if (out/'STOP.json').exists() or (out/'DONE.json').exists():return
        try:
            require_source(campaign['source_revision'])
            while True:
                require_source(campaign['source_revision'])
                ci=poll_ci(campaign['source_revision'],out)
                if ci is not None:break
                event(out,'WAITING_FOR_ORIGINAL_EXACT_HEAD_CI',capture_started=False);time.sleep(30)
            ready=readiness(campaign,ci,out)
            plan_path=out/'registration.json';a_path=out/'acquisition.json'
            while not fits_window(local_now(),600) or not host_ready():
                require_source(campaign['source_revision'])
                event(out,'CI_PASS_WAITING_FOR_SOURCE_PREFLIGHT_WINDOW',capture_started=False);time.sleep(30)
            if not plan_path.exists() and not a_path.exists():
                freeze_draft(campaign['draft']['path'],ready,plan_path,a_path,campaign['capture_root'])
            if not Path(str(plan_path)+'.freeze.json').is_file():raise ValueError('Incomplete freeze; preserve outputs for review')
            plan_sha=sha(plan_path);a_sha=sha(a_path)
            plan=load_registration(plan_path,plan_sha);collection_contract(plan)
            if (len(plan['cells'])!=campaign['case_count'] or
                    (registered_profile(plan) if scoped else None)!=(profile if scoped else None) or
                    not scoped and registered_profile(plan) is not None):
                raise ValueError('Frozen case count and operating profile differ from saved campaign')
            acquisition=_acquisition_manifest(a_path,a_sha,plan,plan_sha)
            entries={e['id']:e for e in acquisition['cells']}
            completed=out/'completed';completed.mkdir(exist_ok=True)
            for cell in plan['cells']:
                record_path=completed/(cell['id']+'.json');entry=entries[cell['id']]
                if record_path.exists():
                    verify_completed(json.loads(record_path.read_bytes()),cell,entry,plan,plan_sha,acquisition,a_sha);continue
                grade_root=Path(campaign['capture_root'])/cell['id']/'grade'
                if Path(entry['receipt_path']).parent.exists() or grade_root.exists():
                    raise ValueError('Unacknowledged original attempt exists; no unchanged automatic retry')
                admitted=False
                while not admitted:
                    require_source(campaign['source_revision'])
                    if not capture_window(local_now(),campaign['capture_cutoff_hour']) or not host_ready(cell['regime']):
                        event(out,'WAITING_FOR_CAPTURE_WINDOW_OR_AVAILABLE_HOST',next_case=cell['id'],completed=len(list(completed.glob('*.json'))));time.sleep(30);continue
                    with nightly_lock() as acquired:
                        if not acquired:time.sleep(30);continue
                        verify_agent(campaign,campaign_path,campaign_sha)
                        # Recheck after obtaining the shared lock and before launch.
                        if not capture_window(local_now(),campaign['capture_cutoff_hour']):continue
                        check_pins(plan['source_sha256'])
                        remaining=[c for c in plan['cells'] if not (completed/(c['id']+'.json')).exists()]
                        budget=sum(execution_contract(plan,c)['reservation_bytes'] for c in remaining)
                        require_space(storage_snapshot(Path(campaign['capture_root'])),budget)
                        if not capture_window(local_now(),campaign['capture_cutoff_hour'],1900):continue
                        event(out,'CAPTURING',case_id=cell['id'],regime=cell['regime'])
                        command=capture_command(plan_path,plan_sha,a_path,a_sha,cell['id'])
                        run_owned(command,out/(cell['id']+'-capture.log'),900)
                        event(out,'GRADING',case_id=cell['id'])
                        command=[sys.executable,'-m','tools.response_overnight','grade','--plan',str(plan_path),'--plan-sha',plan_sha,
                            '--acquisition',str(a_path),'--acquisition-sha',a_sha,'--case-id',cell['id'],'--output',str(grade_root)]
                        run_owned(command,out/(cell['id']+'-grading.log'),900)
                        record=dict(case_id=cell['id'],assessment=dict(path=str(grade_root/'assessment.json'),sha256=sha(grade_root/'assessment.json')))
                        verify_completed(record,cell,entry,plan,plan_sha,acquisition,a_sha);write(record_path,record)
                        event(out,'CASE_PASS',case_id=cell['id'],completed=len(list(completed.glob('*.json'))));admitted=True
            if len(list(completed.glob('*.json')))!=len(plan['cells']):raise ValueError('Every registered whole drive required; no qualification')
            # Final trusted issuer regrades every original whole drive. It is
            # daytime analysis if necessary; captures retain the morning cutoff.
            while True:
                require_source(campaign['source_revision'])
                if not fits_window(local_now(),FINAL_BUDGET_S) or not host_ready():
                    event(out,'ALL_REGISTERED_DRIVES_CAPTURED_WAITING_FOR_FINAL_ANALYSIS',qualification_issued=False);time.sleep(30);continue
                with nightly_lock() as acquired:
                    if not acquired:time.sleep(30);continue
                    if not fits_window(local_now(),FINAL_BUDGET_S):continue
                    command=[sys.executable,'-m','tools.response_holdout_qualification','--registration',str(plan_path),
                        '--registration-sha256',plan_sha,'--acquisition',str(a_path),'--acquisition-sha256',a_sha,
                        '--output',str(campaign['qualification_root'])]
                    run_owned(command,out/'final-qualification.log',FINAL_BUDGET_S-60)
                break
            qualification=Path(campaign['qualification_root'])/'qualification.json'
            if not qualification.is_file():raise ValueError('Trusted issuer did not publish qualification')
            write(out/'DONE.json',dict(status='INDEPENDENT_MODEL_QUALIFIED',qualification=dict(path=str(qualification),sha256=sha(qualification)),
                driving_release_complete=False,traffic_exit_goal_complete=False))
            event(out,'INDEPENDENT_MODEL_QUALIFIED',traffic_exit_goal_complete=False)
        except BaseException as error:
            write(out/'STOP.json',dict(status='STOPPED_FOR_REVIEW',error=repr(error),local_time=local_now().isoformat(),
                original_outputs_preserved=True,automatic_capture_retry=False))
            event(out,'STOPPED_FOR_REVIEW',error=repr(error));raise


def grade(args):
    from tools.response_holdout_registration import load_registration
    from tools.response_holdout_qualification import collection_contract,_acquisition_manifest,grade_case
    plan=load_registration(args.plan,args.plan_sha);collection_contract(plan)
    acquisition=_acquisition_manifest(args.acquisition,args.acquisition_sha,plan,args.plan_sha)
    cell=next(c for c in plan['cells'] if c['id']==args.case_id);entry=next(e for e in acquisition['cells'] if e['id']==args.case_id)
    result=grade_case(dict(plan,_original_path=args.plan),args.plan_sha,cell,entry,acquisition,args.acquisition_sha,args.output)
    print(json.dumps(dict(case_id=args.case_id,status=result['status'])),flush=True)
    if result['status']!='PASS':raise SystemExit(3)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    runner=sub.add_parser('run');runner.add_argument('--campaign',required=True);runner.add_argument('--campaign-sha256',required=True)
    grader=sub.add_parser('grade')
    for name in ('plan','plan_sha','acquisition','acquisition_sha','case_id','output'):grader.add_argument('--'+name.replace('_','-'),required=True)
    args=parser.parse_args()
    if args.action=='run':
        def interrupted(signum,frame):raise KeyboardInterrupt('Worker interrupted; stop owned stage and retain originals')
        signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
        run_campaign(args.campaign,args.campaign_sha256)
    else:grade(args)


if __name__=='__main__':main()
