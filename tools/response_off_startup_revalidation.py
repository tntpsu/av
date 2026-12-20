"""Explicit scorer-only revalidation of an unchanged frozen OFF acquisition.

This creates a separate report. It never edits an original verdict, changes a
source pin, captures a drive, grants authority or issues model qualification.
Run in a fresh interpreter; original producer helpers come from the frozen
checkout, while the separately identified scorer comes from the audit checkout.
"""
from pathlib import Path
import ast
import hashlib
import json
import subprocess
import sys
import types

SCHEMA='response_off_startup_correction_manifest_v1'
SCORER='tools/response_selective_design.py'
HELPER='tools/response_off_startup_revalidation.py'
REPORT_PREFIX='data/reports/o4_response_holdout_c31_2026_12_18/off-native-startup/'


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read_ref(ref):
    if (type(ref) is not dict or set(ref)!={'path','sha256'} or not Path(ref['path']).is_absolute()
            or sha(ref['path'])!=ref['sha256']):
        raise ValueError('Exact absolute original artifact reference required')
    return Path(ref['path']).read_bytes()


def git(root,*args):
    return subprocess.check_output(['git',*args],cwd=root,text=True).strip()


def assert_analysis_paths(names):
    allowed={SCORER,HELPER,'tests/test_off_native_initialization.py',
        'tests/test_off_startup_revalidation.py','data/reports/improvement_log.json'}
    if not names or any(name not in allowed and not name.startswith(('docs/',REPORT_PREFIX)) for name in names):
        raise ValueError('Scorer-only revalidation cannot retain changed runtime, native, fixture or numerical sources')


def assert_scorer_scope(original,current):
    """The original physical grader, capture path and every other node stay exact."""
    old=ast.parse(original);new=ast.parse(current)
    def partition(module):
        changed=[node for node in module.body if isinstance(node,ast.FunctionDef) and node.name=='assess_off_control']
        rest=[node for node in module.body if node not in changed]
        if len(changed)!=1:raise ValueError('One original OFF source auditor required')
        return changed[0],ast.dump(ast.Module(body=rest,type_ignores=[]),include_attributes=False)
    a,rest_a=partition(old);b,rest_b=partition(new)
    if rest_a!=rest_b or ast.dump(a.args)!=ast.dump(b.args):
        raise ValueError('Only the OFF source-audit body may change for this revalidation')


def verify_analysis(manifest):
    if manifest.get('schema')!=SCHEMA:raise ValueError('Explicit prospective scorer-correction manifest required')
    frozen=Path(manifest['frozen_root']).resolve();audit=Path(manifest['analysis_root']).resolve()
    old=manifest['runtime_source_revision'];head=manifest['analysis_source_revision']
    for root,revision in ((frozen,old),(audit,head)):
        if git(root,'rev-parse','HEAD')!=revision or git(root,'status','--porcelain'):
            raise ValueError('Original runtime and audited analysis checkouts must remain clean and pinned')
    subprocess.run(['git','merge-base','--is-ancestor',old,head],cwd=audit,check=True)
    names=git(audit,'diff','--name-only',old,head).splitlines();assert_analysis_paths(names)
    sources={}
    for key,name in (('scorer',SCORER),('helper',HELPER)):
        ref=manifest[key];path=Path(ref['path']).resolve()
        if path!=(audit/name).resolve():raise ValueError('Correction must identify its actual committed analysis source')
        content=read_ref(ref);committed=subprocess.check_output(['git','show',head+':'+name],cwd=audit)
        if content!=committed:raise ValueError('Current correction differs from its committed source')
        sources[key]=content
    if Path(manifest['helper']['path']).resolve()!=Path(__file__).resolve():
        raise ValueError('Executing revalidation helper differs from the declared analysis source')
    original=subprocess.check_output(['git','show',old+':'+SCORER],cwd=frozen)
    if original!=(frozen/SCORER).read_bytes():raise ValueError('Original frozen scorer changed')
    assert_scorer_scope(original,sources['scorer'])
    if git(frozen,'rev-parse',old+':unity/AVSimulation')!=git(audit,'rev-parse',head+':unity/AVSimulation'):
        raise ValueError('Native source cannot change in a scorer-only continuation')
    ready=json.loads(read_ref(manifest['analysis_readiness']))
    if ready.get('source_revision')!=head or ready.get('platform')!='darwin':
        raise ValueError('Actual current Mac analysis readiness required')
    checks=ready.get('checks',{})
    if set(checks)!={'full_python','isolated_timing','scoring_comfort'}:
        raise ValueError('All required original analysis check groups required')
    for check in checks.values():
        if check.get('exit_code')!=0 or check.get('source_revision')!=head:
            raise ValueError('Analysis check did not pass on this exact source')
        read_ref(check['log'])
    for name,value in ready['source_sha256'].items():
        if sha(name)!=value:raise ValueError('Checked analysis source changed')
    ci=json.loads(read_ref(ready['ci']))
    if (ci.get('head_sha')!=head or ci['workflow_run'].get('status')!='completed'
            or ci['workflow_run'].get('conclusion')!='success' or not ci['jobs']
            or any(j.get('status')!='completed' or j.get('conclusion')!='success'
                or any(s.get('conclusion')!='success' for s in j['steps']) for j in ci['jobs'])):
        raise ValueError('Complete exact-head original analysis CI success required')
    for ref in ci['original_job_logs']:
        read_ref({k:ref[k] for k in ('path','sha256')})
    tree=json.loads(read_ref(manifest['analysis_ci_tree_audit']))
    if (tree.get('head_sha')!=head or tree.get('complete_tree_identical') is not True
            or tree.get('tested_tree')!=tree.get('candidate_tree')):
        raise ValueError('Complete tested analysis tree must match the candidate')
    return frozen,sources['scorer']


def revalidate(manifest_path,manifest_sha,case_id,original_ref,output):
    out=Path(output)
    if out.exists():raise ValueError('Separate revalidation output must be new')
    manifest=json.loads(read_ref(dict(path=str(Path(manifest_path).resolve()),sha256=manifest_sha)))
    frozen,scorer_source=verify_analysis(manifest)
    sys.path.insert(0,str(frozen))
    import tools.response_selective_design as original
    if Path(original.__file__).resolve()!=(frozen/SCORER).resolve():
        raise ValueError('A fresh interpreter must load helpers from the original frozen checkout')
    from tools.response_holdout_registration import load_design_registration
    from tools.response_holdout_qualification import _acquisition_manifest,original_recording,verify_acquisition
    plan_ref=manifest['original_plan'];acq_ref=manifest['original_acquisition']
    read_ref(plan_ref);read_ref(acq_ref)
    plan=load_design_registration(plan_ref['path'],plan_ref['sha256']);original.validate_design_sources(plan)
    acq=_acquisition_manifest(acq_ref['path'],acq_ref['sha256'],plan,plan_ref['sha256'])
    cell=next(c for c in plan['cells'] if c['id']==case_id)
    if cell['design_kind']!='off_no_request':raise ValueError('Correction is confined to the matched no-request OFF control')
    entry=next(c for c in acq['cells'] if c['id']==case_id)
    receipt=verify_acquisition(cell,entry,acq,plan,plan_ref['sha256'],acq_ref['sha256'])
    raw=original_recording(entry,receipt);raw_before=sha(raw)
    retained=read_ref(original_ref);prior=json.loads(retained)
    assessment_ref=dict(path=str(Path(original_ref['path']).parent/'assessment.json'),sha256=prior['assessment_sha256'])
    assessment=json.loads(read_ref(assessment_ref))
    if (prior.get('id')!=case_id or prior.get('status')!='NOT_MET'
            or prior.get('source',{}).get('failures')!=['off_control_foreign_native_actor_or_truth_registry']
            or prior.get('physical',{}).get('status')!='PASS' or prior.get('recording_sha256')!=raw_before
            or prior.get('plan_sha256')!=plan_ref['sha256'] or prior.get('acquisition_sha256')!=acq_ref['sha256']
            or assessment.get('source')!=prior['source'] or assessment.get('physical')!=prior['physical']
            or prior.get('model_predictions_scored')!=0):
        raise ValueError('Only the retained sole startup-registry audit mismatch may be revalidated here')
    scorer=types.ModuleType('explicit_off_startup_analysis');scorer.__file__=manifest['scorer']['path']
    # Compile the exact separately named, committed and hashed Python SOURCE.
    # No old module is patched and no archived controller/input is loaded.
    exec(compile(scorer_source,scorer.__file__,'exec'),scorer.__dict__)
    context=dict(plan,_original_path=plan_ref['path'])
    result=scorer.grade_off_control(context,plan_ref['sha256'],cell,entry,acq,acq_ref['sha256'],out)
    if sha(raw)!=raw_before or read_ref(original_ref)!=retained:
        raise ValueError('Revalidation changed original acquisition or verdict')
    result.update(schema='response_selective_design_revalidation_v1',plan_sha256=plan_ref['sha256'],
        acquisition_sha256=acq_ref['sha256'],correction_manifest_sha256=manifest_sha,
        original_failed_report=original_ref,original_failed_assessment=assessment_ref,original_status='NOT_MET',
        runtime_source_revision=manifest['runtime_source_revision'],analysis_source_revision=manifest['analysis_source_revision'],
        analysis_scorer=manifest['scorer'],analysis_helper=manifest['helper'],scorer_only=True,
        runtime_native_and_numerical_sources_unchanged=True,raw_unchanged=True,
        original_verdict_unchanged=True,model_qualification_issued=False,independent_qualification_credit=False,
        driving_release_complete=False)
    with (out/'revalidation-report.json').open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return result


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','manifest_sha256','case_id','original_report','original_report_sha256','output'):
        parser.add_argument('--'+name.replace('_','-'),required=True)
    args=parser.parse_args()
    result=revalidate(args.manifest,args.manifest_sha256,args.case_id,
        dict(path=str(Path(args.original_report).resolve()),sha256=args.original_report_sha256),args.output)
    print(json.dumps(dict(id=result['id'],status=result['status'],scorer_only=True,
        original_verdict_unchanged=True,model_qualification_issued=False)))
    raise SystemExit(0 if result['status']=='PASS' else 3)


if __name__=='__main__':main()
