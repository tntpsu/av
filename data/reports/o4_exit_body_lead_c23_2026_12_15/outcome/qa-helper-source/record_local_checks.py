from pathlib import Path
import hashlib,json,re,subprocess,xml.etree.ElementTree as ET
D=Path(__file__).resolve().parent;C=(D/'repo').resolve()
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def result(name,expected):
    s=(D/name).read_text();matches=re.findall(r'(\d+) passed',s)
    assert matches and int(matches[-1])==expected,(name,matches[-1:])
    assert not re.search(r'\b[1-9]\d* failed\b|\b[1-9]\d* error[s]?\b',s),name
    return dict(passed=expected,original_log=str(D/name),sha256=sha(D/name),summary=s.splitlines()[-1])
full=result('full-python-r1.log',7880);timing=result('isolated-timing-r1.log',4);score=result('scoring-comfort-r1.log',66)
assert '16 skipped' in full['summary'] and '8 xfailed' in full['summary'] and '1 xpassed' in timing['summary']
native=ET.parse(D/'native-editmode-r2.xml').getroot();assert native.attrib['passed']=='80' and native.attrib['failed']=='0'
paths=subprocess.check_output(['git','ls-files','-z','--cached','--others','--exclude-standard'],cwd=C,text=True).split('\0')
ext={'.py','.cs','.c','.so','.sh','.yml','.yaml','.meta','.asmdef','.unity','.prefab','.shader','.hlsl','.cginc'}
sources={str(C/p):sha(C/p) for p in set(paths) if p and (C/p).is_file() and Path(p).suffix in ext and not p.startswith('data/reports/')}
for p in [*C.glob('behavior/_actor_motion_native*.so'),C/'behavior/actor_motion_build.json']:sources[str(p)]=sha(p)
start=(D/'full-python-r1.log').stat().st_birthtime
assert all(Path(p).stat().st_mtime<=start for p in sources),'Source changed after final full suite started'
copy=json.loads((D/'artifacts/private-player-copy-receipt.json').read_text())
audit=json.loads((D/'artifacts/native-source-audit.json').read_text())
v=dict(status='PASS',purpose='Required C23 source checks; focused design, not full B05 release',
    baseline_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=C,text=True).strip(),
    full_python=dict(full,workers=4,distribution='loadfile',skipped=16,xfailed=8,solve_timing_excluded=True),
    isolated_timing=timing,scoring_comfort=score,affected=result('affected-r2.log',101),
    preparation_guards=result('preparation-guards-r1.log',14),additional_body_coverage=result('body-lead-coverage-checks-r2.log',11),
    fresh_native_editmode_passed=80,native_test_xml_sha256=sha(D/'native-editmode-r2.xml'),
    independent_app_files=len(copy['files']),native_source_dependencies=len(audit['files']),
    tested_source_sha256=sources,all_source_mtimes_precede_final_suite_start=True,
    old_source_regressions_failed=3,model_status='UNRUN',enabled_status='UNRUN',
    retained_attempts={'native-editmode-r1.xml':'71 passing axis-only intermediate tests; superseded by rotated body source before native captures',
        'controlled-before.json':'Fresh-owner diagnostic does not reproduce recorded braking failure and remains blocked by unchanged timing',
        'controlled-current.json':'Fresh-owner diagnostic remains timing-blocked; no exact archived controller-state replay or driving qualification credit'},
    log_publication_transformation='Terminal color/trailing whitespace removed only from published text copies; original logs/hashes retained')
with (D/'local-checks-before-commit.json').open('x') as f:json.dump(v,f,indent=2);f.write('\n')
print(json.dumps(dict(status='PASS',full=7880,isolated_timing=4,scoring_comfort=66,native=80,affected=101)))
