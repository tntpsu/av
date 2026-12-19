from pathlib import Path
import json, hashlib, shutil, subprocess, xml.etree.ElementTree as ET
D=Path(__file__).resolve().parent; W=D.parent
P=W/'exit-origin-lead-c22-20261215'; C=(D/'repo').resolve(); A=D/'artifacts'
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
    with p.open('x') as f: json.dump(v,f,indent=2);f.write('\n')
for n in ['ssd_native_capture.py','test_ssd_capture_contract.py','verify_ssd_capture_setup.py',
          'assess_holdout.py','check_model_cell.py','grader_source_adapter.py','named_rear_attribution.py',
          'assess_safety_with_attribution.py','test_named_rear_attribution.py','ordinary_flow_proof.py',
          'test_ordinary_flow_proof.py','finish_model_checks.py','prepare_safety.py','run_safety.py',
          'anticipated_gap_coverage.py','test_anticipated_gap_coverage.py','audit_anticipation.py',
          'test_ground_footprint.py']:
    s=(P/n).read_text().replace('holdout-anticipated-gap-c22-combined','holdout-body-lead-c23')
    s=s.replace('holdout-anticipated-gap-c22','holdout-body-lead-c23').replace('safety-anticipated-gap-c22','safety-body-lead-c23')
    (D/n).write_text(s)
destination=json.loads((P/'external-capture-destination-20261213.json').read_text())
destination['recording_output_root']='/Volumes/KINGSTON/AV/captures/exit-body-lead-c23-20261215'
write(D/'external-capture-destination-20261213.json',destination)
budget=json.loads((P/'artifacts/ssd-capture-budget-20261213.json').read_text())
budget['six_case_output_reservation_bytes']=1320*5600000
budget['purpose']='Complete twelve-cell C23 output reservation; historical field name retained by unchanged guard'
write(A/'ssd-capture-budget-20261213.json',budget)
xml=D/'native-editmode-r2.xml'; x=ET.parse(xml).getroot()
assert x.attrib['result']=='Passed' and x.attrib['passed']=='80'
source=json.loads((D/'native-test-source-r2-before.json').read_text())
files=[]
for rel,h in source.items():
    p=C/'unity/AVSimulation'/rel;assert sha(p)==h
    files.append(dict(relative_path='unity/AVSimulation/'+rel,path=str(p),sha256=h))
old=json.loads((P/'artifacts/native-source-audit.json').read_text())
for e in old['files']:
    if '/Library/' not in e['relative_path']:continue
    p=C/e['relative_path'];assert sha(p)==e['sha256']
    files.append(dict(e,path=str(p)))
assert len(files)==209,len(files)
player=A/'private-player/AVSimulation.app';backup=A/'frozen-private-player-backup/AVSimulation.app'
backup.parent.mkdir(exist_ok=False)
subprocess.run(['/bin/cp','-cR',str(player),str(backup)],check=True)
shutil.copyfile(Path(str(player)+'.stamp'),Path(str(backup)+'.stamp'))
tree=Path(str(player)+'.stamp').read_text().strip();assert len(tree)==40
entries=[]
for p in player.rglob('*'):
    if not p.is_file():continue
    rel=str(p.relative_to(player));q=backup/rel
    assert q.stat().st_ino!=p.stat().st_ino and sha(q)==sha(p)
    entries.append(dict(relative_path=rel,sha256=sha(p)))
assert {e['relative_path'] for e in entries}=={str(p.relative_to(backup)) for p in backup.rglob('*') if p.is_file()}
write(A/'private-player-copy-receipt.json',dict(status='PASS',files=entries,native_tree=tree,
    source=str(player),active=str(player),backup=str(backup),all_sha256_equal=True,
    all_distinct_inodes=True,backup_never_launched=True,native_test_reuse=False))
write(A/'native-source-audit.json',dict(status='PASS',files=files,native_tree=tree,
    fresh_editmode_passes=80,test_xml=str(xml),test_xml_sha256=sha(xml),library_owner=str(C),native_test_reuse=False))
# Prospectively bind early-gap coverage to its actual positive family. The
# already-unsafe braking case retains all original model/braking requirements.
p=D/'check_model_cell.py';s=p.read_text()
needle="if cell['case']['id']=='braking_follow':\n    with h5py.File(receipt['recordings'][0]['path'],'r') as f:\n        original_rows="
assert s.count(needle)==1
s=s.replace(needle,needle.replace("=='braking_follow'","=='anticipatory_gap_control'"))
p.write_text(s)
p=D/'audit_anticipation.py';s=p.read_text().replace('awake_braking_follow','awake_anticipatory_gap_control').replace('asleep_braking_follow','asleep_anticipatory_gap_control');p.write_text(s)
# Case log names must be distinct across model and safety phases.
p=D/'run_safety.py';s=p.read_text().replace("cell['id']+'-capture.log'","'safety-'+cell['id']+'-capture.log'").replace("cell['id']+'-safety-grade.log'","'safety-'+cell['id']+'-grade.log'")
p.write_text(s)
print(json.dumps(dict(status='PREPARED',native_tests=80,native_inputs=len(files),app_files=len(entries),native_tree=tree)))
