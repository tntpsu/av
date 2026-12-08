#!/usr/bin/env python3
"""Run the mounted Unity capture with transactional project-quality restoration.

Unity can reserialize QualitySettings on exit after runtime quality selection.
Only known Unity6 serialization changes and the temporary selected tier may be
restored. Unrelated settings edits are retained and fail the transaction.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.junction_sources import archive_sources,verify_sources


def quality_document(raw):
    text=raw.decode('utf-8-sig');start=text.find('QualitySettings:')
    if start<0:raise ValueError('Invalid Unity quality settings document')
    return yaml.safe_load(text[start:])['QualitySettings']


def compatible_quality_rewrite(before,after):
    a=quality_document(before);b=quality_document(after)
    if b.get('m_CurrentQuality') not in (a.get('m_CurrentQuality'),0):return False
    b['m_CurrentQuality']=a.get('m_CurrentQuality')
    for original,current in zip(a.get('m_QualitySettings',[]),b.get('m_QualitySettings',[])):
        if original.get('serializedVersion')==4 and current.get('serializedVersion')==5:current['serializedVersion']=4
        if 'meshLodThreshold' not in original and current.get('meshLodThreshold')==1:current.pop('meshLodThreshold')
    old=a.get('m_PerPlatformDefaultQuality',{});new=b.get('m_PerPlatformDefaultQuality',{})
    if 'Nintendo Switch 2' not in old and new.get('Nintendo Switch 2')==1:new.pop('Nintendo Switch 2')
    return a==b


def run_capture(command_path,audit_path,*,source_archive=None):
    if audit_path.exists():raise ValueError('Quality transaction audit must be new')
    command=json.loads(command_path.read_text())
    if not isinstance(command,list) or not all(isinstance(v,str) for v in command):raise ValueError('Expected a Unity argument array')
    if '-executeMethod' not in command or command[command.index('-executeMethod')+1]!='JunctionMountedCameraCLI.Capture':raise ValueError('Only the mounted capture entry point is allowed')
    if source_archive is not None:archive_sources(Path(command[command.index('-junctionSources')+1]),source_archive)
    project=Path(command[command.index('-projectPath')+1]).resolve();quality=project/'ProjectSettings/QualitySettings.asset';before=quality.read_bytes()
    audit_path.parent.mkdir(parents=True,exist_ok=True);before_path=audit_path.with_name(audit_path.stem+'-before.asset');after_path=audit_path.with_name(audit_path.stem+'-after.asset')
    with before_path.open('xb') as stream:stream.write(before)
    code=None;error=None;restored=False
    try:code=subprocess.run(command,check=False).returncode
    except BaseException as exc:error=repr(exc)
    finally:
        after=quality.read_bytes()
        with after_path.open('xb') as stream:stream.write(after)
        if before!=after:
            if compatible_quality_rewrite(before,after):quality.write_bytes(before);restored=True
            else:error='Unrelated quality settings changed; preserved for review'
        if error is None and code==0 and '-junctionSources' in command:
            try:verify_sources(Path(command[command.index('-junctionSources')+1]),expected_sha256=command[command.index('-junctionSourcesSha')+1])
            except (ValueError,OSError) as exc:error=str(exc)
        report=dict(status='PASS' if error is None and code==0 else 'FAIL',unity_return_code=code,error=error,quality_restored=restored,
            quality_before_sha256=hashlib.sha256(before).hexdigest(),quality_after_unity_sha256=hashlib.sha256(after).hexdigest(),
            quality_final_sha256=hashlib.sha256(quality.read_bytes()).hexdigest(),command_sha256=hashlib.sha256(command_path.read_bytes()).hexdigest())
        with audit_path.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    if error:raise RuntimeError(error)
    return code


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--command',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--source-archive',type=Path);a=p.parse_args()
    try:return run_capture(a.command,a.audit,source_archive=a.source_archive)
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as error:print(str(error),file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
