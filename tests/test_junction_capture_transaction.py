import importlib.util
import json
from pathlib import Path
import sys
import pytest
from tools.junction_sources import archive_sources,verify_sources
import hashlib
_spec=importlib.util.spec_from_file_location('quality_transaction',Path(__file__).resolve().parents[1]/'tools/analyze/capture_junction_mounted.py');_m=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_m)

BEFORE='''QualitySettings:
  serializedVersion: 5
  m_CurrentQuality: 1
  m_QualitySettings:
  - serializedVersion: 4
    name: Mobile
    shadows: 2
  m_PerPlatformDefaultQuality:
    Standalone: 1
'''
AFTER='''QualitySettings:
  serializedVersion: 5
  m_CurrentQuality: 0
  m_QualitySettings:
  - serializedVersion: 5
    name: Mobile
    shadows: 2
    meshLodThreshold: 1
  m_PerPlatformDefaultQuality:
    Standalone: 1
    Nintendo Switch 2: 1
'''


def command(tmp_path,after):
    project=tmp_path/'project';quality=project/'ProjectSettings/QualitySettings.asset';quality.parent.mkdir(parents=True);quality.write_text(BEFORE)
    code='from pathlib import Path; import sys; Path(sys.argv[1]).write_text(sys.argv[2])'
    args=[sys.executable,'-c',code,str(quality),after,'-executeMethod','JunctionMountedCameraCLI.Capture','-projectPath',str(project)]
    path=tmp_path/'command.json';path.write_text(json.dumps(args));return path,quality


def test_known_unity_quality_rewrite_is_restored_byte_for_byte(tmp_path):
    path,quality=command(tmp_path,AFTER);audit=tmp_path/'audit.json'
    assert _m.run_capture(path,audit)==0
    assert quality.read_bytes()==BEFORE.encode()
    r=json.loads(audit.read_text());assert r['quality_restored'] and r['status']=='PASS'
    assert r['quality_before_sha256']==r['quality_final_sha256']
    assert audit.with_name('audit-after.asset').read_text()==AFTER


def test_unrelated_quality_edit_is_preserved_and_blocks_transaction(tmp_path):
    path,quality=command(tmp_path,AFTER.replace('shadows: 2','shadows: 0'))
    with pytest.raises(RuntimeError):_m.run_capture(path,tmp_path/'audit.json')
    assert 'shadows: 0' in quality.read_text()
    assert json.loads((tmp_path/'audit.json').read_text())['status']=='FAIL'


def test_source_archive_remains_verifiable_after_live_source_changes(tmp_path):
    source=tmp_path/'source.cs';source.write_text('original');manifest=tmp_path/'sources.json'
    manifest.write_text(json.dumps(dict(schema_version='junction_mounted_sources_v1',files=[dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest())])))
    archive=tmp_path/'archive';archive_sources(manifest,archive);source.write_text('changed')
    with pytest.raises(ValueError):verify_sources(manifest)
    verify_sources(manifest,archive=archive)
    (archive/'0000.bin').write_text('tampered')
    with pytest.raises(ValueError):verify_sources(manifest,archive=archive)
