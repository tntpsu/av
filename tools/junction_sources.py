"""Content-addressed native source verification and portable snapshots."""
import hashlib
import json
from pathlib import Path


def sha(raw):return hashlib.sha256(raw).hexdigest()


def verify_sources(manifest_path,*,expected_sha256=None,archive=None):
    raw=Path(manifest_path).read_bytes();fingerprint=sha(raw)
    if expected_sha256 is not None and fingerprint!=expected_sha256:raise ValueError('Source manifest hash mismatch')
    manifest=json.loads(raw)
    if manifest.get('schema_version')!='junction_mounted_sources_v1' or not manifest.get('files'):raise ValueError('Unsupported native source manifest')
    archived={}
    if archive is not None:
        archive=Path(archive).resolve();index=json.loads((archive/'index.json').read_text())
        if index.get('schema_version')!='junction_source_archive_v1' or index.get('manifest_sha256')!=fingerprint:raise ValueError('Wrong source archive')
        archived={p['original_path']:p for p in index['files']}
        if len(archived)!=len(manifest['files']):raise ValueError('Incomplete source archive')
    seen=set()
    for pin in manifest['files']:
        if pin['path'] in seen:raise ValueError('Duplicate native source pin')
        seen.add(pin['path']);path=Path(pin['path'])
        if archive is not None:
            record=archived.get(pin['path'])
            if record is None or record['sha256']!=pin['sha256']:raise ValueError('Archive pin mismatch')
            path=(archive/record['archive_path']).resolve()
            if not path.is_relative_to(archive):raise ValueError('Source archive path escaped its root')
        if sha(path.read_bytes())!=pin['sha256']:raise ValueError('Native source changed: '+pin['path'])
    return manifest


def archive_sources(manifest_path,destination):
    manifest=verify_sources(manifest_path);destination=Path(destination)
    if destination.exists():raise ValueError('Source archive must be new')
    destination.mkdir(parents=True);rows=[]
    for i,pin in enumerate(manifest['files']):
        raw=Path(pin['path']).read_bytes()
        if sha(raw)!=pin['sha256']:raise ValueError('Source changed while snapshotting')
        name=f'{i:04d}.bin'
        with (destination/name).open('xb') as stream:stream.write(raw)
        rows.append(dict(original_path=pin['path'],archive_path=name,sha256=pin['sha256']))
    index=dict(schema_version='junction_source_archive_v1',manifest_sha256=sha(Path(manifest_path).read_bytes()),files=rows)
    with (destination/'index.json').open('x') as stream:json.dump(index,stream,indent=2);stream.write('\n')
    verify_sources(manifest_path,archive=destination)
