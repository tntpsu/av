"""Source-bound receipts for native moving-junction shadow acquisitions."""
import hashlib
import json
import re
from pathlib import Path
from tools.junction_sources import verify_sources


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_capture(receipt_path, recording, track, surface):
    receipt_path = Path(receipt_path)
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get('schema_version') != 'junction_motion_capture_v1' or
            receipt.get('purpose') != 'moving_junction_shadow_only' or receipt.get('controller_feedback_enabled') is not False):
        raise ValueError('Expected unqualified moving-junction shadow receipt')
    for key, actual in [('recording', recording), ('track', track), ('surface', surface)]:
        pin = receipt[key]
        if Path(pin['path']).resolve() != Path(actual).resolve() or sha(actual) != pin['sha256']:
            raise ValueError('Capture artifact mismatch: ' + key)
    native = receipt['native_sources']
    verify_sources(Path(native['path']), expected_sha256=native['sha256'])
    closure = receipt['source_closure']
    if sha(closure['path']) != closure['sha256']:
        raise ValueError('Wrong moving source closure')
    files = json.loads(Path(closure['path']).read_text())['files']
    if not files or len({p['path'] for p in files}) != len(files):
        raise ValueError('Incomplete or duplicate source closure')
    for pin in files:
        if sha(pin['path']) != pin['sha256']:
            raise ValueError('Moving source changed: ' + pin['path'])
    log = receipt['player_log']
    if sha(log['path']) != log['sha256']:
        raise ValueError('Native installation log changed')
    marker = r'JUNCTION_SHADOW_INSTALLED physicsTime=([0-9.eE+\-]+) surfaceSha=' + receipt['surface']['sha256'] + r' source=mainline_collider_pilot branchControl=false'
    matches = re.findall(marker, Path(log['path']).read_text())
    if len(matches) != 1:
        raise ValueError('Source-bound passive scenery installation is unproven')
    if receipt.get('physical_display_wakes'):
        raise ValueError('Display woke during the registered capture')
    receipt['verified_installation_time_s'] = float(matches[0])
    return receipt
