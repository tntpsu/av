"""Drain Unity stdout independently of frame delivery for a development capture."""
import hashlib
import json
import os
from pathlib import Path
import sys


def drain(source, path):
    # Preserve every byte. Limit memory even if the player is exceptionally noisy.
    total = 0
    digest = hashlib.sha256()
    with path.open('xb', buffering=256 * 1024) as output:
        while True:
            chunk = source.read(128 * 1024)
            if not chunk:
                break
            total += output.write(chunk)
            digest.update(chunk)
        output.flush()
        os.fsync(output.fileno())
    with path.with_suffix('.complete.json').open('x') as done:
        json.dump(dict(bytes=total, sha256=digest.hexdigest()), done)


def verified(path):
    try:
        expected = json.loads(path.with_suffix('.complete.json').read_bytes())
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            stream.seek(0)
            markers = any(b'[UNITY UPDATE GAP]' in line for line in stream)
        return markers and expected == dict(bytes=path.stat().st_size, sha256=actual)
    except (ValueError, OSError):
        return False


if __name__ == '__main__':
    drain(sys.stdin.buffer, Path(sys.argv[1]))
