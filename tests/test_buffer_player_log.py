"""An optional development logger must preserve every byte and the native PID."""
from io import BytesIO
from pathlib import Path
import os
import subprocess
import sys
import time

import pytest

from tools.buffer_player_log import drain, verified


def test_log_is_exclusive_and_matches_entire_stream(tmp_path):
    path = tmp_path/'player.log'
    data = b'[UNITY UPDATE GAP] test\n' + bytes(range(256))*8193 + b'last line'
    drain(BytesIO(data), path)
    assert verified(path) and path.read_bytes() == data
    with pytest.raises(FileExistsError):
        drain(BytesIO(b'replacement'), path)
    path.write_bytes(data[:-1])
    assert not verified(path)


def test_no_credit_for_incomplete_or_non_player_output(tmp_path):
    path = tmp_path/'player.log'
    assert not verified(path)
    drain(BytesIO(b'bootstrap only'), path)
    assert not verified(path)
    path.with_suffix('.complete.json').unlink()
    assert not verified(path)


@pytest.mark.parametrize('enabled', [False, True])
def test_bash_launch_keeps_native_pid_and_preserves_output(tmp_path, enabled):
    root = Path(__file__).resolve().parents[1]
    text = (root/'start_av_stack.sh').read_text()
    start = text.index('        if [ -n "${AV_DEVELOPMENT_PLAYER_LOG:-}"')
    end = text.index('        UNITY_PLAYER_PID=$!', start)
    player = tmp_path/'test player'
    player.write_text('#!/bin/bash\necho "$$ $*"\necho "[UNITY UPDATE GAP] test" >&2\n')
    player.chmod(0o700)
    path = tmp_path/'player.log'
    env = dict(os.environ, SCRIPT_DIR=str(root), VENV_PATH=sys.prefix, exec_path=str(player),
               AV_DEVELOPMENT_PLAYER_LOG=str(path) if enabled else '')
    command = 'set -e\nUNITY_PLAYER_ARGS=(--track-yaml test)\n' + text[start:end] + '''
pid=$!
echo "owner $pid"
wait "$pid"
'''
    proc = subprocess.run(['/bin/bash','-c',command], env=env, text=True, capture_output=True, check=True, timeout=10)
    pid = next(x.split()[1] for x in proc.stdout.splitlines() if x.startswith('owner '))
    if enabled:
        until = time.monotonic() + 5
        while not verified(path) and time.monotonic() < until:
            time.sleep(.01)
        assert verified(path)
        assert path.read_text().splitlines() == [f'{pid} --track-yaml test -logFile -','[UNITY UPDATE GAP] test']
    else:
        assert f'{pid} --track-yaml test' in proc.stdout.splitlines()
        assert '[UNITY UPDATE GAP] test' in proc.stderr and not path.exists()
