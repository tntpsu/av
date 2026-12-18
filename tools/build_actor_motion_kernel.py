"""Explicit macOS/Linux kernel build. Never invoked by runtime startup."""
from pathlib import Path
import hashlib
import json
import os
import shlex
import subprocess
import sys
import sysconfig
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'behavior/_actor_motion_native.c'
LOADER = ROOT / 'behavior/actor_motion_kernel.py'
FLAGS = ['-O2', '-ffp-contract=off', '-fno-fast-math', '-fno-builtin-pow', '-fno-builtin-sqrt']

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def build():
    if sys.platform not in ('darwin', 'linux'):
        raise RuntimeError('Explicit compiled kernel build supports macOS/Linux; Python reference remains available')
    target = ROOT / ('behavior/_actor_motion_native' + sysconfig.get_config_var('EXT_SUFFIX'))
    compiler = shlex.split(sysconfig.get_config_var('CC') or 'cc')
    link = ['-bundle', '-undefined', 'dynamic_lookup'] if sys.platform == 'darwin' else ['-shared', '-fPIC']
    with tempfile.TemporaryDirectory(prefix='av-actor-kernel-') as temporary:
        output = Path(temporary) / target.name
        command = [*compiler, *link, *FLAGS, '-I' + sysconfig.get_path('include'),
                   str(SOURCE), '-o', str(output), '-lm']
        subprocess.run(command, check=True)
        manifest = dict(source_sha256=sha(SOURCE), loader_sha256=sha(LOADER),
                        binary_sha256=sha(output), flags=FLAGS, command=command,
                        python_version=sys.version, compiler=compiler)
        staged = target.with_suffix(target.suffix + '.new')
        staged.write_bytes(output.read_bytes())
        os.replace(staged, target)
        (ROOT / 'behavior/actor_motion_build.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(dict(status='BUILT', binary=str(target), **manifest), indent=2))

if __name__ == '__main__': build()
