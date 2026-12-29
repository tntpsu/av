"""Optional exact kernel; builds are explicit and source/binary bound before load."""
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'behavior/_actor_motion_native.c'
FLAGS = ['-O2', '-ffp-contract=off', '-fno-fast-math', '-fno-builtin-pow', '-fno-builtin-sqrt']

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def _load():
    spec = importlib.util.find_spec('behavior._actor_motion_native')
    if spec is None:
        return None, dict(name='python_reference', source_sha256=sha(SOURCE), loader_sha256=sha(__file__))
    binary = Path(spec.origin).resolve()
    manifest = json.loads((ROOT / 'behavior/actor_motion_build.json').read_text())
    if (not binary.is_relative_to(ROOT / 'behavior') or
        manifest.get('source_sha256') != sha(SOURCE) or
        manifest.get('loader_sha256') != sha(__file__) or
        manifest.get('binary_sha256') != sha(binary) or
        manifest.get('flags') != FLAGS):
        raise RuntimeError('Actor kernel build differs from its explicit source/binary manifest')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, dict(name='scalar_c_v1', source_sha256=sha(SOURCE),
                            loader_sha256=sha(__file__), binary_sha256=sha(binary))

KERNEL, IDENTITY = _load()

def native_step(actors, station, speed, offset, width, centers, dt, cfg):
    if KERNEL is None:
        return None
    rows = tuple((a.lane, a.station_m, a.speed_mps, a.desired_speed_mps) for a in actors)
    p = cfg.idm
    return KERNEL.step(rows, station, speed, offset, width, centers, dt,
                p.max_accel_mps2, p.comfortable_decel_mps2, p.min_gap_m, p.time_headway_s)

def native_validated_actors(actors, lane_count, actor_class):
    if KERNEL is None or type(lane_count) is not int or not 2 <= lane_count <= 128:
        return None
    return KERNEL.validated_actors(actors, lane_count, actor_class)
