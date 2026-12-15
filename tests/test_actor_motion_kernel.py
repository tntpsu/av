"""Exact compiled/reference behavior, including unsupported and invalid inputs."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

import pytest
from behavior import actor_motion_kernel as backend
from behavior import coordinated_prediction as motion
from behavior.coordinated_assessment import _validated_point, _validated_point_python
from behavior.exit_yield import YieldActor
from behavior.lane_change import LaneChangeConfig


@pytest.fixture
def compiled():
    if backend.KERNEL is None:
        if os.environ.get('AV_REQUIRE_ACTOR_KERNEL') == '1':
            pytest.fail('Explicit compiled kernel build required for this test environment')
        pytest.skip('Optional kernel not explicitly built; reference remains available')
    return backend.KERNEL


def rows():
    return tuple(YieldActor(str(i), i % 3, 300. + 7*i, 8. + i % 4, 12., True) for i in range(24))


def bits(result):
    actors, demands = result
    return [(a.id, a.lane, a.desired_speed_mps, a.reactive,
             struct.pack('ddd', a.station_m, a.speed_mps, demand)) for a, demand in zip(actors, demands)]


def step(actors, *, station=350., speed=8., offset=0., dt=.05):
    return (actors, station, speed, offset, SimpleNamespace(lane_count=3, lane_width_m=3.6), LaneChangeConfig(), dt)


def test_compiled_step_is_exercised_and_preserves_exact_native_scalar_results(compiled, monkeypatch):
    original = motion._actor_step_python
    def forbidden(*a, **kw): pytest.fail('Supported native fixture unexpectedly fell back')
    monkeypatch.setattr(motion, '_actor_step_python', forbidden)
    rng = random.Random(20261214)
    for _ in range(128):
        actors = tuple(YieldActor(str(i), rng.randrange(3), rng.uniform(0, 2000),
                                rng.uniform(0, 40), rng.uniform(0, 40), True) for i in range(24))
        args = step(actors, station=rng.uniform(0, 2000), speed=rng.uniform(0, 40), offset=rng.uniform(-6, 6))
        assert bits(motion.actor_step(*args)) == bits(original(*args))


@pytest.mark.parametrize('fault', ['ties', 'reverse', 'coincident_ego', 'stopped', 'zero_desired', 'signed_zero', 'boundary'])
def test_stable_leader_order_ego_insertion_stopping_and_signed_zero_match(compiled, fault):
    actors = rows(); kwargs = {}
    if fault == 'ties': actors = tuple(replace(a, station_m=350.) for a in actors)
    elif fault == 'reverse': actors = actors[::-1]
    elif fault == 'coincident_ego': actors = tuple(replace(a, station_m=350.) if i == 0 else a for i,a in enumerate(actors))
    elif fault == 'stopped': actors = tuple(replace(a, speed_mps=0.) for a in actors)
    elif fault == 'zero_desired': actors = tuple(replace(a, desired_speed_mps=0.) for a in actors)
    elif fault == 'signed_zero': actors = tuple(replace(a, speed_mps=-0., station_m=-0.) for a in actors)
    else: kwargs['offset'] = 3.6/2 + .95
    args = step(actors, **kwargs)
    assert bits(motion.actor_step(*args)) == bits(motion._actor_step_python(*args))


@pytest.mark.parametrize('fault', ['empty', 'large', 'duplicate_id', 'huge', 'negative', 'subclass', 'missing_backend'])
def test_unsupported_acceleration_inputs_keep_the_original_fallback(compiled, monkeypatch, fault):
    actors = rows()
    if fault == 'empty': actors = ()
    elif fault == 'large': actors = tuple(replace(actors[0], id=str(i), station_m=float(i)) for i in range(129))
    elif fault == 'duplicate_id': actors = tuple(replace(a, id='same') for a in actors)
    elif fault == 'huge': actors = (replace(actors[0], station_m=1e100), *actors[1:])
    elif fault == 'negative': actors = (replace(actors[0], speed_mps=-1.), *actors[1:])
    elif fault == 'subclass':
        class Custom(YieldActor): pass
        actors = (Custom(**asdict(actors[0])), *actors[1:])
    else: monkeypatch.setattr(backend, 'KERNEL', None)
    original = motion._actor_step_python; called=[]
    def reference(*a, **kw): called.append(True); return original(*a, **kw)
    monkeypatch.setattr(motion, '_actor_step_python', reference)
    args = step(actors)
    assert bits(motion.actor_step(*args)) == bits(original(*args)) and called


def test_complete_actor_endpoint_checks_keep_original_dictionary_identity(compiled):
    for actors in (rows(), [asdict(a) for a in rows()]):
        p = dict(time_s=0., actors=actors)
        new = _validated_point(p, 3); old = _validated_point_python(p, 3)
        assert new == old
        if isinstance(actors, list): assert all(a is b for a,b in zip(new['actors'], actors))


@pytest.mark.parametrize('field,value', [
    ('id', ''), ('id', None), ('lane', True), ('lane', -1), ('lane', 3), ('lane', 10**100),
    ('station_m', float('nan')), ('station_m', float('inf')), ('speed_mps', -1.),
    ('desired_speed_mps', True), ('desired_speed_mps', 10**1000), ('speed_mps', '8'),
])
def test_invalid_endpoint_errors_match_without_coercion(compiled, field, value):
    actor = asdict(rows()[0]); actor[field] = value; p = dict(actors=[actor])
    with pytest.raises(Exception) as old: _validated_point_python(p, 3)
    with pytest.raises(type(old.value)) as new: _validated_point(p, 3)
    assert str(new.value) == str(old.value)


@pytest.mark.parametrize('actor', [{}, {'id': ''}, {'id': 'car'}, {'id': None}])
def test_missing_fields_and_short_circuit_error_order_remain_identical(compiled, actor):
    with pytest.raises(Exception) as old: _validated_point_python(dict(actors=[actor]), 3)
    with pytest.raises(type(old.value)) as new: _validated_point(dict(actors=[actor]), 3)
    assert str(new.value) == str(old.value)


@pytest.mark.parametrize('change', ['source', 'loader', 'binary', 'flags', 'manifest'])
def test_changed_compiled_artifact_is_rejected_before_loading(compiled, tmp_path, change):
    root = Path(backend.__file__).resolve().parents[1]; target=tmp_path/'behavior';target.mkdir()
    (target/'__init__.py').write_text('')
    for name in ('actor_motion_kernel.py', '_actor_motion_native.c', 'actor_motion_build.json', Path(compiled.__file__).name):
        shutil.copyfile(root/'behavior'/name, target/name)
    manifest=target/'actor_motion_build.json'
    if change=='manifest': manifest.unlink()
    elif change=='flags':
        data=json.loads(manifest.read_text());data['flags']=['-ffast-math'];manifest.write_text(json.dumps(data))
    else:
        name={'source':'_actor_motion_native.c','loader':'actor_motion_kernel.py','binary':Path(compiled.__file__).name}[change]
        with (target/name).open('ab') as f:f.write(b'\n' if change!='loader' else b'\n# altered\n')
    env=dict(os.environ,PYTHONPATH=str(tmp_path),PYTHONDONTWRITEBYTECODE='1')
    result=subprocess.run([sys.executable,'-B','-c','import behavior.actor_motion_kernel'],cwd=tmp_path,env=env,capture_output=True,text=True)
    assert result.returncode != 0 and ('manifest' in result.stderr or 'FileNotFoundError' in result.stderr)
