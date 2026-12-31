"""Independent source agreement and corrupt public-artifact negatives."""
from copy import deepcopy
import hashlib,json
from pathlib import Path
import queue

import h5py
import pytest

from behavior.return_support import assess_source,capture_source
from tests.test_return_support import source_and_motion
from tools.debug_visualizer.backend.invariant_lint import check_measured_return_source
from av_stack.prediction_worker import _run


def sha(data):return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize('fault',[None,'speed_sign','source_epoch','clock','mean','covariance','authority',
    'future_qualification','source_fingerprint','input_hash','artifact_hash','path_escape','noncausal',
    'missing_payload','missing_source','unavailable','false_marker'])
def test_public_return_source_is_independently_compared_with_original_recording(tmp_path,fault):
    camera,raw,m,cfg=source_and_motion();support=assess_source(capture_source(camera,raw),m,cfg)
    assert support['state']=='current_source_observed'
    prediction=dict(source_time_s=m.time_s,source_unity_frame_count=raw['unityFrameCount'],
        source_recording_frame=0,role='executed_continuation',path=support['source']['path'],return_source_support=support)
    if fault=='speed_sign':support['current_lateral_speed_right_mps']*=-1
    if fault=='source_epoch':support['source']['time_s']-=.02
    if fault=='clock':support['source']['native_clock']['physics_time_s']-=.02
    if fault=='mean':support['source']['mean'][1]+=.01
    if fault=='covariance':support['source']['covariance'][1][1]+=.01
    if fault=='authority':support['command_authority']=True
    if fault=='future_qualification':support['future_lateral_dynamics_qualified']=True
    if fault=='unavailable':support.update(state='unavailable',reason='injected missing current source')
    if fault=='missing_payload':prediction.pop('return_source_support')
    # Rehash changed source to prove the lint compares with independent HDF
    # fields rather than accepting a self-consistent artifact alone.
    support['source_sha256']=sha(json.dumps(support['source'],sort_keys=True,allow_nan=False,separators=(',',':')).encode())
    if fault=='source_fingerprint':support['source_sha256']='0'*64
    if fault=='noncausal':prediction['source_recording_frame']=1
    folder=tmp_path/'drive.coordination';folder.mkdir()
    data=json.dumps(prediction).encode();(folder/'one.json').write_bytes(data)
    poison=b'This is not a pickle. Hashing is permitted; deserializing it is not.'
    (folder/'one.pickle').write_bytes(poison)
    reference={k:prediction[k] for k in ('source_time_s','source_unity_frame_count','source_recording_frame','role')}
    reference.update(artifact_relative_path='drive.coordination/one.json',artifact_sha256=sha(data),
        input_relative_path='drive.coordination/one.pickle',input_sha256=sha(poison),state='shadow',
        command_authority=False,qualified_for_admission=False,return_source_support_present=True)
    if fault=='input_hash':reference['input_sha256']='0'*64
    if fault=='artifact_hash':reference['artifact_sha256']='0'*64
    if fault=='path_escape':reference['artifact_relative_path']='../one.json'
    if fault=='false_marker':reference['return_source_support_present']=False
    with h5py.File(tmp_path/'drive.h5','w') as f:
        f['control/route_intent_json']=[json.dumps(dict(coordination_prediction=reference)).encode()]
        if fault!='missing_source':f['control/lane_feedback_json']=[json.dumps(camera).encode()]
        f['vehicle/unity_frame_count']=[raw['unityFrameCount']]
        f['vehicle/physics_clock_json']=[raw['physicsClockJson'].encode()]
        result=check_measured_return_source(f)
    assert result['severity']==('PASS' if fault is None else 'WARN' if fault=='unavailable' else 'FAIL'),result
    if fault is None:assert result['value']['checked']==1


def test_historical_recording_without_new_marker_remains_explicitly_unmeasured(tmp_path):
    with h5py.File(tmp_path/'legacy.h5','w') as f:
        f['control/route_intent_json']=[b'{}']
        assert check_measured_return_source(f)['severity']=='SKIP'


def return_result(blob):return dict(return_source_support=dict(state='unavailable',reason='test'))


def test_worker_advertises_only_presence_and_retains_full_public_source_in_artifact(tmp_path):
    folder=tmp_path/'drive.coordination';folder.mkdir()
    requests=queue.Queue();replies=queue.Queue()
    requests.put(('one',b'live worker input',dict(source_time_s=10.)));requests.put(None)
    _run(requests,replies,return_result,folder)
    reference=replies.get_nowait()
    assert reference['return_source_support_present'] is True
    assert 'return_source_support' not in reference
    result=json.loads((tmp_path/reference['artifact_relative_path']).read_text())
    assert result['return_source_support']['state']=='unavailable'
