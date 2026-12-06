import base64
import io
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import pytest

from bridge.client import UnityBridgeClient
from data.formats.data_format import CameraFrame, RecordingFrame
from data.recorder import DataRecorder


def frame(metadata=None, frame_id=7):
    return CameraFrame.from_capture(np.zeros((480, 640, 3), np.uint8), 120., frame_id, metadata=metadata)


def test_explicit_capture_epoch_is_distinct_from_camera_timestamp():
    camera = frame({'source_frame_id': 7, 'unity_frame_count': 300, 'unity_time': 4.5})
    assert camera.timestamp == 120.
    assert camera.capture_unity_time == 4.5
    assert camera.capture_unity_frame_count == 300
    assert camera.capture_source_frame_id == 7
    assert camera.capture_clock_valid


@pytest.mark.parametrize('metadata', [None, {}, {'unity_time': 4.5},
    {'source_frame_id': 8, 'unity_frame_count': 300, 'unity_time': 4.5},
    {'source_frame_id': 7, 'unity_frame_count': -1, 'unity_time': 4.5},
    {'source_frame_id': 7, 'unity_frame_count': 300, 'unity_time': float('nan')},
    {'source_frame_id': 7, 'unity_frame_count': 300, 'unity_time': True},
    {'source_frame_id': 7, 'unity_frame_count': 300, 'unity_time': -1.},
    {'source_frame_id': True, 'unity_frame_count': 300, 'unity_time': 4.5}])
def test_unsupported_or_mismatched_metadata_never_guesses_an_epoch(metadata):
    assert not frame(metadata).capture_clock_valid


def test_recorder_preserves_clock_unknowns_across_flushes_and_stride(tmp_path):
    recorder = DataRecorder(str(tmp_path), recording_name='capture_clock')
    recorder.flush_every = 2
    recorder.camera_stride = 2
    for i in range(4):
        metadata = None if i == 2 else {'source_frame_id': i, 'unity_frame_count': 100 + i, 'unity_time': 5. + i * .05}
        camera = frame(metadata, i)
        recorder.record_frame(RecordingFrame(timestamp=float(i), frame_id=i, camera_frame=camera))
    recorder.close()
    with h5py.File(recorder.output_file, 'r') as f:
        assert f['camera/frame_ids'][:].tolist() == [0, 1, 2, 3]
        assert f['camera/capture_source_frame_id'][:].tolist() == [0, 1, -1, 3]
        assert f['camera/capture_unity_frame_count'][:].tolist() == [100, 101, -1, 103]
        assert f['camera/capture_clock_valid'][:].tolist() == [1, 1, 0, 1]
        values = f['camera/capture_unity_time'][:]
        assert np.allclose(values[[0, 1, 3]], [5., 5.05, 5.15]) and np.isnan(values[2])
        assert f['camera/image_is_placeholder'][:].tolist() == [0, 1, 0, 1]
        assert f['camera/timestamps'][:].tolist() == [120.] * 4


class Response:
    def __init__(self, data=None, content=b'', headers=None):
        self.data, self.content, self.headers, self.status_code = data, content, headers or {}, 200

    def json(self):
        return self.data

    def raise_for_status(self):
        pass


def test_raw_response_binds_metadata_to_its_image_frame():
    image = np.full((2, 2, 3), 123, np.uint8)
    response = Response(content=image.tobytes(), headers={'X-AV-Shape': '2,2,3', 'X-AV-Frame-Id': '7',
                         'X-AV-Timestamp': '120', 'X-AV-Unity-Time': '4.5', 'X-AV-Unity-Frame-Count': '300'})
    pixels, stamp, fid, metadata = UnityBridgeClient._parse_raw_camera_response(response)
    camera = CameraFrame.from_capture(pixels, stamp, fid, metadata=metadata)
    assert np.array_equal(camera.image, image)
    assert camera.capture_clock_valid and camera.capture_unity_time == 4.5


@pytest.mark.parametrize('method', ['latest', 'next'])
def test_json_camera_paths_bind_source_identity(method):
    image = np.full((2, 2, 3), 35, np.uint8)
    stream = io.BytesIO()
    Image.fromarray(image).save(stream, format='PNG')
    response = Response(data={'image': base64.b64encode(stream.getvalue()).decode(), 'timestamp': 120.,
                             'frame_id': 7, 'unity_time': 4.5, 'unity_frame_count': 300})
    client = UnityBridgeClient.__new__(UnityBridgeClient)
    client.base_url = 'http://unused'
    client.use_raw_camera = False
    client.session = type('Session', (), {'get': lambda *args, **kwargs: response})()
    if method == 'latest':
        pixels, stamp, fid, metadata = client._sync_get_latest_camera_frame_with_metadata('front_center', session=client.session)
    else:
        pixels, stamp, fid, metadata = client.get_next_camera_frame_with_metadata()
    camera = CameraFrame.from_capture(pixels, stamp, fid, metadata=metadata)
    assert np.array_equal(camera.image, image)
    assert camera.capture_clock_valid and camera.capture_source_frame_id == 7


def test_active_packet_payload_binds_its_selected_camera():
    image = np.full((2, 2, 3), 93, np.uint8)
    metadata = {'packet': {}, 'vehicle_state': {}, 'front_camera': {'timestamp': 120., 'frame_id': 7,
                'camera_id': 'front_center', 'unity_frame_count': 300, 'unity_time': 4.5,
                'shape': list(image.shape), 'dtype': str(image.dtype)}}
    boundary = 'capture-clock'
    body = (f'--{boundary}\r\nContent-Type: application/json\r\n\r\n'.encode() + json.dumps(metadata).encode() +
            f'\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n'.encode() + image.tobytes() +
            f'\r\n--{boundary}--\r\n'.encode())
    response = Response(content=body, headers={'Content-Type': 'multipart/mixed; boundary=' + boundary})
    client = UnityBridgeClient.__new__(UnityBridgeClient)
    parsed = client._parse_sync_packet_payload_response(response)
    camera = CameraFrame.from_capture(parsed['image'], parsed['timestamp'], parsed['frame_id'], metadata=parsed['camera_meta'])
    assert camera.capture_clock_valid
    assert camera.capture_unity_time == 4.5 and camera.capture_unity_frame_count == 300


def test_old_recording_never_substitutes_shadow_or_camera_timestamps():
    from tools.camera_clock import selected_camera_clock
    old = {'camera/frame_ids': np.arange(3), 'camera/timestamps': np.arange(3) * .05,
           'vehicle/unity_time': np.arange(3) * .05, 'vehicle/sync_front_vehicle_time_delta_ms': np.zeros(3)}
    clock = selected_camera_clock(old)
    assert not clock['supported']
    assert clock['timestamps'] is None and not clock['observed_valid'].any()


def direct_clock():
    return {'camera/frame_ids': np.arange(5), 'camera/capture_source_frame_id': np.arange(5),
            'camera/capture_unity_frame_count': np.arange(100, 105),
            'camera/capture_unity_time': np.array([10., 10.05, 9., 9.5, 10.1]),
            'camera/capture_clock_valid': np.ones(5), 'camera/image_is_placeholder': np.array([0, 1, 0, 0, 0])}


def test_clock_order_is_checked_against_last_valid_frame_and_images_are_separate():
    from tools.camera_clock import selected_camera_clock
    clock = selected_camera_clock(direct_clock())
    assert clock['supported']
    assert clock['metadata_valid'].tolist() == [True] * 5
    assert clock['monotonic_valid'].tolist() == [True, True, False, False, True]
    assert clock['observed_valid'].tolist() == [True, False, False, False, True]


def test_reader_rechecks_identity_and_array_alignment():
    from tools.camera_clock import selected_camera_clock
    fields = direct_clock()
    fields['camera/capture_source_frame_id'][1] = 99
    assert not selected_camera_clock(fields)['metadata_valid'][1]
    fields['camera/capture_source_frame_id'] = np.arange(3)
    clock = selected_camera_clock(fields)
    assert not clock['supported'] and clock['reason'] == 'capture_fields_not_frame_aligned'
