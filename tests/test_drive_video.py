"""Real MP4 validation: clock, placeholder holds, clip order, labels and cleanup."""
import json
from pathlib import Path
import shutil
import subprocess
import time

import cv2
from flask import Flask
import h5py
import numpy as np
import pytest

from tools.drive_video import Clip, ExportCancelled, export_video, recording_info, validate_clips
from tools.debug_visualizer.backend.video_exports import create_video_blueprint


def make_drive(path, color=(240, 10, 10), *, sparse=False, topdown=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 41
    t = 100 + np.arange(n) * .05
    images = np.zeros((n, 48, 64, 3), dtype=np.uint8)
    images[:] = color
    flags = np.zeros(n, dtype=np.uint8)
    if sparse:
        flags[:] = 1; flags[[0, 20, 40]] = 0
        images[flags == 1] = 0
        images[20:] = (10, 10, 240)
        images[flags == 1] = 0
    with h5py.File(path, "w") as f:
        f.attrs['metadata'] = json.dumps({'recording_provenance': {'track_id': 'test_maneuver'}})
        f['vehicle/timestamps'] = t
        f['vehicle/unity_time'] = t
        f['vehicle/speed'] = np.full(n, 12.)
        f['control/steering'] = np.zeros(n)
        f['control/lane_change_state'] = np.array(['changing'] * n, dtype=h5py.string_dtype())
        f['camera/images'] = images
        f['camera/image_is_placeholder'] = flags
        f['camera/timestamps'] = t
        f['camera/frame_ids'] = np.arange(n) + 9000  # Unity counter, never an image index
        if topdown:
            overhead = np.tile(np.array([20, 230, 20], dtype=np.uint8), (11, 48, 64, 1))
            overhead[5:] = (230, 230, 20)
            f['camera/topdown_images'] = overhead
            f['camera/topdown_timestamps'] = t[::4]
            f['camera/topdown_image_is_placeholder'] = np.zeros(11, dtype=np.uint8)
    return path


@pytest.fixture(autouse=True)
def ffmpeg_available():
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        pytest.skip('FFmpeg/ffprobe not installed')


def probe(path):
    return json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
                                              '-show_entries', 'stream=codec_name,width,height,nb_frames:format=duration', '-of', 'json', str(path)]))


def frame_at(path, seconds):
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
        ok, image = cap.read()
        assert ok
        return image
    finally:
        cap.release()


def test_sparse_capture_holds_real_images_and_keeps_real_duration(tmp_path):
    source = make_drive(tmp_path / 'drive.h5', sparse=True)
    info = recording_info(source)
    assert info['duration'] == 2 and info['cameras']['front']['capture_fps'] == 1
    out = tmp_path / 'held.mp4'
    result = export_video([Clip(source)], out, labels=False, fps=10)
    data = probe(out)
    assert data['streams'][0]['codec_name'] == 'h264'
    assert int(data['streams'][0]['nb_frames']) == 20
    assert float(data['format']['duration']) == pytest.approx(2, abs=.02)
    assert frame_at(out, .5)[240, 320, 2] > 200  # red, not the zero placeholder
    assert frame_at(out, 1.5)[240, 320, 0] > 200  # blue from the next real capture
    assert result['clips'][0]['cameras']['front']['real_frames'] == 3


def test_montage_order_ranges_and_slow_motion(tmp_path):
    red = make_drive(tmp_path / 'red.h5')
    blue = make_drive(tmp_path / 'blue.h5', (10, 10, 240))
    out = tmp_path / 'montage.mp4'
    result = export_video([Clip(blue, .5, 1., 'Second drive first'), Clip(red, 1., 1.5, 'First drive second')],
                          out, labels=False, fps=10, playback_rate=.5)
    assert result['duration'] == 2
    assert frame_at(out, .5)[240, 320, 0] > 200
    assert frame_at(out, 1.5)[240, 320, 2] > 200
    assert [c['label'] for c in result['clips']] == ['Second drive first', 'First drive second']


def test_topdown_own_cadence_and_labels(tmp_path):
    source = make_drive(tmp_path / 'drive.h5', topdown=True)
    clean, labeled = tmp_path / 'clean.mp4', tmp_path / 'labeled.mp4'
    export_video([Clip(source, 0, .5, 'Passing')], clean, view='split', labels=False, fps=10)
    export_video([Clip(source, 0, .5, 'Passing')], labeled, view='split', labels=True, fps=10)
    a, b = frame_at(clean, .2), frame_at(labeled, .2)
    assert a.shape == b.shape == (480, 1280, 3)
    assert a[240, 960, 1] > 200
    assert np.mean(np.abs(a[:40].astype(float) - b[:40].astype(float))) > 30
    assert np.count_nonzero(np.all(b[442:] > 200, axis=2)) > 20  # visible label glyphs


def test_playback_clock_is_not_the_old_fast_recorded_counter(tmp_path):
    source = make_drive(tmp_path / 'drive.h5')
    with h5py.File(source, 'r+') as f:
        f['vehicle/timestamps'][:] = 100 + np.arange(41) * .1
    assert recording_info(source)['duration'] == pytest.approx(2.)
    out = tmp_path / 'clock.mp4'
    export_video([Clip(source)], out, labels=False, fps=10)
    assert float(probe(out)['format']['duration']) == pytest.approx(2, abs=.02)


def test_topdown_frames_are_selected_on_their_own_timestamp_axis(tmp_path):
    source = make_drive(tmp_path / 'drive.h5', topdown=True)
    out = tmp_path / 'overhead.mp4'
    export_video([Clip(source, 0, 1.8)], out, view='topdown', labels=False, fps=10)
    early, later = frame_at(out, .6), frame_at(out, 1.4)
    assert early[240, 320, 1] > 200 and early[240, 320, 2] < 50
    assert later[240, 320, 1] > 200 and later[240, 320, 2] > 200


def test_camera_does_not_show_a_future_image_before_its_first_capture(tmp_path):
    source = make_drive(tmp_path / 'drive.h5', topdown=True)
    with h5py.File(source, 'r+') as f:
        f['camera/topdown_timestamps'][:] += .5
    out = tmp_path / 'delayed.mp4'
    export_video([Clip(source, 0, 1.)], out, view='topdown', labels=False, fps=10)
    assert frame_at(out, .2)[240, 320].max() < 10
    assert frame_at(out, .7)[240, 320, 1] > 200


def test_invalid_ranges_cameras_and_existing_output_are_preserved(tmp_path):
    source = make_drive(tmp_path / 'drive.h5')
    for clip in [Clip(source, -1, 1), Clip(source, 1, 1), Clip(source, 0, 3), Clip(source, float('nan'), 1)]:
        with pytest.raises(ValueError):
            validate_clips([clip])
    with pytest.raises(ValueError, match='topdown'):
        validate_clips([Clip(source)], view='split')
    out = tmp_path / 'existing.mp4'; out.write_bytes(b'keep me')
    with pytest.raises(ValueError, match='already exists'):
        export_video([Clip(source)], out)
    assert out.read_bytes() == b'keep me'


def test_cancel_leaves_no_partial_movie(tmp_path):
    source = make_drive(tmp_path / 'drive.h5')
    out = tmp_path / 'cancelled.mp4'
    with pytest.raises(ExportCancelled):
        export_video([Clip(source)], out, cancelled=lambda: True)
    assert not out.exists() and not list(tmp_path.glob('.drive-video-*'))


def test_missing_ffmpeg_has_actionable_error(tmp_path, monkeypatch):
    source = make_drive(tmp_path / 'drive.h5')
    monkeypatch.setattr('tools.drive_video.shutil.which', lambda _: None)
    with pytest.raises(RuntimeError, match='FFmpeg'):
        export_video([Clip(source)], tmp_path / 'no.mp4')


def api(tmp_path):
    library = tmp_path / 'recordings'
    source = make_drive(library / 'nested' / 'drive.h5')
    app = Flask(__name__)
    bp = create_video_blueprint(library, tmp_path / 'videos')
    app.register_blueprint(bp)
    return app.test_client(), bp.manager, source


def test_api_exports_downloadable_movie_and_rejects_path_escape(tmp_path):
    client, manager, source = api(tmp_path)
    try:
        assert client.get('/api/recording/nested/drive.h5/video-info').status_code == 200
        assert client.post('/api/video/exports', json={'clips': [{'recording': '../outside.h5'}]}).status_code == 400
        outside = make_drive(tmp_path / 'outside.h5')
        (source.parent / 'link.h5').symlink_to(outside)
        assert client.post('/api/video/exports', json={'clips': [{'recording': 'nested/link.h5'}]}).status_code == 400
        assert client.post('/api/video/exports', json={'clips': [], 'labels': True}).status_code == 400
        response = client.post('/api/video/exports', json={'clips': [{'recording': 'nested/drive.h5', 'start': 0, 'end': .5, 'label': 'Pass'}]})
        assert response.status_code == 202
        job_id = response.json['id']
        for _ in range(150):
            state = client.get(f'/api/video/exports/{job_id}').json
            if state['status'] in ('done', 'error'): break
            time.sleep(.02)
        assert state['status'] == 'done', state
        assert state['progress'] == 1 and state['duration'] == .5
        movie = client.get(state['download_url'])
        assert movie.status_code == 200 and movie.mimetype == 'video/mp4'
        assert 'attachment' in movie.headers['Content-Disposition']
        assert 'attachment' not in client.get(state['download_url'] + '?inline=1').headers['Content-Disposition']
        # A completed artifact remains downloadable after rebuilding the job manager.
        replacement = create_video_blueprint(source.parents[1], tmp_path / 'videos').manager
        assert replacement.status(job_id)['status'] == 'done'
        replacement.pool.shutdown(wait=True)
    finally:
        manager.pool.shutdown(wait=True)
