"""Power-log byte provenance and unchanged display rejection, without a drive."""
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from behavior.coordination_evidence import file_sha
from tools import response_display_bootstrap as bootstrap
from tools import response_native_capture as capture
from tools import response_overnight as overnight
from tests.test_response_acquisition_contract import acquisition, check_receipt


@pytest.mark.parametrize('value', ['already decoded', bytearray(b'raw'), None])
def test_power_decoder_requires_original_bytes(value):
    with pytest.raises(TypeError, match='Original power-command bytes'):
        bootstrap.decode_power_output(value)


@pytest.mark.parametrize('raw, expected', [
    ('valid UTF-8 device: café'.encode(), 'valid UTF-8 device: café'),
    (b'device: Test\xd5s Keyboard', r'device: Test\xd5s Keyboard'),
    (b'prefix\x85suffix\nnext', 'prefix\\x85suffix\nnext'),
])
def test_valid_text_is_preserved_and_invalid_bytes_are_visible(raw, expected):
    assert bootstrap.decode_power_output(raw) == expected


@pytest.mark.parametrize('name', [
    'Codex Computer Use interaction', 'Jump Desktop Connect Remote Connection',
])
def test_legacy_device_footer_cannot_hide_an_in_interval_interaction(name):
    start = datetime.fromisoformat('2026-12-24T05:00:00.500000+00:00')
    event = '2026-12-24 00:00:00 Created ' + name
    raw = (event + '\n').encode() + b'   device: Test\xd5s Keyboard\n'
    assert capture.display_events(bootstrap.decode_power_output(raw), start, start + timedelta(seconds=350)) == ([], [event])


def test_power_snapshot_retains_original_bytes_instead_of_reencoding(tmp_path, monkeypatch):
    original = b'active power evidence\ndevice: Test\xd5s Keyboard\n'
    calls = []
    def output(command, **kwargs):
        assert 'text' not in kwargs and 'encoding' not in kwargs
        calls.append(command)
        return original
    monkeypatch.setattr(capture.subprocess, 'check_output', output)
    capture.power(tmp_path, 'before')
    assert calls == [['pmset', '-g', 'assertions'], ['ioreg', '-n', 'IODisplayWrangler', '-r', '-d', '1', '-w', '0']]
    assert (tmp_path / 'power-before.txt').read_bytes() == original
    assert (tmp_path / 'display-before.txt').read_bytes() == original


def test_awake_bootstrap_still_requires_actual_wake_with_legacy_footer(monkeypatch):
    start = datetime.fromisoformat('2026-12-24T05:00:00+00:00')
    class Clock:
        now = staticmethod(lambda zone: start)
        strptime = staticmethod(datetime.strptime)
    asleep = dict(main_display_id=3, displays=[dict(id=3, asleep=True)])
    awake = dict(main_display_id=3, displays=[dict(id=3, asleep=False)])
    states = iter([asleep, awake, awake])
    monkeypatch.setattr(bootstrap, 'datetime', Clock)
    monkeypatch.setattr(bootstrap, 'display_state', lambda: next(states))
    monkeypatch.setattr(bootstrap.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(returncode=0))
    raw = b'2026-12-24 00:00:00 Display is turned on\ndevice: Test\xd5s Keyboard\n'
    monkeypatch.setattr(bootstrap.subprocess, 'check_output', lambda *args, **kwargs: raw)
    result = bootstrap.wake_for_player()
    assert result['final_display_state'] == awake
    assert result['power_on_notifications'] == ['2026-12-24 00:00:00 Display is turned on']
    assert result['controller_started'] is False and result['recording_started'] is False


@pytest.mark.parametrize('active', [False, True])
def test_sleep_admission_retains_remote_rejection_with_legacy_device_name(tmp_path, monkeypatch, active):
    monkeypatch.setattr(overnight, 'NIGHTLY_LOCK', tmp_path / 'unused-lock')
    monkeypatch.setattr(capture, 'exclusive_host', lambda: None)
    assertion = b'PreventSystemSleep Jump Desktop Connect Remote Connection\n' if active else b'UserIsActive unrelated\n'
    def output(command, **kwargs):
        if command[0] == 'ps':
            return '123 unrelated-process\n'
        assert command == ['pmset', '-g', 'assertions'] and 'text' not in kwargs
        return assertion + b'device: Test\xd5s Keyboard\n'
    monkeypatch.setattr(overnight.subprocess, 'check_output', output)
    assert overnight.host_ready('asleep') is (not active)


def add_raw_power_log(fixture, data):
    _, plan, _, receipt, _ = fixture
    path = Path(plan['cells'][0]['receipt_path']).parent / 'power-log.raw'
    path.write_bytes(data)
    receipt['power_log_raw'] = dict(path=str(path), sha256=file_sha(path))
    return path


def test_qualifier_reads_original_legacy_footer_without_granting_driving_credit(acquisition):
    add_raw_power_log(acquisition, b'past log\ndevice: Test\xd5s Keyboard\n')
    assert check_receipt(acquisition) == acquisition[3]


@pytest.mark.parametrize('fault', ['changed_hash', 'foreign_path', 'hidden_interaction', 'hidden_wake'])
def test_raw_power_log_cannot_be_changed_or_omit_original_events(acquisition, fault):
    data = b'device: Test\xd5s Keyboard\n'
    if fault == 'hidden_interaction':
        data += b'2026-12-17 21:00:10 Created Codex Computer Use interaction\n'
    if fault == 'hidden_wake':
        data += b'2026-12-17 21:00:10 Display is turned on\n'
    path = add_raw_power_log(acquisition, data)
    if fault == 'changed_hash':
        path.write_bytes(data + b'changed')
    if fault == 'foreign_path':
        acquisition[3]['power_log_raw']['path'] = str(path.parent / 'foreign')
    with pytest.raises(ValueError, match='power.log|power log'):
        check_receipt(acquisition)
