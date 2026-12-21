"""Guard tests; no simulator, display changes or external writes."""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import ssd_native_capture_lensfix as capture


class CaptureStorageContract(unittest.TestCase):
    def test_complete_output_reserved_before_launch_but_internal_os_floor_stays_independent(self):
        capture.require_space(dict(internal_free=capture.FLOOR,external_free=capture.FLOOR+600),600)
        with self.assertRaises(OSError):
            capture.require_space(dict(internal_free=capture.FLOOR,external_free=capture.FLOOR+599),600)
        with self.assertRaises(OSError):
            capture.require_space(dict(internal_free=capture.FLOOR-1,external_free=10*capture.FLOOR),0)

    def test_missing_volume_cannot_fall_back_to_internal_mount_directory(self):
        with patch.object(Path,'is_mount',return_value=False):
            with self.assertRaisesRegex(OSError,'not mounted'):
                capture.storage_snapshot(Path('/Volumes/KINGSTON/AV/captures/never-created'))

    def test_wrong_volume_uuid_is_rejected_before_any_creation(self):
        import plistlib
        with patch.object(Path,'is_mount',return_value=True),patch.object(
                capture.subprocess,'check_output',return_value=plistlib.dumps(
                    dict(VolumeUUID='wrong',WritableVolume=True))):
            with self.assertRaisesRegex(OSError,'identity'):
                capture.storage_snapshot(Path('/Volumes/KINGSTON/AV/captures/never-created'))

    def test_os_metadata_never_counts_as_a_second_recording(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)
            for name in ('recording_20261213_000000.h5','._recording_20261213_000000.h5','other.h5'):
                (p/name).write_bytes(b'guard fixture')
            self.assertEqual([x.name for x in capture.recording_payloads(p)],['recording_20261213_000000.h5'])

    def test_active_remote_connection_is_not_confused_with_old_user_activity(self):
        self.assertTrue(capture.active_remote_connection('pid 123: PreventSystemSleep named: "Jump Desktop Connect Remote Connection"'))
        self.assertFalse(capture.active_remote_connection('pid 123: UserIsActive named: "Jump Desktop Connect Remote Connection"'))


class ProducerPathContract(unittest.TestCase):
    def test_new_capture_helper_changes_only_the_private_player_allowlist(self):
        root=Path(__file__).resolve().parent
        old=(root/'ssd_native_capture_original_c24_lensfix.py').read_text()
        expected=old.replace("D/'artifacts/private-player-lensfix/AVSimulation.app'", "D/'artifacts/private-player/AVSimulation.app'")
        self.assertNotEqual(old,expected)
        expected=expected.replace("    if cell['regime']=='asleep':\n        subprocess.run", "    for key in ('AV_RESPONSE_DEPARTURE_EXPERIMENT','AV_RESPONSE_DEPARTURE_EXPERIMENT_SHA256'):\n        env.pop(key,None)\n    if cell['experiment_kind']=='departure':\n        env.update(AV_RESPONSE_DEPARTURE_EXPERIMENT=cell['experiment_path'],AV_RESPONSE_DEPARTURE_EXPERIMENT_SHA256=cell['experiment_sha256'])\n    if cell['regime']=='asleep':\n        subprocess.run")
        self.assertEqual(expected,(root/'ssd_native_capture_lensfix.py').read_text())

if __name__=='__main__':
    unittest.main(verbosity=2)
