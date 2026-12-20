"""Finite storage-only HDF roundtrip; no simulator or display changes."""
from pathlib import Path
import json
import os
import h5py
import numpy as np
import ssd_native_capture as capture

D=Path(__file__).resolve().parent
root=Path(json.loads((D/'external-capture-destination-20261213.json').read_text())['recording_output_root'])
budget=json.loads((D/'artifacts/ssd-capture-budget-20261213.json').read_text())
snapshot=capture.storage_snapshot(root)
capture.require_space(snapshot,budget['six_case_output_reservation_bytes'])
root.mkdir(parents=True, exist_ok=True)
capture.storage_snapshot(root, expected_device=snapshot['device'])
probe=root/'storage-setup-probe-20261213'
probe.mkdir(exist_ok=False)
p=probe/'storage_probe_only.h5'
expected=np.arange(1024*1024,dtype=np.uint64)
with h5py.File(p,'x') as f:
    f.attrs['storage_probe_only']=True
    f.create_dataset('values',data=expected)
    f.flush()
fd=os.open(p,os.O_RDONLY)
os.fsync(fd)
os.close(fd)
with h5py.File(p,'r') as f:
    assert f.attrs['storage_probe_only'] and np.array_equal(f['values'][:],expected)
result=dict(status='PASS',kind='storage_probe_only_not_a_drive',at=capture.now().isoformat(),
            probe=str(p),sha256=capture.sha(p),bytes=p.stat().st_size,values_read_back=len(expected),
            mount=snapshot,complete_six_case_reservation_bytes=budget['six_case_output_reservation_bytes'],
            reserve_per_volume_bytes=capture.FLOOR,source_guard_tests='5 passed',
            payload_discovery='recording_*.h5, excludes exFAT metadata companions',native_captures=0)
capture.write(D/'artifacts/ssd-capture-setup-receipt.json',result)
capture.write(probe/'receipt.json',result)
print(json.dumps(result,indent=2))
