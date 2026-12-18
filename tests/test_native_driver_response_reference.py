"""Portable comparison against the independently exported compiled native law."""
import csv
from pathlib import Path
import struct
import pytest
from behavior.driver_response_model import DriverResponse,ResponseBounds,ResponseMode


def bits(v):return struct.unpack('i',struct.pack('f',v))[0]
ROWS=list(csv.DictReader((Path(__file__).parent/'fixtures/native_driver_response_reference.csv').open()))


@pytest.mark.parametrize('case_id',range(32))
def test_complete_native_law_reference_case(case_id):
    rows=[r for r in ROWS if int(r['case_id'])==case_id]
    assert len(rows)==101
    first=rows[0];mode=ResponseMode(int(first['mode']));dt=float(first['dt'])
    gap0=float(first['gap0']);cancel=float(first['cancel_at'])
    base=struct.unpack('f',struct.pack('i',int(first['base_bits'])))[0]
    state=DriverResponse(mode,ResponseBounds(1.5,.75,1.,2.,75.));old=-1
    for row in rows:
        step=int(row['step'])
        for i in range(old+1,step+1):
            t=i*dt;indicated=cancel<0 or t<cancel or t>=8
            gap=gap0 if t<4 else -gap0
            state.observe(indicated,2 if indicated else -1,2,True,gap)
            speed=state.step(base,dt)
        assert bits(speed)==int(row['desired_bits'])
        assert state.phase==int(row['phase']) and state.role==int(row['role'])
        assert abs(state.age_s-float(row['age_s']))<=1e-12
        assert abs(state.offset_mps-float(row['offset_mps']))<=1e-12
        assert abs(state.offset_rate_mps2-float(row['rate_mps2']))<=1e-12
        old=step
