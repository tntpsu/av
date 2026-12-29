"""Heading suppression grades only a proven active writer; unknown evidence stays legacy."""
from pathlib import Path
import h5py
import numpy as np
import pytest
from tools import drive_summary_core as core
from tools.debug_visualizer.backend import scoring_frames as sf
from tools.debug_visualizer.backend.invariant_lint import check_signal_integrity_heading_source
from tests.conftest import make_nominal_recording

N=80
def inputs():
    return [np.ones(N),np.ones(N),np.ones(N),np.ones(N),np.ones(N),np.full(N,.04),np.zeros(N)]

def test_complete_direct_heading_ignores_only_the_unused_pp_flag():
    args=inputs()
    flag,source=core.resolve_heading_suppression_flag(*args,n=N)
    assert source=='active_writer' and np.count_nonzero(flag)==0
    assert all(np.array_equal(x,y) for x,y in zip(args,inputs()))
    legacy,source=core.resolve_heading_suppression_flag(*args,n=N,mode='trajectory_heading_gate')
    assert source=='trajectory_heading_gate' and np.array_equal(legacy,args[0])

@pytest.mark.parametrize('column',range(1,7))
@pytest.mark.parametrize('fault',['missing','short','wrong','matrix'])
def test_unproven_sources_keep_original_gates_and_population(column,fault):
    args=inputs()
    if fault=='missing':args[column]=None
    elif fault=='short':args[column]=args[column][:N//2]
    elif fault=='matrix':args[column]=args[column].reshape(8,10)
    else:args[column][:]=np.nan if column==5 else (.5 if column!=6 else 1.)
    flag,_=core.resolve_heading_suppression_flag(*args,n=N)
    assert len(flag)==N
    assert np.array_equal(flag,np.ones(N))

@pytest.mark.parametrize('regime',[-1.,0.,2.])
def test_other_writers_keep_their_original_heading_gate(regime):
    args=inputs();args[2][:]=regime
    flag,_=core.resolve_heading_suppression_flag(*args)
    assert np.array_equal(flag,args[0])

def test_mixed_population_keeps_pp_blend_and_fallback_rows():
    args=inputs()
    args[1][0]=0.;args[3][1]=.999999;args[6][2]=1.;args[4][3]=0.
    flag,_=core.resolve_heading_suppression_flag(*args)
    assert flag[:4].tolist()==[1.]*4 and np.count_nonzero(flag[4:])==0

def test_absent_gate_is_not_invented():
    args=inputs();args[0]=None
    assert core.resolve_heading_suppression_flag(*args)==(None,'absent')

FIELDS=['trajectory/diag_heading_zero_gate_active','control/pp_pipeline_bypass_active',
        'control/regime','control/regime_blend_weight','control/mpc_state_feedback_active',
        'control/mpc_gt_heading_error_rad','control/mpc_fallback_active']

def test_viewer_and_lint_follow_the_same_proven_writer_source(tmp_path):
    p=tmp_path/'heading.h5'
    with h5py.File(p,'w') as f:
        for key,value in zip(FIELDS,inputs()):f[key]=value
        f['control/lateral_error']=np.zeros(N);f['vehicle/unity_time']=np.arange(N)*.05
    with h5py.File(p) as f:
        flag,source=sf.heading_suppression_flag(f,N);r=sf.resolve(f,N)
        assert source=='active_writer' and np.array_equal(flag,r['heading_gate_flag'])
        assert r['switches']['signal_integrity_heading_source']=='active_writer'
        assert sf.labels(r)['heading_suppression']==dict(source='active_writer',frames_suppressed=0)
        lint=check_signal_integrity_heading_source(f)
        assert lint['severity']=='PASS' and lint['value']['unused_pp_flags']==N

@pytest.mark.parametrize('fault',[None,'pp','transition','fallback','missing'])
def test_whole_drive_heading_threshold_and_rollback_stay_unchanged(tmp_path,monkeypatch,fault):
    p=tmp_path/'drive.h5';make_nominal_recording(p,duration_s=12.,fps=20.)
    with h5py.File(p,'a') as f:
        count=len(f['vehicle/speed'])
        values=[np.ones(count),np.ones(count),np.ones(count),np.ones(count),
                np.ones(count),np.full(count,.04),np.zeros(count)]
        if fault=='pp':values[1][:]=0.
        elif fault=='transition':values[3][:]=.5
        elif fault=='fallback':values[6][:]=1.
        for key,value in zip(FIELDS,values):
            if key in f:del f[key]
            f[key]=value
        if fault=='missing':del f[FIELDS[4]]
        key='trajectory/reference_point_curvature'
        if key in f:del f[key]
        f[key]=np.full(count,.002)
    result=core.analyze_recording_summary(p)
    d=result['layer_score_breakdown']['SignalIntegrity']['deductions'][0]
    assert d['source']=='active_writer' and d['legacy_pp_gate_rate_pct']==100.
    assert d['value']==(0. if fault is None else 25.)
    assert d['rate_pct']==(0. if fault is None else 100.)
    monkeypatch.setattr(core,'SIGNAL_INTEGRITY_HEADING_SOURCE','trajectory_heading_gate')
    legacy=core.analyze_recording_summary(p)
    assert legacy['layer_score_breakdown']['SignalIntegrity']['deductions'][0]['value']==25.


@pytest.mark.parametrize('fault',[None,'transition','fallback'])
def test_recorded_source_witness_retains_actual_pp_flags_and_correct_writer_proof(fault):
    import json
    witness=json.loads((Path(__file__).parent/'fixtures/c29_heading_source_witness.json').read_text())
    args=[np.asarray(witness['fields'][key],dtype=float) for key in FIELDS]
    assert len(args[0])==107 and np.count_nonzero(args[0]>.5)==35
    row=int(np.flatnonzero(args[0]>.5)[0])
    if fault=='transition':args[3][row]=.5
    elif fault=='fallback':args[6][row]=1.
    resolved,_=core.resolve_heading_suppression_flag(*args)
    legacy,_=core.resolve_heading_suppression_flag(*args,mode='trajectory_heading_gate')
    assert np.array_equal(legacy,args[0])
    assert np.count_nonzero(resolved>.5)==(0 if fault is None else 1)
    assert (100*np.mean(legacy>0.5)-20)*.625==pytest.approx(7.943925233644857)


def test_historical_recording_without_heading_gate_stays_explicitly_unsupported(tmp_path):
    with h5py.File(tmp_path/'historical.h5','w') as f:
        finding=check_signal_integrity_heading_source(f)
    assert finding['severity']=='SKIP'
    assert finding['id']=='signal_integrity_heading_source'
