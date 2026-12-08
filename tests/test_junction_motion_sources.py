import json
from pathlib import Path
import pytest
from tools.junction_motion_sources import verify_capture,sha


@pytest.fixture
def bundle(tmp_path):
    for name in ['recording','track','surface','native.cs','motion.py']:(tmp_path/name).write_text(name)
    def pin(name):return dict(path=str(tmp_path/name),sha256=sha(tmp_path/name))
    (tmp_path/'native.json').write_text(json.dumps(dict(schema_version='junction_mounted_sources_v1',files=[pin('native.cs')])))
    (tmp_path/'closure.json').write_text(json.dumps(dict(files=[pin('motion.py')])))
    (tmp_path/'player.log').write_text('JUNCTION_SHADOW_INSTALLED physicsTime=0.02 surfaceSha='+sha(tmp_path/'surface')+' source=mainline_collider_pilot branchControl=false')
    receipt=dict(schema_version='junction_motion_capture_v1',purpose='moving_junction_shadow_only',controller_feedback_enabled=False,
        **{k:pin(k) for k in ['recording','track','surface']},native_sources=pin('native.json'),source_closure=pin('closure.json'),player_log=pin('player.log'),physical_display_wakes=[])
    (tmp_path/'receipt.json').write_text(json.dumps(receipt));return tmp_path,receipt


def verify(bundle):
    root,_=bundle
    return verify_capture(root/'receipt.json',root/'recording',root/'track',root/'surface')


def test_exact_capture_source_closure_and_native_installation_are_verified(bundle):
    assert verify(bundle)['verified_installation_time_s']==.02


@pytest.mark.parametrize('file',['recording','native.cs','motion.py','player.log'])
def test_changed_capture_or_producer_cannot_be_replayed_as_qualified(bundle,file):
    root,_=bundle;(root/file).write_text('changed')
    with pytest.raises(ValueError):verify(bundle)


def test_wrong_authority_scope_cannot_self_certify_a_capture(bundle):
    root,r=bundle;r['controller_feedback_enabled']=True;(root/'receipt.json').write_text(json.dumps(r))
    with pytest.raises(ValueError):verify(bundle)


def test_missing_native_installation_and_physical_display_wake_are_rejected(bundle):
    root,r=bundle;(root/'player.log').write_text('no source-bound installation');r['player_log']['sha256']=sha(root/'player.log')
    (root/'receipt.json').write_text(json.dumps(r))
    with pytest.raises(ValueError,match='unproven'):verify(bundle)
    (root/'player.log').write_text('JUNCTION_SHADOW_INSTALLED physicsTime=0 surfaceSha='+sha(root/'surface')+' source=mainline_collider_pilot branchControl=false')
    r['player_log']['sha256']=sha(root/'player.log');r['physical_display_wakes']=['awake during capture'];(root/'receipt.json').write_text(json.dumps(r))
    with pytest.raises(ValueError,match='Display woke'):verify(bundle)
