"""An imported native extension and its build inputs must be source-bound."""
import json,types
import pytest
import causal_grader_v2 as g

@pytest.fixture
def inputs(tmp_path,monkeypatch):
    root=tmp_path/'repo';root.mkdir()
    py=root/'production.py';py.write_text('RULE=3\n')
    binary=root/'_actor_motion_native.cpython-314-darwin.so';binary.write_bytes(b'exact frozen native extension')
    source=root/'_actor_motion_native.c';source.write_text('/* frozen scalar implementation */\n')
    build=root/'actor_motion_build.json';build.write_text('{"flags":"strict"}\n')
    helper=tmp_path/'helper.py';helper.write_text('# evaluator\n')
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(baseline_head='head',source_sha256={str(p):g.sha(p) for p in [py,binary,source,build]})))
    monkeypatch.setattr(g.subprocess,'check_output',lambda *a,**kw:'head\n')
    module=types.ModuleType('compiled_identity_witness');module.__file__=str(binary);monkeypatch.setitem(g.sys.modules,module.__name__,module)
    return dict(plan_path=plan,expected_plan_sha256=g.sha(plan),repo=root,helper_path=helper,helper_sha256=g.sha(helper)),binary,source,build

def test_frozen_imported_extension_is_accepted_and_retains_distinct_identity(inputs):
    args,binary,source,build=inputs;r=g.verify_evaluation_sources(**args)
    assert r['production_extension_source_sha256']=={str(binary):g.sha(binary)}
    assert r['native_build_input_sha256']=={str(source):g.sha(source),str(build):g.sha(build)}

@pytest.mark.parametrize('fault',['binary','source','build','unregistered_extension'])
def test_missing_or_modified_native_dependency_cannot_pass(inputs,monkeypatch,fault):
    args,binary,source,build=inputs
    if fault=='unregistered_extension':
        plan=json.loads(args['plan_path'].read_text());plan['source_sha256'].pop(str(binary));args['plan_path'].write_text(json.dumps(plan));args['expected_plan_sha256']=g.sha(args['plan_path'])
    else:dict(binary=binary,source=source,build=build)[fault].write_bytes(b'changed after freeze')
    with pytest.raises(ValueError):g.verify_evaluation_sources(**args)
