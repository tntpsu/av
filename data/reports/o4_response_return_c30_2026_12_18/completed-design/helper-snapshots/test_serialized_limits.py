from pathlib import Path
import pytest
from serialized_limits import read_limits


def fixture(tmp_path):
    script=tmp_path/'Assets/Scripts/CarController.cs.meta';script.parent.mkdir(parents=True)
    script.write_text('guid: '+'a'*32+'\n')
    prefab=tmp_path/'Assets/Prefabs/CarPrefab.prefab';prefab.parent.mkdir(parents=True)
    prefab.write_text('--- !u!114 &1\nMonoBehaviour:\n  m_Script: {fileID: 11500000, guid: '+'a'*32+', type: 3}\n  maxSpeed: 10\n')
    Path(str(prefab)+'.meta').write_text('guid: '+'b'*32+'\n')
    settings=tmp_path/'ProjectSettings/EditorBuildSettings.asset';settings.parent.mkdir()
    settings.write_text('  - enabled: 1\n    path: Assets/Scenes/Main.unity\n')
    scene=tmp_path/'Assets/Scenes/Main.unity';scene.parent.mkdir()
    scene.write_text('  m_SourcePrefab: {fileID: 100100000, guid: '+'b'*32+', type: 3}\n')
    return script,prefab,settings,scene


@pytest.mark.parametrize('fault',[None,'missing','duplicate','script','prefab','override','second_scene','direct_controller','nonfinite'])
def test_registration_reads_the_serialized_limit_and_refuses_ambiguous_sources(tmp_path,fault):
    script,prefab,settings,scene=fixture(tmp_path)
    if fault=='missing':prefab.write_text(prefab.read_text().replace('  maxSpeed: 10\n',''))
    elif fault=='duplicate':prefab.write_text(prefab.read_text()+'  maxSpeed: 13\n')
    elif fault=='script':script.write_text('guid: '+'c'*32+'\n')
    elif fault=='prefab':scene.write_text(scene.read_text().replace('b'*32,'c'*32))
    elif fault=='override':scene.write_text(scene.read_text()+'  propertyPath: maxSpeed\n')
    elif fault=='second_scene':settings.write_text(settings.read_text()+'  - enabled: 1\n    path: Assets/Scenes/Other.unity\n')
    elif fault=='direct_controller':scene.write_text(scene.read_text()+' guid: '+'a'*32+'\n')
    elif fault=='nonfinite':prefab.write_text(prefab.read_text().replace('maxSpeed: 10','maxSpeed: 1e100'))
    if fault:
        with pytest.raises((ValueError,OverflowError)):read_limits(tmp_path)
    else:
        result=read_limits(tmp_path)
        assert result['maximum_own_speed_mps']==10. and not result['class_default_used']


def test_actual_candidate_asset_limit_is_bound_to_the_frozen_scene():
    project=(Path(__file__).parent/'repo').resolve()/'unity/AVSimulation'
    result=read_limits(project)
    assert result['maximum_own_speed_mps']==10. and result['enabled_scene'].endswith('OvalTrackScene.unity')
