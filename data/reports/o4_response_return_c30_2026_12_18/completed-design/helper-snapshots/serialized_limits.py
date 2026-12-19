"""Read the instantiated vehicle limit, refusing unhandled scene overrides."""
from pathlib import Path
import hashlib,json,math,re,struct


def read_limits(project):
    project=Path(project)
    script=project/'Assets/Scripts/CarController.cs.meta'
    prefab=project/'Assets/Prefabs/CarPrefab.prefab'
    meta=Path(str(prefab)+'.meta')
    settings=project/'ProjectSettings/EditorBuildSettings.asset'
    def guid(path):
        matches=re.findall(r'^guid: ([0-9a-f]{32})$',path.read_text(),re.M)
        if len(matches)!=1:raise ValueError('Exact asset GUID required')
        return matches[0]
    controller_guid=guid(script);prefab_guid=guid(meta)
    blocks=[b for b in prefab.read_text().split('--- ') if re.search(r'm_Script: \{fileID: 11500000, guid: '+controller_guid+r', type: 3\}',b)]
    if len(blocks)!=1:raise ValueError('One explicit serialized vehicle controller required')
    values=re.findall(r'^  maxSpeed: ([0-9.eE+-]+)$',blocks[0],re.M)
    if len(values)!=1:raise ValueError('Serialized vehicle limit required, not class default')
    value=struct.unpack('!f',struct.pack('!f',float(values[0])))[0]
    if not math.isfinite(value) or value<=0:raise ValueError('Finite positive native vehicle limit required')
    scenes=re.findall(r'^  - enabled: 1\n    path: ([^\n]+)$',settings.read_text(),re.M)
    if len(scenes)!=1:raise ValueError('One explicitly audited enabled scene required')
    scene=project/scenes[0];text=scene.read_text()
    if text.count('m_SourcePrefab: {fileID: 100100000, guid: '+prefab_guid+', type: 3}')!=1:
        raise ValueError('Enabled scene must instantiate the registered vehicle prefab once')
    if re.search(r'propertyPath: maxSpeed\b',text) or controller_guid in text:
        raise ValueError('Scene vehicle-controller overrides require an explicit audit')
    files=[script,prefab,meta,settings,scene]
    return dict(schema='serialized_vehicle_limit_v1',maximum_own_speed_mps=value,
        controller_guid=controller_guid,prefab_guid=prefab_guid,enabled_scene=str(scene),
        files=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],
        class_default_used=False,scene_override_present=False,plant_changed=False)


def read_runtime_limits(project,receipt_path):
    """Bind exact API values to the same engine and serialized source assets.

    This is an Editor operating-value probe, not motion or model qualification.
    The independent player startup still checks its actual values exactly.
    """
    project=Path(project);result=read_limits(project)
    receipt_path=Path(receipt_path);raw=receipt_path.read_bytes();p=json.loads(raw)
    keys={'schema','engine_version','car_name','maximum_own_speed_mps','physics_step_s','source_is_editor',
        'play_mode','drive_started','corrected_input_native_parse_pass','files'}
    if (type(p) is not dict or set(p)!=keys or p['schema']!='unity_departure_operating_parameters_v1'
        or p['source_is_editor'] is not True or p['play_mode'] is not False or p['drive_started'] is not False
        or p['corrected_input_native_parse_pass'] is not True or p['car_name']!='Car'):
        raise ValueError('Explicit non-driving native operating-value receipt required')
    version=re.findall(r'^m_EditorVersion: (.+)$',(project/'ProjectSettings/ProjectVersion.txt').read_text(),re.M)
    if len(version)!=1 or p['engine_version']!=version[0]:raise ValueError('Native engine version differs')
    expected={'Assets/Scripts/CarController.cs','Assets/Scripts/CarController.cs.meta',
        'Assets/Prefabs/CarPrefab.prefab','Assets/Prefabs/CarPrefab.prefab.meta','Assets/Scenes/OvalTrackScene.unity',
        'ProjectSettings/TimeManager.asset','ProjectSettings/EditorBuildSettings.asset','ProjectSettings/ProjectVersion.txt'}
    if (type(p['files']) is not list or len(p['files'])!=len(expected)
        or any(type(e) is not dict or set(e)!={'relative_path','sha256'} for e in p['files'])
        or {e['relative_path'] for e in p['files']}!=expected):
        raise ValueError('Complete unique native operating sources required')
    for e in p['files']:
        if hashlib.sha256((project/e['relative_path']).read_bytes()).hexdigest()!=e['sha256']:
            raise ValueError('Native operating-value source changed')
    if (type(p['maximum_own_speed_mps']) not in (int,float) or p['maximum_own_speed_mps']!=result['maximum_own_speed_mps']
        or type(p['physics_step_s']) not in (int,float) or not math.isfinite(p['physics_step_s']) or not 0<p['physics_step_s']<=.2):
        raise ValueError('Finite exact source-derived native operating values required')
    result.update(schema='source_bound_native_operating_limits_v1',physics_step_s=p['physics_step_s'],
        engine_version=p['engine_version'],native_probe_sha256=hashlib.sha256(raw).hexdigest(),
        native_probe_source='Editor native API on identical source assets; not a driving observation',
        native_probe_inputs=p['files'],native_parse_pass=True,qualifying_motion=False)
    return result
