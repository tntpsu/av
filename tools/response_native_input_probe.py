"""Run an isolated, non-driving native parser/mechanism preflight."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,math,os,shutil,signal,subprocess,time
import yaml

ROOT=Path(__file__).resolve().parents[1]
UNITY=Path('/Applications/Unity/Hub/Editor/6000.4.1f1/Unity.app/Contents/MacOS/Unity')

def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def ref(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def verify_probe(world_manifest,report):
    if (world_manifest.get('status')!='WORLD_ASSETS_ONLY' or world_manifest.get('case_count')!=48
            or len(world_manifest.get('worlds',{}))!=24):
        raise ValueError('Complete 48-case, 24-world prospective roster required')
    if (report.get('schema')!='native_independent_input_probe_v1'
            or report.get('status')!='NATIVE_PARSE_AND_MECHANISM_POTENTIAL_ONLY'
            or report.get('play_mode') is not False or report.get('drive_started') is not False
            or report.get('actual_driving_or_camera_feasibility_proven') is not False
            or report.get('qualification_issued') is not False):
        raise ValueError('Original non-driving native parse/mechanism result required')
    rows=report.get('worlds',[])
    if len(rows)!=len(world_manifest['worlds']) or len({r['scene_key'] for r in rows})!=len(rows):
        raise ValueError('Every unique authored native world must be parsed')
    checked=[]
    for key,value in world_manifest['worlds'].items():
        row=next(r for r in rows if r['scene_key']==key);assets=value['assets']
        if row['track']!=assets['track'] or sha(row['track'])!=assets['track_sha256']:
            raise ValueError('Native probe world bytes differ from prospective input')
        world=yaml.safe_load(Path(row['track']).read_bytes());cfg=row['parsed_config']
        fields={'loop':False,'lanes':3,'egoLane':1,'laneChangePermitted':True,
                'startDistance':world['start_distance'],'speedLimit':world['speed_limit']}
        if any(cfg.get(k)!=v for k,v in fields.items()) or cfg['leadVehicle']['enabled']:
            raise ValueError('Actual native root/ego/permission fields differ')
        actors=cfg.get('trafficActors',[])
        if len(actors)!=24:raise ValueError('All24 original native actors must parse')
        for actual,expected in zip(actors,world['traffic_actors']):
            required=dict(enabled=True,reaction='idm',travelDirection='same',speedProfileType='constant',
                speedMps=9.,laneIndex=expected['lane'],startDistanceM=expected['start_distance_m'],
                gapResponseMode=expected['gap_response_mode'],gapResponseDeltaSpeedMps=1.5,
                gapResponseDelayS=.75,gapResponseRateMps2=1.,gapResponseJerkMps3=2.,gapResponseRangeM=75.,
                idmMaxAccelMps2=expected['idm_max_accel_mps2'],idmTimeHeadwayS=1.5,idmMinGapM=2.,
                idmComfortableDecelMps2=3.)
            if any(actual.get(k)!=v for k,v in required.items()):
                raise ValueError('Actual native actor identity/preference/response/IDM parse differs')
        if len(cfg['segments'])!=len(world['segments']):
            raise ValueError('Every authored native segment must parse')
        for actual,expected in zip(cfg['segments'],world['segments']):
            if (actual['type']!='straight' or actual['length']!=expected['length'] or actual['grade']!=0
                    or actual['speedLimit']!=expected.get('speed_limit',world['speed_limit'])):
                raise ValueError('Actual native segment length/grade/speed limit differs')
        length=sum(s['length'] for s in world['segments'])
        # TrackBuilder accumulates Vector3/float samples. Check its built extent
        # within half the pinned 1m projection grid, rather than requiring a
        # double-precision sum from a single-precision sampled path.
        if (cfg.get('sampleSpacing')!=1. or not math.isfinite(row['native_path_length_m'])
                or abs(row['native_path_length_m']-length)>.5 or row['native_path_points']!=int(length)+1):
            raise ValueError('Actual built native path omits authored root')
        if [s['station_m'] for s in row['speed_limit_samples']]!=[1000.,2098.,2102.,3000.]:
            raise ValueError('Complete ordered native road-limit samples required')
        for sample in row['speed_limit_samples']:
            station=sample['station_m'];cursor=0.;expected_limit=world['speed_limit']
            for segment in world['segments']:
                expected_limit=segment.get('speed_limit',world['speed_limit'])
                if station<cursor+segment['length']:break
                cursor+=segment['length']
            if not math.isfinite(sample['speed_limit_mps']) or abs(sample['speed_limit_mps']-expected_limit)>1e-5:
                raise ValueError('Actual native sampled road limit differs')
        checked.append(key)
    responses=report.get('responses',[])
    if len(responses)!=6 or {(r['mode'],r['initial_role']) for r in responses}!={(m,r) for m in ('open','hold','close') for r in (-1,1)}:
        raise ValueError('All six original native mode/role mechanisms required')
    for row in responses:
        if (row['observed_initial_role']!=row['initial_role']
                or not all(math.isfinite(row[k]) for k in ('maximum_absolute_offset_mps','speed_change_8s','final_offset_mps'))
                or not 0<=row['maximum_absolute_offset_mps']<=1.5+1e-8):
            raise ValueError('Actual native response role/bounds differ')
        required={1,3} if row['mode']=='hold' else {1,2,3,4}
        sign=row['initial_role']*(1 if row['mode']=='open' else -1)
        if (not required<=set(row['phases']) or row['final_phase']!=0 or abs(row['final_offset_mps'])>1e-8
                or (abs(row['speed_change_8s'])>.1 if row['mode']=='hold' else sign*row['speed_change_8s']<.25)):
            raise ValueError('Original native physical response/cancellation potential not exercised')
    return dict(status='NATIVE_INPUT_AND_MECHANISM_PREFLIGHT_PASS',worlds_checked=len(checked),
                native_mechanisms_checked=6,drive_started=False,qualification_issued=False)


def run(world_manifest,native_directory,output):
    from tools.response_native_capture import exclusive_host,stop_owned,group_alive
    exclusive_host();manifest=json.loads(Path(world_manifest).read_bytes())
    if manifest.get('status')!='WORLD_ASSETS_ONLY' or manifest.get('case_count')!=48 or len(manifest['worlds'])!=24:
        raise ValueError('Complete prospective independent world assets required')
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    player=json.loads((Path(native_directory)/'private-player-receipt.json').read_bytes())
    project=out/'project'
    originals=player['native_inputs']
    for relative,expected in originals.items():
        source=ROOT/relative
        if sha(source)!=expected:raise ValueError('Original native input changed: '+relative)
        target=project/Path(relative).relative_to('unity/AVSimulation')
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    script=ROOT/'tools/ResponseIndependentInputProbe.cs'
    target=project/'Assets/Editor/ResponseIndependentInputProbe.cs';target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(script,target)
    probe=json.loads((Path(native_directory)/'native-operating-probe.json').read_bytes())
    roster=dict(physics_step_s=probe['physics_step_s'],worlds=[dict(scene_key=k,track=v['assets']['track'],
        limit_sample_stations_m=[1000.,2098.,2102.,3000.]) for k,v in manifest['worlds'].items()])
    write(out/'probe-roster.json',roster)
    report_path=out/'native-result.json'
    command=[str(UNITY),'-batchmode','-nographics','-projectPath',str(project),
        '-executeMethod','ResponseIndependentInputProbe.Run','-probeRoster',str(out/'probe-roster.json'),
        '-probeOutput',str(report_path),'-logFile',str(out/'unity.log')]
    started=datetime.now(timezone.utc).isoformat()
    with (out/'launcher.log').open('xb') as stream:
        process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:code=process.wait(timeout=900.)
        except BaseException:
            stop_owned(process);raise
        finally:
            if process.poll() is not None and group_alive(process):stop_owned(process)
    write(out/'process.json',dict(command=command,pid=process.pid,exit_code=code,started_at=started,
        finished_at=datetime.now(timezone.utc).isoformat(),drive_started=False))
    if code!=0:raise RuntimeError('Native input probe failed; original output retained')
    for relative,expected in originals.items():
        copied=project/Path(relative).relative_to('unity/AVSimulation')
        if sha(ROOT/relative)!=expected or sha(copied)!=expected:
            raise ValueError('Native probe changed a tested runtime/build source')
    result=verify_probe(manifest,json.loads(report_path.read_bytes()))
    result.update(schema='source_bound_native_independent_input_preflight_v1',world_manifest=ref(world_manifest),
        probe_source=ref(script),helper_source=ref(__file__),original_native_inputs=originals,
        original_native_tree=player['native_tree'],process=ref(out/'process.json'),native_report=ref(report_path),
        camera_or_whole_drive_feasibility_proven=False,acquisition_frozen=False)
    write(out/'preflight.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('world_manifest','native_directory','output'):parser.add_argument('--'+key.replace('_','-'),required=True)
    args=parser.parse_args();r=run(args.world_manifest,args.native_directory,args.output)
    print(json.dumps({k:r[k] for k in ('status','worlds_checked','native_mechanisms_checked','drive_started','qualification_issued')}))
if __name__=='__main__':main()
