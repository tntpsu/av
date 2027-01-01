"""Exact local service contract for responsive, source-bound AV acquisition."""
from pathlib import Path
import os,plistlib,re,subprocess


def build_agent(source_root,campaign_path,campaign_sha256,output_root,label):
    root=Path(source_root);campaign=Path(campaign_path);out=Path(output_root)
    if (not all(p.is_absolute() for p in (root,campaign,out))
            or not re.fullmatch(r'com\.philtullai\.av-[a-z0-9-]{3,100}',label)
            or not re.fullmatch(r'[a-f0-9]{64}',campaign_sha256)):
        raise ValueError('Absolute source/campaign/log paths, unique service label and exact campaign SHA required')
    return dict(Label=label,ProgramArguments=['/usr/bin/caffeinate','-i',str(root/'venv/bin/python'),
        '-m','tools.response_overnight','run','--campaign',str(campaign),'--campaign-sha256',campaign_sha256],
        WorkingDirectory=str(root),ProcessType='Interactive',RunAtLoad=True,KeepAlive=False,ExitTimeOut=60,
        StandardOutPath=str(out/'stdout.log'),StandardErrorPath=str(out/'stderr.log'),
        EnvironmentVariables=dict(PATH='/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin',PYTHONDONTWRITEBYTECODE='1',
            PYTHONUNBUFFERED='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',AV_REQUIRE_ACTOR_KERNEL='1'))


def verify_agent(campaign,campaign_path,campaign_sha256):
    contract=campaign.get('launch_service',{})
    if set(contract)!={'label','plist_path','output_root'}:raise ValueError('Explicit responsive local launch service required')
    expected=build_agent(campaign['source_root'],str(Path(campaign_path).resolve()),campaign_sha256,
        contract['output_root'],contract['label'])
    path=Path(contract['plist_path']);required=Path.home()/'Library/LaunchAgents'/(contract['label']+'.plist')
    if path!=required or path.is_symlink() or plistlib.loads(path.read_bytes())!=expected:
        raise ValueError('Actual installed launch service differs from the frozen responsive contract')
    state=subprocess.check_output(['/bin/launchctl','print','gui/'+str(os.getuid())+'/'+contract['label']],text=True)
    pid=re.search(r'^\s*pid = (\d+)$',state,re.M)
    if (pid is None or int(pid.group(1))!=os.getpid()
            or not re.search(r'^\s*spawn type = interactive \(\d+\)$',state,re.M)):
        raise ValueError('The current worker is not the actual Interactive launchd service')
    return dict(status='VERIFIED_INTERACTIVE_SERVICE',pid=os.getpid(),label=contract['label'])
