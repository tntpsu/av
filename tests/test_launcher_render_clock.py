"""The real launcher parses native clock mode before starting any process."""
from pathlib import Path
import subprocess
import pytest

LAUNCHER=Path(__file__).resolve().parents[1]/'start_av_stack.sh'


@pytest.mark.parametrize('args',[
    ['--render-clock'],['--render-clock','fast'],
    ['--render-clock','display','--render-clock','software'],
    ['--render-clock=display'],
])
def test_invalid_native_clock_request_exits_before_bridge_or_build(args):
    result=subprocess.run(['bash',str(LAUNCHER),*args],capture_output=True,text=True,timeout=10)
    assert result.returncode==2 and 'Exactly one --render-clock' in result.stderr
    assert 'Starting bridge' not in result.stdout and 'Building Unity' not in result.stdout


@pytest.mark.parametrize('mode',['software','display'])
def test_valid_clock_is_consumed_by_launcher_before_existing_disk_guard(mode):
    result=subprocess.run(['bash',str(LAUNCHER),'--render-clock',mode,'--min-free-gb','999999999'],
        capture_output=True,text=True,timeout=10)
    assert result.returncode==3 and 'Refusing to launch' in result.stdout
    assert 'render-clock' not in result.stderr


def test_native_option_is_forwarded_without_entering_controller_arguments(tmp_path):
    # Execute the actual launcher's parsing/native-argument construction with
    # only external startup operations stubbed. No bridge, Unity or controller.
    script=LAUNCHER.read_text()
    begin=script.index('# Parse command line arguments')
    # The production native-argument block has a stable explicit boundary.
    block=script[script.index('# Unity player CLI args'):script.index('# Launch Unity if requested')]
    # Parse through the actual shell case block, ending immediately after its loop.
    parser=script[begin:script.index('\ndone',begin)+len('\ndone')]
    harness=tmp_path/'native-args.sh'
    harness.write_text('UNITY_RENDER_CLOCK=""\nSCRIPT_DIR=/source\n'+parser+'\n'+block+
        '\nprintf "native:%s\\n" "${UNITY_PLAYER_ARGS[@]}"\nprintf "controller:%s\\n" "${PASSTHROUGH_ARGS[@]}"\n')
    result=subprocess.run(['bash',str(harness),'--render-clock','display','--duration','350'],
        capture_output=True,text=True,timeout=10)
    assert result.returncode==0,result.stderr
    assert result.stdout.splitlines()==['native:--render-clock','native:display','controller:--duration','controller:350']
