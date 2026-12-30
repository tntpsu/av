#!/bin/bash

# AV Stack Startup Script
# Starts the Python bridge server and AV stack for testing
#
# Usage (standard):
#   ./start_av_stack.sh --duration 60 --track-yaml tracks/s_loop.yml
#     → builds player (if needed), runs it, records for 60s, shuts down
#
#   ./start_av_stack.sh --skip-unity-build-if-clean --duration 60 --track-yaml tracks/mixed_radius.yml
#     → skips build if no Unity changes, runs, records
#
# Options:
#   --duration <sec>             Run for N seconds then stop
#   --track-yaml <path>          Load track geometry from YAML
#   --skip-unity-build-if-clean  Skip Unity build when no C# changes detected
#   --config <path>              Load overlay config (e.g., config/mpc_highway.yaml)
#   --no-run-unity-player        Build only; start .app yourself
#   --force                      Auto-kill existing processes
#
# DEPRECATED (will error):
#   --launch-unity, --unity-auto-play  → use default build+run instead

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
BRIDGE_URL="http://localhost:8000"
BRIDGE_PORT=8000
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="$SCRIPT_DIR/venv"
FORCE_KILL=false
LAUNCH_UNITY=false
UNITY_AUTO_PLAY=false
KEEP_UNITY_OPEN=false
BUILD_UNITY_PLAYER=false
RUN_UNITY_PLAYER=false
UNITY_BUILD_PATH=""
UNITY_CLI_PATH=""
UNITY_RENDER_CLOCK=""
SKIP_UNITY_BUILD_IF_CLEAN=false
NO_RUN_UNITY_PLAYER=false
OPEN_BUILT_APP=false
TRACK_YAML_PATH=""
START_T=""
START_DISTANCE=""
START_RANDOM=""
ARC_RADIUS=""
TMP_TRACK_PATH=""
GT_CENTERLINE_AS_LEFT_LANE=""
GT_TRAFFIC_STATION_CONTINUOUS=""
GT_EGO_STATION_CONTINUOUS=""
SPAWN_AT_RIDE_HEIGHT="true"
TRAFFIC_VEHICLE_TYPED_VISUALS="true"
CAMERA_STRIDE=""
CAPTURE_DISPLAY_STARTUP_RECEIPT=""
MIN_FREE_GB="${AV_MIN_FREE_GB:-15}"

usage() {
    echo "Usage: ./start_av_stack.sh [options] [AV stack args]"
    echo ""
    echo "Script options:"
    echo "  --force, -f            Auto-kill existing process on port 8000"
    echo "  --launch-unity, -u     Launch Unity automatically"
    echo "  --unity-auto-play, -p  Launch Unity and auto-enter Play mode"
    echo "  --build-unity-player   Build Unity player executable (macOS)"
    echo "  --run-unity-player     Run built player via launch_unity_player (macOS, default)"
    echo "  --no-run-unity-player  Do not auto-launch built player (build + stack only)"
    echo "  --open-built-app       After build, open the .app with macOS open(1) (not exec path)"
    echo "  --unity-build-path     Output path for Unity player (default: unity/AVSimulation/mybuild.app)"
    echo "  --render-clock         Native render timing: software or display (default: software)"
    echo "  --unity-path           Path to Unity executable for CLI builds"
    echo "  --skip-unity-build-if-clean  Skip Unity build when no changes are detected"
    echo "  --keep-unity-open      Do not quit Unity when the run ends"
    echo "  --capture-display-startup-receipt PATH  Prepare sleeping displays before controller/recording startup"
    echo "  --track-yaml           Path to track YAML for Unity runtime"
    echo "  --arc-radius           Override all arc radii and use a temp track"
    echo "  --start-t              Start position (0-1) along track"
    echo "  --start-distance       Start position in meters along track"
    echo "  --start-random         Randomize start position (true/false)"
    echo "                         (a start moved from the track YAML's marks the recording as an experiment)"
    echo "  --gt-centerline-as-left-lane BOOL  Use center line as left lane"
    echo "  --gt-traffic-station-continuous BOOL  Traffic-gap station: segment projection (true) / nearest path sample (false)"
    echo "  --gt-ego-station-continuous BOOL      Ego road-frame station: segment projection (true) / nearest path sample (false)"
    echo "  --spawn-at-ride-height BOOL           Start pose: rigidbody at static ride height (true, default) / origin on the road surface (false, legacy)"
    echo "  --traffic-vehicle-typed-visuals BOOL  Draw traffic actors as typed cars (true, default) / the legacy white box (false)"
    echo "  --camera-stride N      Record 1 camera image in N (storage only; default 1 = full rate, or AV_RECORD_CAMERA_STRIDE)"
    echo "  --min-free-gb N        Refuse to launch with under N GB free on the recordings volume (default 15, or AV_MIN_FREE_GB; 0 = off)"
    echo "  --help, -h             Show this help message"
    echo ""
    echo "Start (passed through to av_stack/orchestrator.py):"
    echo "  --ego-initial-speed MPS         Start the drive at this speed instead of the track YAML's ego_initial_speed_mps (0 = standing);"
    echo "                                  a value that differs from the YAML marks the recording as an experiment"
    echo ""
    echo "Profiling (passed through to av_stack/orchestrator.py):"
    echo "  --profile-cprofile [FILE.prof]  Run under cProfile; default FILE under recording_dir"
    echo ""
    echo "AV stack args are passed through, e.g.:"
    echo "  --duration 60 --max_frames 300 --recording_dir data/recordings"
}

has_passthrough_arg() {
    local needle="$1"
    shift || true
    for arg in "$@"; do
        if [ "$arg" = "$needle" ]; then
            return 0
        fi
    done
    return 1
}

# Cleanup temp track on exit if we created one.
cleanup() {
    if [ -n "$TMP_TRACK_PATH" ] && [ -f "$TMP_TRACK_PATH" ]; then
        rm -f "$TMP_TRACK_PATH"
    fi
}

trap cleanup EXIT

# Parse command line arguments
# Keep non-script args to pass through to AV stack entrypoint
PASSTHROUGH_ARGS=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --help|-h)
            usage
            exit 0
            ;;
        --force|-f)
            FORCE_KILL=true
            shift
            ;;
        --launch-unity|-u)
            echo -e "${RED}╔══════════════════════════════════════════════════════════╗${NC}"
            echo -e "${RED}║  OBSOLETE: --launch-unity is deprecated.                ║${NC}"
            echo -e "${RED}║                                                          ║${NC}"
            echo -e "${RED}║  Use instead:                                            ║${NC}"
            echo -e "${RED}║    ./start_av_stack.sh --build-unity-player \\            ║${NC}"
            echo -e "${RED}║        --run-unity-player --duration 60 \\                ║${NC}"
            echo -e "${RED}║        --track-yaml tracks/<track>.yml                   ║${NC}"
            echo -e "${RED}║                                                          ║${NC}"
            echo -e "${RED}║  This builds the standalone player and runs it directly. ║${NC}"
            echo -e "${RED}║  No Unity Editor needed.                                 ║${NC}"
            echo -e "${RED}╚══════════════════════════════════════════════════════════╝${NC}"
            exit 1
            ;;
        --unity-auto-play|-p)
            echo -e "${RED}OBSOLETE: --unity-auto-play is deprecated. Use --build-unity-player --run-unity-player instead.${NC}"
            exit 1
            ;;
        --keep-unity-open)
            KEEP_UNITY_OPEN=true
            shift
            ;;
        --build-unity-player)
            BUILD_UNITY_PLAYER=true
            shift
            ;;
        --run-unity-player)
            RUN_UNITY_PLAYER=true
            shift
            ;;
        --no-run-unity-player)
            NO_RUN_UNITY_PLAYER=true
            shift
            ;;
        --open-built-app)
            OPEN_BUILT_APP=true
            shift
            ;;
        --unity-build-path)
            UNITY_BUILD_PATH="$2"
            shift 2
            ;;
        --render-clock)
            if [ -n "$UNITY_RENDER_CLOCK" ] || { [ "${2:-}" != "software" ] && [ "${2:-}" != "display" ]; }; then
                echo "Exactly one --render-clock software|display value is required" >&2
                exit 2
            fi
            UNITY_RENDER_CLOCK="$2"
            shift 2
            ;;
        --render-clock=*)
            echo "Exactly one --render-clock software|display value is required" >&2
            exit 2
            ;;
        --capture-display-startup-receipt)
            if [ -z "${2:-}" ] || [[ "$2" != /* ]]; then
                echo "An absolute capture display startup receipt path is required" >&2
                exit 2
            fi
            CAPTURE_DISPLAY_STARTUP_RECEIPT="$2"
            shift 2
            ;;
        --unity-path)
            UNITY_CLI_PATH="$2"
            shift 2
            ;;
        --skip-unity-build-if-clean)
            SKIP_UNITY_BUILD_IF_CLEAN=true
            shift
            ;;
        --track-yaml)
            TRACK_YAML_PATH="$2"
            shift 2
            ;;
        --arc-radius)
            ARC_RADIUS="$2"
            shift 2
            ;;
        --start-t)
            START_T="$2"
            shift 2
            ;;
        --start-distance)
            START_DISTANCE="$2"
            shift 2
            ;;
        --start-random)
            START_RANDOM="$2"
            shift 2
            ;;
        --gt-centerline-as-left-lane)
            GT_CENTERLINE_AS_LEFT_LANE="$2"
            shift 2
            ;;
        --gt-traffic-station-continuous)
            GT_TRAFFIC_STATION_CONTINUOUS="$2"
            shift 2
            ;;
        --gt-ego-station-continuous)
            GT_EGO_STATION_CONTINUOUS="$2"
            shift 2
            ;;
        --spawn-at-ride-height)
            SPAWN_AT_RIDE_HEIGHT="$2"
            shift 2
            ;;
        --traffic-vehicle-typed-visuals)
            TRAFFIC_VEHICLE_TYPED_VISUALS="$2"
            shift 2
            ;;
        --camera-stride)
            CAMERA_STRIDE="$2"
            shift 2
            ;;
        --min-free-gb)
            MIN_FREE_GB="$2"
            shift 2
            ;;
        *)
            # Pass through to av_stack.py (preserve order and values)
            PASSTHROUGH_ARGS+=("$1")
            shift
            ;;
    esac
done

# A scenario YAML names its config overlay in a `# config:` header (T-ACC-SCENARIO-OVERLAY-DROP, 2026-11-15:
# the 11-14 nightly launched G1/G2/H6 without it and G2 "failed" TTC on the base ACC block). Applied only when
# the caller passes no --config; AV_SCENARIO_CONFIG_AUTO=0 disables it.
if [ -n "$TRACK_YAML_PATH" ] && [ "${AV_SCENARIO_CONFIG_AUTO:-1}" != "0" ] \
   && ! has_passthrough_arg "--config" "${PASSTHROUGH_ARGS[@]}"; then
    _scenario_yaml="$TRACK_YAML_PATH"
    [[ "$_scenario_yaml" != /* ]] && _scenario_yaml="$SCRIPT_DIR/$_scenario_yaml"
    if [ -f "$_scenario_yaml" ]; then
        _scenario_cfg="$(sed -n 's/^# config:[[:space:]]*\([^[:space:]]*\).*/\1/p' "$_scenario_yaml" | head -1)"
        if [ -n "$_scenario_cfg" ]; then
            [[ "$_scenario_cfg" != /* ]] && _scenario_cfg="$SCRIPT_DIR/$_scenario_cfg"
            if [ ! -f "$_scenario_cfg" ]; then
                echo -e "${RED}Scenario $(basename "$_scenario_yaml") names config $_scenario_cfg, which does not exist${NC}"
                exit 1
            fi
            PASSTHROUGH_ARGS+=("--config" "$_scenario_cfg")
            echo -e "${BLUE}Scenario config:${NC} $_scenario_cfg (from the track YAML's '# config:' header)"
        fi
    fi
fi

# What a run may write is decided here, before anything starts (T-RECORDINGS-POOL-NO-SIZE-BOUND, 2026-11-25: two
# days of full-rate batch runs wrote 105 GB and took the disk to 97 %). The stack sees every frame at any stride;
# the replay tools need stride 1.
if [ -n "$CAMERA_STRIDE" ]; then
    if ! [[ "$CAMERA_STRIDE" =~ ^[1-9][0-9]*$ ]]; then
        echo -e "${RED}--camera-stride expects a whole number >= 1, got '$CAMERA_STRIDE'${NC}"
        exit 1
    fi
    export AV_RECORD_CAMERA_STRIDE="$CAMERA_STRIDE"
fi
if [ "${AV_RECORD_CAMERA_STRIDE:-1}" != "1" ]; then
    echo -e "${BLUE}Camera stride:${NC} 1 camera image in ${AV_RECORD_CAMERA_STRIDE} recorded (the replay tools need a full-rate run)"
fi
if ! [[ "$MIN_FREE_GB" =~ ^[0-9]+$ ]]; then
    echo -e "${RED}--min-free-gb expects a whole number of GB, got '$MIN_FREE_GB'${NC}"
    exit 1
fi
if [ "$MIN_FREE_GB" -gt 0 ]; then
    _rec_dir="$SCRIPT_DIR/data/recordings"
    for ((_i = 0; _i < ${#PASSTHROUGH_ARGS[@]}; _i++)); do
        if [ "${PASSTHROUGH_ARGS[$_i]}" = "--recording_dir" ]; then
            _rec_dir="${PASSTHROUGH_ARGS[$((_i + 1))]}"
        fi
    done
    while [ ! -d "$_rec_dir" ] && [ "$_rec_dir" != "/" ] && [ "$_rec_dir" != "." ]; do
        _rec_dir="$(dirname "$_rec_dir")"
    done
    _free_kb="$(df -Pk "$_rec_dir" 2>/dev/null | awk 'NR==2 {print $4}')"
    if ! [[ "$_free_kb" =~ ^[0-9]+$ ]]; then
        echo -e "${YELLOW}Free-space guard: could not read df for $_rec_dir — launching unchecked${NC}"
    elif [ $((_free_kb / 1048576)) -lt "$MIN_FREE_GB" ]; then
        echo -e "${RED}Refusing to launch: $((_free_kb / 1048576)) GB free on the recordings volume ($_rec_dir), ${MIN_FREE_GB} GB needed.${NC}"
        echo "  Preview what retention would delete: python3 tools/nightly/prune_recordings.py"
        echo "  Launch anyway: --min-free-gb 0"
        exit 3
    fi
fi

# Default: always build + run the standalone player.
# Unity Editor launch paths are deprecated (exit with error above).
if [ "$NO_RUN_UNITY_PLAYER" = true ]; then
    RUN_UNITY_PLAYER=false
elif [ "$OPEN_BUILT_APP" = true ]; then
    RUN_UNITY_PLAYER=false
else
    RUN_UNITY_PLAYER=true
    BUILD_UNITY_PLAYER=true  # auto-build if running player
fi

echo -e "${BLUE}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║          AV Stack Startup Script                        ║${NC}"
echo -e "${BLUE}╚══════════════════════════════════════════════════════════╝${NC}"
echo ""

# Check if virtual environment exists
if [ ! -d "$VENV_PATH" ]; then
    echo -e "${YELLOW}⚠ Virtual environment not found. Creating one...${NC}"
    python3 -m venv "$VENV_PATH"
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi

# Activate virtual environment
echo -e "${BLUE}Activating virtual environment...${NC}"
source "$VENV_PATH/bin/activate"
# If arc radius override is requested, generate a temp track from the base.
if [ -n "$ARC_RADIUS" ]; then
    if [ -z "$TRACK_YAML_PATH" ]; then
        TRACK_YAML_PATH="$SCRIPT_DIR/tracks/oval.yml"
    fi
    if [[ "$TRACK_YAML_PATH" != /* ]]; then
        TRACK_YAML_PATH="$SCRIPT_DIR/$TRACK_YAML_PATH"
    fi
    mkdir -p "$SCRIPT_DIR/tracks/generated"
    TMP_TRACK_PATH="$SCRIPT_DIR/tracks/generated/av_stack_r${ARC_RADIUS}.yml"
    "$VENV_PATH/bin/python" - <<PY
from pathlib import Path
import yaml

track_path = Path(r"$TRACK_YAML_PATH")
data = yaml.safe_load(track_path.read_text())
for segment in data.get("segments", []):
    if segment.get("type") == "arc":
        segment["radius"] = float("$ARC_RADIUS")
data["name"] = f"{data.get('name', 'track')}_r{int(float('$ARC_RADIUS'))}"
out = Path(r"$TMP_TRACK_PATH")
out.write_text(yaml.safe_dump(data, sort_keys=False))
print(out)
PY
    TRACK_YAML_PATH="$TMP_TRACK_PATH"
    echo -e "${BLUE}Arc radius override:${NC} ${ARC_RADIUS}m -> $TRACK_YAML_PATH"
fi

# Install/upgrade dependencies if needed
if [ ! -f "$VENV_PATH/.deps_installed" ]; then
    echo -e "${YELLOW}Installing dependencies (this may take a minute)...${NC}"
    pip install -q --upgrade pip
    pip install -q -r "$SCRIPT_DIR/requirements.txt"
    touch "$VENV_PATH/.deps_installed"
    echo -e "${GREEN}✓ Dependencies installed${NC}"
fi

# Function to check if a port is in use
check_port() {
    local port=$1
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1 ; then
        return 0  # Port is in use
    else
        return 1  # Port is free
    fi
}

# Function to kill process on port
# CRITICAL: Signal Unity to exit play mode BEFORE killing bridge server
# This prevents Unity from detecting connection loss and exiting play mode unexpectedly
kill_port() {
    local port=$1
    local pid=$(lsof -ti:$port 2>/dev/null)
    if [ ! -z "$pid" ]; then
        echo -e "${YELLOW}Found existing process on port $port (PID: $pid)${NC}"
        
        # CRITICAL: Signal Unity to exit play mode gracefully BEFORE killing bridge server
        # This prevents Unity from detecting connection loss and exiting play mode unexpectedly
        echo -e "${BLUE}Signaling Unity to exit play mode gracefully (if Unity is running)...${NC}"
        curl -s -X POST "http://localhost:$port/api/shutdown" > /dev/null 2>&1 || true
        sleep 1  # Give Unity time to exit play mode (1 second should be enough)
        echo -e "${GREEN}✓ Unity signaled (if running, it will exit play mode gracefully)${NC}"
        
        echo -e "${YELLOW}Killing existing process on port $port (PID: $pid)...${NC}"
        kill $pid 2>/dev/null || true
        sleep 1  # Give process time to terminate
    fi
}

# Check if bridge server is already running
if check_port $BRIDGE_PORT; then
    echo -e "${YELLOW}⚠ Port $BRIDGE_PORT is already in use${NC}"
    if [ "$FORCE_KILL" = true ]; then
        echo -e "${BLUE}Auto-killing existing process (--force flag set)...${NC}"
        kill_port $BRIDGE_PORT
    else
        read -p "Kill existing process and restart? (y/n) " -n 1 -r
        echo
        if [[ $REPLY =~ ^[Yy]$ ]]; then
            kill_port $BRIDGE_PORT
        else
            echo -e "${RED}Exiting. Please stop the existing service first.${NC}"
            echo -e "${BLUE}Tip: Use --force flag to auto-kill: ./start_av_stack.sh --force${NC}"
            exit 1
        fi
    fi
fi

# Create necessary directories
mkdir -p "$SCRIPT_DIR/data/recordings"
mkdir -p "$SCRIPT_DIR/captures"
mkdir -p "$SCRIPT_DIR/tmp/logs"

# Log file paths
AV_STACK_LOG="$SCRIPT_DIR/tmp/logs/av_stack.log"
AV_BRIDGE_LOG="$SCRIPT_DIR/tmp/logs/av_bridge.log"

if [ -z "$UNITY_BUILD_PATH" ]; then
    UNITY_BUILD_PATH="$SCRIPT_DIR/unity/AVSimulation/mybuild.app"
fi

# Bridge camera FIFO depth (lower = fresher frames; see stack.bridge_max_camera_queue in YAML).
if [[ -z "${AV_BRIDGE_MAX_CAMERA_QUEUE:-}" ]] && [[ -f "$SCRIPT_DIR/config/av_stack_config.yaml" ]]; then
  AV_BRIDGE_MAX_CAMERA_QUEUE="$(cd "$SCRIPT_DIR" && python3 -c "
import yaml
from pathlib import Path
p = Path('config/av_stack_config.yaml')
if p.is_file():
    d = yaml.safe_load(p.read_text(encoding='utf-8')) or {}
    v = (d.get('stack') or {}).get('bridge_max_camera_queue')
    if v is not None:
        print(int(v))
" 2>/dev/null || true)"
fi
export AV_BRIDGE_MAX_CAMERA_QUEUE="${AV_BRIDGE_MAX_CAMERA_QUEUE:-48}"

# Start bridge server in background
echo -e "${BLUE}Starting bridge server on port $BRIDGE_PORT...${NC}"
cd "$SCRIPT_DIR"
# The bridge file logger appends to this same path. Truncate once, then
# open stdout in append mode too so access lines cannot overwrite diagnostics.
: > "$AV_BRIDGE_LOG"
python -m bridge.server >> "$AV_BRIDGE_LOG" 2>&1 &
BRIDGE_PID=$!
echo -e "${GREEN}✓ Bridge server started (PID: $BRIDGE_PID)${NC}"
echo -e "  Logs: $AV_BRIDGE_LOG"

# Wait for bridge server to be ready
echo -e "${BLUE}Waiting for bridge server to be ready...${NC}"
for i in {1..30}; do
    if curl -s "$BRIDGE_URL/api/health" > /dev/null 2>&1; then
        echo -e "${GREEN}✓ Bridge server is ready!${NC}"
        break
    fi
    if [ $i -eq 30 ]; then
        echo -e "${RED}✗ Bridge server failed to start${NC}"
        kill $BRIDGE_PID 2>/dev/null || true
        exit 1
    fi
    sleep 1
done

# Display bridge server info
echo ""
echo -e "${GREEN}══════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}Bridge Server Status:${NC}"
echo -e "  URL: $BRIDGE_URL"
echo -e "  Health: $(curl -s "$BRIDGE_URL/api/health" | python3 -m json.tool 2>/dev/null | grep -o '"status":"[^"]*"' || echo 'checking...')"
echo -e "${GREEN}══════════════════════════════════════════════════════════${NC}"
echo ""

# Unity player CLI args (needed before build when using --open-built-app).
UNITY_PLAYER_PID=""
UNITY_PLAYER_ARGS=()
if [ -n "$UNITY_RENDER_CLOCK" ]; then
    UNITY_PLAYER_ARGS+=("--render-clock" "$UNITY_RENDER_CLOCK")
fi

if [ -n "$TRACK_YAML_PATH" ]; then
    if [[ "$TRACK_YAML_PATH" != /* ]]; then
        TRACK_YAML_PATH="$SCRIPT_DIR/$TRACK_YAML_PATH"
    fi
    UNITY_PLAYER_ARGS+=("--track-yaml" "$TRACK_YAML_PATH")
fi
if [ -n "$START_T" ]; then
    UNITY_PLAYER_ARGS+=("--start-t" "$START_T")
    PASSTHROUGH_ARGS+=("--start-t" "$START_T")
fi
if [ -n "$START_DISTANCE" ]; then
    UNITY_PLAYER_ARGS+=("--start-distance" "$START_DISTANCE")
    PASSTHROUGH_ARGS+=("--start-distance" "$START_DISTANCE")
fi
if [ -n "$START_RANDOM" ]; then
    UNITY_PLAYER_ARGS+=("--start-random" "$START_RANDOM")
    PASSTHROUGH_ARGS+=("--start-random" "$START_RANDOM")
fi
if [ -n "$GT_CENTERLINE_AS_LEFT_LANE" ]; then
    UNITY_PLAYER_ARGS+=("--gt-centerline-as-left-lane" "$GT_CENTERLINE_AS_LEFT_LANE")
fi
if [ -n "$GT_TRAFFIC_STATION_CONTINUOUS" ]; then
    UNITY_PLAYER_ARGS+=("--gt-traffic-station-continuous" "$GT_TRAFFIC_STATION_CONTINUOUS")
fi
if [ -n "$GT_EGO_STATION_CONTINUOUS" ]; then
    UNITY_PLAYER_ARGS+=("--gt-ego-station-continuous" "$GT_EGO_STATION_CONTINUOUS")
fi
if [ -n "$SPAWN_AT_RIDE_HEIGHT" ]; then
    UNITY_PLAYER_ARGS+=("--spawn-at-ride-height" "$SPAWN_AT_RIDE_HEIGHT")
fi
if [ -n "$TRAFFIC_VEHICLE_TYPED_VISUALS" ]; then
    UNITY_PLAYER_ARGS+=("--traffic-vehicle-typed-visuals" "$TRAFFIC_VEHICLE_TYPED_VISUALS")
fi

# Launch Unity if requested
if [ "$BUILD_UNITY_PLAYER" = true ]; then
    echo -e "${BLUE}Building Unity player...${NC}"
    BUILD_ARGS=()
    if [ -n "$UNITY_CLI_PATH" ]; then
        BUILD_ARGS+=(--unity-path "$UNITY_CLI_PATH")
    fi
    if [ -n "$UNITY_BUILD_PATH" ]; then
        BUILD_ARGS+=(--build-path "$UNITY_BUILD_PATH")
    fi
    if [ "$SKIP_UNITY_BUILD_IF_CLEAN" = true ]; then
        BUILD_ARGS+=(--skip-if-clean)
    fi
    "$SCRIPT_DIR/build_unity_player.sh" "${BUILD_ARGS[@]}"
    echo ""
fi

if [ "$OPEN_BUILT_APP" = true ]; then
    if [ ! -d "$UNITY_BUILD_PATH" ]; then
        echo -e "${RED}✗ Unity player not found at: $UNITY_BUILD_PATH${NC}"
        echo -e "${YELLOW}  Build with --build-unity-player or set --unity-build-path.${NC}"
        kill $BRIDGE_PID 2>/dev/null || true
        exit 1
    fi
    echo -e "${BLUE}Opening built player with ${GREEN}open -n${NC} (macOS)...${NC}"
    if [ ${#UNITY_PLAYER_ARGS[@]} -gt 0 ]; then
        open -n "$UNITY_BUILD_PATH" --args "${UNITY_PLAYER_ARGS[@]}" &
    else
        open -n "$UNITY_BUILD_PATH" &
    fi
    echo -e "${GREEN}✓ open(1) sent for built player${NC}"
    echo ""
elif [ "$NO_RUN_UNITY_PLAYER" = true ]; then
    echo -e "${YELLOW}Built player not auto-launched (--no-run-unity-player).${NC}"
    echo -e "${BLUE}Start the app while this script runs, e.g.:${NC}"
    if [ ${#UNITY_PLAYER_ARGS[@]} -gt 0 ]; then
        echo -e "  ${GREEN}open -n \"$UNITY_BUILD_PATH\" --args ${UNITY_PLAYER_ARGS[*]}${NC}"
    else
        echo -e "  ${GREEN}open -n \"$UNITY_BUILD_PATH\"${NC}"
    fi
    echo -e "${BLUE}Or re-run with ${GREEN}--open-built-app${BLUE} to open via macOS open(1).${NC}"
    echo ""
fi

launch_unity_player() {
    local app_path="$1"
    if [ ! -d "$app_path" ]; then
        echo -e "${RED}✗ Unity player not found at: $app_path${NC}"
        echo -e "${YELLOW}  Build it first by rerunning with:${NC}"
        echo -e "${YELLOW}  ./start_av_stack.sh --build-unity-player --run-unity-player [your args]${NC}"
        echo -e "${YELLOW}  (optional) add --skip-unity-build-if-clean for faster relaunches.${NC}"
        return 1
    fi

    local plist_path="$app_path/Contents/Info.plist"
    local exec_name=""
    if [ -f "$plist_path" ]; then
        exec_name=$(/usr/libexec/PlistBuddy -c "Print :CFBundleExecutable" "$plist_path" 2>/dev/null || true)
    fi

    local exec_path=""
    if [ -n "$exec_name" ] && [ -f "$app_path/Contents/MacOS/$exec_name" ]; then
        exec_path="$app_path/Contents/MacOS/$exec_name"
    fi

    echo -e "${BLUE}Launching Unity player...${NC}"
    if [ -n "$exec_path" ]; then
        if [ -n "${AV_DEVELOPMENT_PLAYER_LOG:-}" ]; then
            # Keep the native PID as the owner. The separate reader drains
            # stdout until the player exits and seals the byte count at EOF.
            "$exec_path" "${UNITY_PLAYER_ARGS[@]}" -logFile - \
                > >("$VENV_PATH/bin/python" -B "$SCRIPT_DIR/tools/buffer_player_log.py" "$AV_DEVELOPMENT_PLAYER_LOG") 2>&1 &
        else
            "$exec_path" "${UNITY_PLAYER_ARGS[@]}" &
        fi
        UNITY_PLAYER_PID=$!
        echo -e "${GREEN}✓ Unity player launched (PID: $UNITY_PLAYER_PID)${NC}"
    else
        echo -e "${YELLOW}⚠ Could not resolve player executable; using 'open'${NC}"
        if [ ${#UNITY_PLAYER_ARGS[@]} -gt 0 ]; then
            open -n "$app_path" --args "${UNITY_PLAYER_ARGS[@]}" &
        else
            open -n "$app_path" &
        fi
        echo -e "${GREEN}✓ Unity player launched (via open)${NC}"
    fi
}

if [ "$RUN_UNITY_PLAYER" = true ]; then
    LAUNCH_UNITY=false
    UNITY_AUTO_PLAY=false
    if [ -n "$CAPTURE_DISPLAY_STARTUP_RECEIPT" ]; then
        "$VENV_PATH/bin/python" "$SCRIPT_DIR/tools/response_display_bootstrap.py" --wake \
            --receipt "${CAPTURE_DISPLAY_STARTUP_RECEIPT}.awake.json" || exit $?
    fi
    launch_unity_player "$UNITY_BUILD_PATH"
    if [ -n "$CAPTURE_DISPLAY_STARTUP_RECEIPT" ]; then
        "$VENV_PATH/bin/python" "$SCRIPT_DIR/tools/response_display_bootstrap.py" \
            --player-pid "$UNITY_PLAYER_PID" --bridge-url "$BRIDGE_URL" \
            --receipt "$CAPTURE_DISPLAY_STARTUP_RECEIPT" || exit $?
    fi
    echo ""
fi

# Auto-fill recording provenance labels from launch args unless caller overrides explicitly.
if [ -z "${AV_TRACK_ID:-}" ] && [ -n "$TRACK_YAML_PATH" ]; then
    _track_name="$(basename "$TRACK_YAML_PATH")"
    AV_TRACK_ID="${_track_name%.*}"
    export AV_TRACK_ID
fi
if [ -z "${AV_POLICY_PROFILE:-}" ]; then
    if has_passthrough_arg "--use-cv" "${PASSTHROUGH_ARGS[@]}"; then
        AV_POLICY_PROFILE="cv_default"
    else
        AV_POLICY_PROFILE="seg_default"
    fi
    export AV_POLICY_PROFILE
fi

# Unity Editor launch path — DEPRECATED. Kept for reference only.
# Use --build-unity-player --run-unity-player instead.
if false; then  # was: [ "$LAUNCH_UNITY" = true ]
    echo -e "${RED}OBSOLETE: Unity Editor launch is deprecated. Use --build-unity-player --run-unity-player.${NC}"
    exit 1
else
    if [ "$RUN_UNITY_PLAYER" = true ] || [ "$OPEN_BUILT_APP" = true ]; then
        echo -e "${GREEN}Built player in use — ensure it is running and connected to the bridge.${NC}"
        echo -e "  ${BLUE}$UNITY_BUILD_PATH${NC}"
        echo ""
    else
        # Instructions for Unity Editor (no built player launched by this script)
        echo -e "${YELLOW}╔══════════════════════════════════════════════════════════╗${NC}"
        echo -e "${YELLOW}║              NEXT STEPS - UNITY EDITOR                  ║${NC}"
        echo -e "${YELLOW}╚══════════════════════════════════════════════════════════╝${NC}"
        echo ""
        echo -e "${BLUE}1. Open Unity Editor${NC}"
        echo -e "   Project: $SCRIPT_DIR/unity/AVSimulation"
        echo ""
        echo -e "${BLUE}2. Open the scene${NC}"
        echo -e "   Assets/Scenes/SampleScene.unity"
        echo ""
        echo -e "${BLUE}3. In the Inspector, select your Car GameObject:${NC}"
        echo -e "   • AV Bridge component → Check 'Enable AV Control'"
        echo -e "   • Make sure Car Controller and Camera Capture are assigned"
        echo ""
        echo -e "${BLUE}4. Press ${GREEN}▶ PLAY${BLUE} in Unity${NC}"
        echo ""
        echo -e "${YELLOW}Or use: ${GREEN}./start_av_stack.sh --launch-unity${YELLOW} to auto-launch Unity${NC}"
        echo -e "${YELLOW}Or use: ${GREEN}./start_av_stack.sh --build-unity-player --open-built-app${YELLOW} to build + open the player${NC}"
        echo ""
        echo -e "${YELLOW}══════════════════════════════════════════════════════════${NC}"
        echo ""
    fi
fi

# Start AV stack
echo -e "${BLUE}Starting AV Stack...${NC}"
echo -e "${BLUE}Press Ctrl+C to stop everything${NC}"
echo ""

# Trap to cleanup on exit
cleanup() {
    echo ""
    echo -e "${YELLOW}Shutting down...${NC}"
    
    # Signal bridge server that we're shutting down (before killing it)
    echo -e "${BLUE}Signaling bridge server of shutdown...${NC}"
    curl -s -X POST "$BRIDGE_URL/api/shutdown" > /dev/null 2>&1 || true
    sleep 0.5  # Give Unity time to detect shutdown signal
    
    # Stop bridge server
    kill $BRIDGE_PID 2>/dev/null || true
    
    # Handle Unity shutdown based on how it was started
    if [ "$LAUNCH_UNITY" = true ]; then
        if [ "$KEEP_UNITY_OPEN" = true ]; then
            echo -e "${BLUE}Unity was launched by this script${NC}"
            echo -e "${BLUE}  Leaving Unity open (requested via --keep-unity-open)${NC}"
            # Unity will exit play mode via shutdown endpoint polling
        else
            # Unity was launched by this script - quit it entirely
            if [ -z "$UNITY_PID" ]; then
                UNITY_PID=$(pgrep -f "Unity.*AVSimulation" | head -1 || echo "")
            fi
            
            if [ ! -z "$UNITY_PID" ]; then
                echo -e "${BLUE}Shutting down Unity (PID: $UNITY_PID)...${NC}"
                echo -e "${BLUE}  (Unity will exit play mode automatically before quitting)${NC}"
                # Send TERM signal - Unity Editor script will exit play mode then quit
                kill -TERM $UNITY_PID 2>/dev/null || true
                sleep 3  # Give Unity time to exit play mode and quit gracefully
                # Force kill if still running
                if kill -0 $UNITY_PID 2>/dev/null; then
                    echo -e "${YELLOW}Unity still running, forcing shutdown...${NC}"
                    kill -9 $UNITY_PID 2>/dev/null || true
                else
                    echo -e "${GREEN}✓ Unity closed gracefully${NC}"
                fi
            fi
            
            # Also kill the launch script if still running
            if [ ! -z "$UNITY_SCRIPT_PID" ]; then
                kill $UNITY_SCRIPT_PID 2>/dev/null || true
            fi
        fi
    else
        # Unity was manually started - just signal it to exit play mode (don't quit Unity)
        UNITY_PID=$(pgrep -f "Unity.*AVSimulation" | head -1 || echo "")
        if [ ! -z "$UNITY_PID" ]; then
            echo -e "${BLUE}Unity detected (manually started)${NC}"
            echo -e "${BLUE}  Signaling Unity to exit play mode (Unity will stay open)${NC}"
            echo -e "${YELLOW}  Note: Unity will exit play mode via shutdown endpoint polling${NC}"
            echo -e "${YELLOW}  Unity Editor will remain open - you can close it manually if needed${NC}"
            # Don't send TERM signal - that would quit Unity entirely
            # Unity will detect shutdown via /api/shutdown endpoint polling
        fi
    fi

    if [ "$RUN_UNITY_PLAYER" = true ]; then
        if [ "$KEEP_UNITY_OPEN" = true ]; then
            echo -e "${BLUE}Unity player was launched by this script${NC}"
            echo -e "${BLUE}  Leaving Unity player open (requested via --keep-unity-open)${NC}"
        else
            if [ ! -z "$UNITY_PLAYER_PID" ]; then
                echo -e "${BLUE}Shutting down Unity player (PID: $UNITY_PLAYER_PID)...${NC}"
                # Send TERM and wait for Application.Quit() to complete gracefully
                # (Unity needs time to run OnDestroy, release GPU/Metal resources)
                kill -TERM $UNITY_PLAYER_PID 2>/dev/null || true
                for i in $(seq 1 10); do
                    if ! kill -0 $UNITY_PLAYER_PID 2>/dev/null; then
                        echo -e "${GREEN}✓ Unity player closed gracefully${NC}"
                        break
                    fi
                    sleep 0.5
                done
                # Only force-kill if still alive after 5s
                if kill -0 $UNITY_PLAYER_PID 2>/dev/null; then
                    echo -e "${YELLOW}Unity player still running after 5s, forcing shutdown...${NC}"
                    kill -9 $UNITY_PLAYER_PID 2>/dev/null || true
                    sleep 2  # Give OS time to reclaim GPU resources after hard kill
                fi
            else
                echo -e "${YELLOW}Unity player PID not tracked; please close it manually if needed${NC}"
            fi
        fi
    fi
    
    # Also kill the launch script if still running (only if we launched Unity)
    if [ "$LAUNCH_UNITY" = true ] && [ "$KEEP_UNITY_OPEN" = false ] && [ ! -z "$UNITY_SCRIPT_PID" ]; then
        kill $UNITY_SCRIPT_PID 2>/dev/null || true
    fi
    
    echo -e "${GREEN}✓ Services stopped${NC}"
    exit 0
}

trap cleanup SIGINT SIGTERM

# Run AV stack (this will block)
# Enable recording by default for comprehensive logging
# Redirect output to log file for monitoring
# Pass through any additional arguments (e.g., --duration 60, --max_frames 1000)
python "$SCRIPT_DIR/av_stack/orchestrator.py" --bridge_url "$BRIDGE_URL" --record \
  ${TRACK_YAML_PATH:+--track-yaml "$TRACK_YAML_PATH"} "${PASSTHROUGH_ARGS[@]}" 2>&1 | tee "$AV_STACK_LOG"
EXIT_CODE=${PIPESTATUS[0]}  # Capture exit code of Python script (not tee)

# CRITICAL: Call cleanup when script ends normally (not just on signals)
# This ensures Unity is signaled and bridge server is stopped even when duration expires
if [ $EXIT_CODE -eq 0 ] || [ $EXIT_CODE -eq 130 ] || [ $EXIT_CODE -eq 143 ]; then
    # Exit code 0 = normal exit (duration/frame limit reached)
    # Exit code 130 = SIGINT (Ctrl+C) - cleanup already handled by trap
    # Exit code 143 = SIGTERM - cleanup already handled by trap
    # Only call cleanup if it wasn't already called by trap
    if [ $EXIT_CODE -eq 0 ]; then
        cleanup
    fi
else
    # Non-zero exit code (error) - still cleanup
    cleanup
fi
