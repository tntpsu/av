#!/bin/bash

# Build Unity player from CLI (macOS)
# Uses BuildPlayerCLI.BuildMacPlayer in the Unity project.

set -e

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNITY_PROJECT_PATH="$SCRIPT_DIR/unity/AVSimulation"

UNITY_PATH="${UNITY_PATH:-}"
BUILD_OUTPUT="$UNITY_PROJECT_PATH/mybuild.app"

SKIP_IF_CLEAN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --unity-path)
            UNITY_PATH="$2"
            shift 2
            ;;
        --build-path)
            BUILD_OUTPUT="$2"
            shift 2
            ;;
        --skip-if-clean)
            SKIP_IF_CLEAN=true
            shift
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            echo "Usage: $0 [--unity-path /path/to/Unity] [--build-path /path/to/output.app] [--skip-if-clean]"
            exit 1
            ;;
    esac
done

echo -e "${BLUE}╔══════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║         Unity Player Build (macOS)                      ║${NC}"
echo -e "${BLUE}╚══════════════════════════════════════════════════════════╝${NC}"
echo ""

if [ ! -d "$UNITY_PROJECT_PATH" ]; then
    echo -e "${RED}✗ Unity project not found at: $UNITY_PROJECT_PATH${NC}"
    exit 1
fi

if [ -z "$UNITY_PATH" ]; then
    if [ "$(uname)" == "Darwin" ]; then
        if [ -d "/Applications/Unity Hub.app" ]; then
            for version_dir in /Applications/Unity/Hub/Editor/*/; do
                if [ -d "$version_dir" ] && [ -f "${version_dir}Unity.app/Contents/MacOS/Unity" ]; then
                    UNITY_PATH="${version_dir}Unity.app/Contents/MacOS/Unity"
                    echo -e "${GREEN}✓ Found Unity at: $UNITY_PATH${NC}"
                    break
                fi
            done
        fi
        if [ -z "$UNITY_PATH" ] && [ -f "/Applications/Unity/Unity.app/Contents/MacOS/Unity" ]; then
            UNITY_PATH="/Applications/Unity/Unity.app/Contents/MacOS/Unity"
            echo -e "${GREEN}✓ Found Unity at: $UNITY_PATH${NC}"
        fi
    fi
fi

if [ -z "$UNITY_PATH" ]; then
    echo -e "${RED}✗ Unity installation not found!${NC}"
    echo -e "${YELLOW}Set UNITY_PATH or pass --unity-path to this script.${NC}"
    exit 1
fi

if pgrep -f "Unity.*AVSimulation" >/dev/null 2>&1; then
    echo -e "${YELLOW}⚠ Unity Editor appears to be running for AVSimulation.${NC}"
    echo -e "${YELLOW}  Batch builds can fail if the editor is compiling; close it if needed.${NC}"
    echo ""
fi

# Newest mtime of any file INSIDE a .app bundle.
# A bundle's own directory mtime only tracks its immediate entries, so it goes
# stale relative to its contents: on 2026-08-12 mybuild.app read 2026-04-16
# while Contents/MacOS/AVSimulation was 2026-05-06. Using the directory mtime
# made --skip-if-clean never fire, which in turn forced a build on every run.
bundle_mtime() {
    find "$1" -type f -print0 2>/dev/null | xargs -0 stat -f "%m" 2>/dev/null | sort -n | tail -1
}

STAMP_FILE="${BUILD_OUTPUT}.stamp"

UNITY_SOURCE_DIRS=(unity/AVSimulation/Assets unity/AVSimulation/Packages unity/AVSimulation/ProjectSettings)

# Git tree hash of the Unity project AS IT IS ON DISK — uncommitted and untracked
# (non-ignored) files included; equal to HEAD:unity/AVSimulation on a clean tree.
# Identity of *content*, not of mtime and not of HEAD: until 2026-11-17 this was
# the HEAD hash, so a player built from a dirty tree was stamped as HEAD's, and a
# dirty tree could never skip — with the licence lapsed that night, no run at all.
# Hashed through a scratch copy of the index; the real index is not touched.
unity_tree_hash() {
    local real_idx tmp_idx
    real_idx="$(git -C "$SCRIPT_DIR" rev-parse --absolute-git-dir 2>/dev/null)/index"
    tmp_idx="$(mktemp -t unity_tree_idx 2>/dev/null)" || return 0
    if [ -f "$real_idx" ] && cp "$real_idx" "$tmp_idx" 2>/dev/null; then
        GIT_INDEX_FILE="$tmp_idx" git -C "$SCRIPT_DIR" add -A -- "${UNITY_SOURCE_DIRS[@]}" 2>/dev/null \
            && GIT_INDEX_FILE="$tmp_idx" git -C "$SCRIPT_DIR" write-tree --prefix=unity/AVSimulation/ 2>/dev/null
    fi
    rm -f "$tmp_idx"
}

if [ "$SKIP_IF_CLEAN" = true ]; then
    if command -v git >/dev/null 2>&1 && git -C "$SCRIPT_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        # Do NOT compare mtimes here: the Unity build itself rewrites
        # ProjectSettings/*.asset, so source is always >= build output and a
        # timestamp check can never pass. Compare the built tree hash instead.
        current_hash="$(unity_tree_hash)"
        tree_label="HEAD tree"
        if git -C "$SCRIPT_DIR" status --porcelain -- "${UNITY_SOURCE_DIRS[@]}" | grep -q .; then
            tree_label="working tree (uncommitted changes)"
        fi
        if [ -d "$BUILD_OUTPUT" ] && [ -f "$STAMP_FILE" ] && [ -n "$current_hash" ] \
            && [ "$(cat "$STAMP_FILE")" = "$current_hash" ]; then
            echo -e "${GREEN}✓ Unity player matches ${tree_label} ${current_hash:0:12}. Skipping build (--skip-if-clean).${NC}"
            exit 0
        fi
        if [ -d "$BUILD_OUTPUT" ] && [ ! -f "$STAMP_FILE" ]; then
            echo -e "${YELLOW}⚠ No build stamp beside the player; cannot prove it matches the ${tree_label}. Building.${NC}"
            echo -e "${YELLOW}  (If the existing player is known-good, seed it: see docs/SCRIPT_RUNBOOK.md)${NC}"
        else
            echo -e "${YELLOW}⚠ Unity player does not match the ${tree_label} ${current_hash:0:12}; build will run.${NC}"
        fi
    else
        echo -e "${YELLOW}⚠ Git not available; falling back to timestamp check only.${NC}"
        if [ -d "$BUILD_OUTPUT" ]; then
            latest_source=$(find "$UNITY_PROJECT_PATH/Assets" \
                "$UNITY_PROJECT_PATH/Packages" "$UNITY_PROJECT_PATH/ProjectSettings" \
                -type f -print0 | xargs -0 stat -f "%m" | sort -n | tail -1)
            build_time=$(bundle_mtime "$BUILD_OUTPUT")
            if [ "$build_time" -ge "$latest_source" ]; then
                echo -e "${GREEN}✓ Unity player is up to date. Skipping build (--skip-if-clean).${NC}"
                exit 0
            fi
        fi
    fi
fi

mkdir -p "$SCRIPT_DIR/tmp/logs"
LOG_FILE="$SCRIPT_DIR/tmp/logs/unity_build.log"

UNITY_CMD=(
    "$UNITY_PATH"
    -batchmode
    -nographics
    -quit
    -projectPath "$UNITY_PROJECT_PATH"
    -executeMethod BuildPlayerCLI.BuildMacPlayer
    -buildOutput "$BUILD_OUTPUT"
    -logFile "$LOG_FILE"
)

echo -e "${BLUE}Build output:${NC} $BUILD_OUTPUT"
echo -e "${BLUE}Log file:${NC} $LOG_FILE"
echo ""
echo -e "${BLUE}Command:${NC}"
printf '%q ' "${UNITY_CMD[@]}"
echo ""
echo ""

"${UNITY_CMD[@]}"

EXIT_CODE=$?
if [ $EXIT_CODE -eq 0 ]; then
    # Stamp the bundle directory so its own mtime reflects this build. Belt and
    # braces alongside bundle_mtime(): keeps the dir honest for any other tool
    # that stats it.
    touch "$BUILD_OUTPUT" 2>/dev/null || true
    # Record which Unity tree this player was built from, so --skip-if-clean can
    # prove the player is current without relying on mtimes.
    unity_tree_hash > "$STAMP_FILE" 2>/dev/null || true
    echo -e "${GREEN}✓ Unity player build succeeded${NC}"
else
    echo -e "${RED}✗ Unity build failed (exit $EXIT_CODE)${NC}"
    echo -e "${YELLOW}Check log: $LOG_FILE${NC}"
    exit $EXIT_CODE
fi
