#!/usr/bin/env bash
# Builds the extension, installs it into a throwaway Blender user directory and
# runs tests/blender_integration.py headless. Your own Blender setup is not
# touched.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
export BLENDER_USER_RESOURCES="$WORK/user"

"$BLENDER" --factory-startup --command extension build \
  --source-dir "$ROOT/addon" --output-dir "$WORK" >/dev/null
ZIP="$(ls "$WORK"/*.zip)"
"$BLENDER" --factory-startup --command extension install-file \
  -r user_default "$ZIP" >/dev/null
"$BLENDER" -b --factory-startup --python "$ROOT/tests/blender_integration.py" \
  2>&1 | grep -v '^Blender \|^Read \|^$\|^Saved \|^Info: Saved'
