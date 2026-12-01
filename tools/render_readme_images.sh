#!/usr/bin/env bash
# Renders docs/images/*.png with the add-on installed in a throwaway user dir.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
export BLENDER_USER_RESOURCES="$WORK/user"
mkdir -p "$ROOT/docs/images"
"$BLENDER" --factory-startup --command extension build \
  --source-dir "$ROOT/addon" --output-dir "$WORK" >/dev/null
"$BLENDER" --factory-startup --command extension install-file \
  -r user_default "$WORK"/*.zip >/dev/null
"$BLENDER" -b --factory-startup --python "$ROOT/tools/render_readme_images.py" \
  -- "$ROOT/docs/images" "$@" 2>&1 | grep -E 'Saved|Error|Traceback' || true
