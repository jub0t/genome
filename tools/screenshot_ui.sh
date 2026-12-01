#!/usr/bin/env bash
# Opens Blender (isolated user dir, no splash) and screenshots the Genome UI.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
OUT="${1:-$ROOT/docs/images/ui.png}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
export BLENDER_USER_RESOURCES="$WORK/user"
"$BLENDER" --factory-startup --command extension build \
  --source-dir "$ROOT/addon" --output-dir "$WORK" >/dev/null
"$BLENDER" --factory-startup --command extension install-file \
  -r user_default "$WORK"/*.zip >/dev/null
# Save preferences without the splash screen, then launch the UI with them.
"$BLENDER" -b --factory-startup --python-expr \
  "import bpy; bpy.context.preferences.view.show_splash=False; bpy.ops.wm.save_userpref()" >/dev/null
"$BLENDER" --python "$ROOT/tools/screenshot_ui.py" -- "$OUT" >/dev/null 2>&1 &
PID=$!
for _ in $(seq 1 40); do sleep 1; kill -0 $PID 2>/dev/null || break; done
kill $PID 2>/dev/null || true
echo "$OUT"
