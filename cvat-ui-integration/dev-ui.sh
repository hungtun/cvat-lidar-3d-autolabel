#!/usr/bin/env bash
# Develop the CVAT UI patches with a hot-reloading dev server instead of rebuilding the cvat_ui image.
#
#   ./dev-ui.sh stage     Stage CVAT v2.85.0 with every patch into $DEV_DIR, install packages
#   ./dev-ui.sh serve     Run the webpack dev server on http://localhost:3000 against the local CVAT
#   ./dev-ui.sh export    Copy your work back: src/vf-tools/ and vf-tools.patch in this folder
#   ./dev-ui.sh check     Stage into a temporary folder to prove every patch still applies
#
# In $DEV_DIR the tag `vf-base` marks CVAT + the existing patches (everything but vf-tools). Edit CVAT files
# and cvat-ui/src/vf-tools/ there; `export` turns `git diff vf-base` (minus vf-tools/) into vf-tools.patch.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEV_DIR="${DEV_DIR:-$HOME/cvat-ui-dev}"
API_URL="${API_URL:-http://localhost:8080}"
VF_SRC="cvat-ui/src/vf-tools"
PATCH="$SCRIPT_DIR/vf-tools.patch"

yarn_() { (cd "$DEV_DIR" && COREPACK_ENABLE_DOWNLOAD_PROMPT=0 DISABLE_HUSKY=1 corepack yarn "$@"); }

# New files outside vf-tools/ must be part of `git diff vf-base`.
track_new_files() {
  local untracked
  untracked="$(git -C "$DEV_DIR" ls-files --others --exclude-standard -- . ":(exclude)$VF_SRC")"
  if [ -n "$untracked" ]; then
    (cd "$DEV_DIR" && printf '%s\n' "$untracked" | xargs git add -N --)
  fi
}

cvat_diff() { git -C "$DEV_DIR" diff --binary vf-base -- . ":(exclude)$VF_SRC"; }

# True when $DEV_DIR holds changes that `export` has not copied back yet.
has_unexported_work() {
  git -C "$DEV_DIR" rev-parse -q --verify vf-base >/dev/null 2>&1 || return 1
  track_new_files
  local current
  current="$(mktemp)"
  cvat_diff > "$current"
  if [ -s "$current" ] && ! cmp -s "$current" "$PATCH"; then
    rm -f "$current"
    return 0
  fi
  rm -f "$current"
  if [ -d "$DEV_DIR/$VF_SRC" ] && ! diff -rq "$DEV_DIR/$VF_SRC" "$SCRIPT_DIR/src/vf-tools" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

# Dev server only (never exported): CVAT's CSRF check rejects writes whose Origin is localhost:3000, so
# the proxy presents the API origin instead. Committed into vf-base, so it stays out of vf-tools.patch.
patch_dev_proxy() {
  python3 - "$DEV_DIR/cvat-ui/webpack.config.js" <<'PY'
import sys
path = sys.argv[1]
src = open(path).read()
anchor = "proxyReq.setHeader('X-FORWARDED-HOST', `${host}:${port}`);"
assert src.count(anchor) == 1, "webpack.config.js proxy changed upstream"
src = src.replace(anchor, anchor + "\n                    proxyReq.setHeader('Origin', new URL(env.API_URL).origin);")
open(path, "w").write(src)
PY
}

apply_vf_tools() {
  if [ -d "$SCRIPT_DIR/src/vf-tools" ]; then
    rm -rf "${DEV_DIR:?}/$VF_SRC"
    cp -R "$SCRIPT_DIR/src/vf-tools" "$DEV_DIR/$VF_SRC"
  fi
  if [ -f "$PATCH" ]; then
    git -C "$DEV_DIR" apply "$PATCH"
  fi
}

cmd_stage() {
  if [ "${1:-}" != "--force" ] && has_unexported_work; then
    echo "$DEV_DIR has work that is not exported yet. Run '$0 export' first, or '$0 stage --force' to drop it." >&2
    exit 1
  fi
  "$SCRIPT_DIR/build-and-deploy.sh" --stage-only "$DEV_DIR" --no-vf-tools
  printf '%s\n' node_modules/ '**/node_modules/' .yarn/ '**/dist/' .pnp.* >> "$DEV_DIR/.git/info/exclude"
  patch_dev_proxy
  git -C "$DEV_DIR" add -A
  git -C "$DEV_DIR" commit -qm "CVAT + existing patches (no vf-tools) + dev proxy"
  git -C "$DEV_DIR" tag -f vf-base >/dev/null
  apply_vf_tools
  echo "[dev-ui] Installing packages (about a minute with a warm cache)..."
  yarn_ install --immutable
  echo "[dev-ui] Ready. Next: $0 serve"
}

cmd_serve() {
  [ -d "$DEV_DIR/node_modules" ] || { echo "Run '$0 stage' first." >&2; exit 1; }
  echo "[dev-ui] http://localhost:3000  (API and /autolabel proxied to $API_URL)"
  cd "$DEV_DIR/cvat-ui"
  exec "$DEV_DIR/node_modules/.bin/webpack" serve \
    --env API_URL="$API_URL" --config ./webpack.config.js --mode=development
}

cmd_export() {
  git -C "$DEV_DIR" rev-parse -q --verify vf-base >/dev/null || { echo "No vf-base tag in $DEV_DIR." >&2; exit 1; }
  track_new_files
  cvat_diff > "$PATCH.tmp"
  if [ -s "$PATCH.tmp" ]; then
    mv "$PATCH.tmp" "$PATCH"
    echo "[dev-ui] Wrote $PATCH ($(grep -c '^+++ ' "$PATCH") files)"
  else
    rm -f "$PATCH.tmp" "$PATCH"
    echo "[dev-ui] No changes to CVAT files; vf-tools.patch removed."
  fi
  if [ -d "$DEV_DIR/$VF_SRC" ]; then
    rm -rf "$SCRIPT_DIR/src/vf-tools"
    cp -R "$DEV_DIR/$VF_SRC" "$SCRIPT_DIR/src/vf-tools"
    echo "[dev-ui] Copied $VF_SRC -> cvat-ui-integration/src/vf-tools"
  fi
}

cmd_check() {
  CHECK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/vf-check.XXXXXX")"
  trap 'rm -rf "$CHECK_DIR"' EXIT
  "$SCRIPT_DIR/build-and-deploy.sh" --stage-only "$CHECK_DIR/stage" >/dev/null
  echo "[dev-ui] Every patch applies cleanly."
}

case "${1:-}" in
  stage) shift; cmd_stage "$@" ;;
  serve) cmd_serve ;;
  export) cmd_export ;;
  check) cmd_check ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
