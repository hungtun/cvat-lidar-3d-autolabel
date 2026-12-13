#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTOLABEL_ROOT="${AUTOLABEL_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"

CVAT_VERSION="${CVAT_VERSION:-v2.85.0}"
CVAT_REPO_URL="${CVAT_REPO_URL:-https://github.com/cvat-ai/cvat.git}"
DOCKERHUB_USERNAME="${DOCKERHUB_USERNAME:-}"
GHCR_OWNER="${GHCR_OWNER:-hungtun}"

if [ -z "${CVAT_DIR:-}" ]; then
  if [ -f "$AUTOLABEL_ROOT/../cvat/docker-compose.yml" ]; then
    CVAT_DIR="$(cd "$AUTOLABEL_ROOT/../cvat" && pwd)"
  elif [ -n "${HOME:-}" ] && [ -f "$HOME/cvat-day2/docker-compose.yml" ]; then
    CVAT_DIR="$HOME/cvat-day2"
  else
    CVAT_DIR="$AUTOLABEL_ROOT/.cvat-upstream"
  fi
fi

USER_SET_UI_IMAGE="${CVAT_AUTOLABEL_UI_IMAGE:-}"
USER_SET_BACKEND_IMAGE="${CVAT_AUTOLABEL_BACKEND_IMAGE:-}"
UI_IMAGE_TAG="${USER_SET_UI_IMAGE:-sual/cvat-ui:${CVAT_VERSION}-autolabel}"
BACKEND_IMAGE_TAG="${USER_SET_BACKEND_IMAGE:-sual/cvat-lidar-3d-backend:latest}"
USER_SET_BRIDGE_IMAGE="${CVAT_AUTOLABEL_BRIDGE_IMAGE:-}"
BRIDGE_IMAGE_TAG="${USER_SET_BRIDGE_IMAGE:-sual/cvat-det2d-bridge:latest}"
DASHBOARD_URL="${AUTOLABEL_DASHBOARD_URL:-/autolabel}"
TORCH_VARIANT="${TORCH_VARIANT:-cpu}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"

BUILD_ONLY=0
PULL_IMAGES=0
BUILD_UI=1
BUILD_BACKEND=1
DEPLOY_UI=1
DEPLOY_BACKEND=1
APPLY_GLASS=1
APPLY_REVIEW_TOOLS=1
APPLY_VF_TOOLS=1
USE_GPU=0
USE_DEV=0
USE_BRIDGE=1
STAGE_ONLY_DIR=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --build-only)
      BUILD_ONLY=1
      ;;
    --pull)
      PULL_IMAGES=1
      BUILD_UI=0
      BUILD_BACKEND=0
      ;;
    --stage-only)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        echo "--stage-only requires a destination directory argument." >&2
        exit 2
      fi
      STAGE_ONLY_DIR="$2"
      BUILD_ONLY=1
      BUILD_BACKEND=0
      DEPLOY_BACKEND=0
      shift
      ;;
    --ui-only)
      BUILD_BACKEND=0
      DEPLOY_BACKEND=0
      ;;
    --backend-only)
      BUILD_UI=0
      DEPLOY_UI=0
      ;;
    --gpu)
      USE_GPU=1
      if [ "$TORCH_VARIANT" = "cpu" ]; then
        TORCH_VARIANT="cu124"
      fi
      ;;
    --no-glass)
      APPLY_GLASS=0
      ;;
    --no-review-tools)
      APPLY_REVIEW_TOOLS=0
      ;;
    --no-vf-tools)
      APPLY_VF_TOOLS=0
      ;;
    --no-bridge)
      USE_BRIDGE=0
      ;;
    --dev)
      # The sidecar runs this checkout's app/ and pose_frustum/ (mounted), so its image is not rebuilt.
      USE_DEV=1
      BUILD_BACKEND=0
      ;;
    -h|--help)
      cat <<'USAGE'
Usage: ./build-and-deploy.sh [options]

Options:
  --build-only        Build Docker image(s) without running docker compose up
  --pull              Pull pre-built GHCR images instead of building locally
  --stage-only <dir>  Stage & patch cvat-ui into <dir> and exit without building
  --ui-only           Build/pull & deploy only cvat_ui
  --backend-only      Build/pull & deploy only cvat_autolabel backend
  --gpu               Use CUDA cu124 backend image (:gpu when --pull) and NVIDIA GPU passthrough
  --no-glass          Build without the Liquid Glass theme (users can also open ?glass=off)
  --no-review-tools   Build without the review tools (best-view camera pop-up, review timing log)
  --no-vf-tools       Build without the VinFast-style annotation tools (src/vf-tools + vf-tools.patch)
  --no-bridge         Leave out the GPU bridge (cvat_det2d_bridge, Cloud GPU on Colab), deployed with the backend
                      by default
  --dev               Run the cvat_autolabel sidecar from this checkout: mounts app/ and pose_frustum/
                      (docker-compose.autolabel.dev.yml) and skips the backend image build.
                      After editing Python only: docker restart cvat_autolabel
                      After editing .env: re-run ./build-and-deploy.sh --backend-only --dev
                      (docker restart does NOT reload .env; the container must be recreated)
                      After editing requirements.txt: rebuild the image (run without --dev)
                      Typical use: ./build-and-deploy.sh --backend-only --dev

Environment overrides:
  CVAT_DIR                       Path to CVAT v2.85.0 source & docker-compose.yml
                                 (default: ../cvat, ~/cvat-day2, or auto-cloned to .cvat-upstream)
  CVAT_VERSION                   CVAT upstream git tag to clone (default: v2.85.0)
  CVAT_REPO_URL                  CVAT upstream git URL (default: https://github.com/cvat-ai/cvat.git)
  DOCKERHUB_USERNAME             Docker Hub namespace for --pull (takes precedence over GHCR_OWNER)
  GHCR_OWNER                     GitHub owner/org for --pull GHCR images (default: hungtun)
  CVAT_AUTOLABEL_UI_IMAGE        UI image tag override
  CVAT_AUTOLABEL_BACKEND_IMAGE   Backend image tag override
  CVAT_AUTOLABEL_BRIDGE_IMAGE    GPU bridge image tag override
  AUTOLABEL_DET2D_BRIDGE_URL     Bridge the sidecar uses (default: the cvat_det2d_bridge container)
  AUTOLABEL_COLAB_GPU            Colab GPU of the bridge: T4 (default), L4, A100...
  AUTOLABEL_DASHBOARD_URL        Dashboard URL baked into cvat-ui (default: /autolabel)
  TORCH_VARIANT                  cpu (default) or cu121/cu124/cu126
  TORCH_INDEX_URL                Optional custom PyTorch wheel index URL
USAGE
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
  shift
done

if [ "$PULL_IMAGES" -eq 1 ]; then
  if [ -n "$DOCKERHUB_USERNAME" ]; then
    PULL_PREFIX="${DOCKERHUB_USERNAME}"
  else
    PULL_PREFIX="ghcr.io/${GHCR_OWNER}"
  fi
  if [ -z "$USER_SET_UI_IMAGE" ]; then
    UI_IMAGE_TAG="${PULL_PREFIX}/cvat-ui:${CVAT_VERSION}-autolabel"
  fi
  if [ -z "$USER_SET_BACKEND_IMAGE" ]; then
    if [ "$USE_GPU" -eq 1 ]; then
      BACKEND_IMAGE_TAG="${PULL_PREFIX}/cvat-lidar-3d-backend:gpu"
    else
      BACKEND_IMAGE_TAG="${PULL_PREFIX}/cvat-lidar-3d-backend:latest"
    fi
  fi
  if [ -z "$USER_SET_BRIDGE_IMAGE" ]; then
    BRIDGE_IMAGE_TAG="${PULL_PREFIX}/cvat-det2d-bridge:latest"
  fi
fi
# The bridge goes with the backend.
DEPLOY_BRIDGE=0
if [ "$USE_BRIDGE" -eq 1 ] && [ "$DEPLOY_BACKEND" -eq 1 ]; then
  DEPLOY_BRIDGE=1
fi

NEED_CVAT_DIR=0
if [ "$BUILD_UI" -eq 1 ] || [ "$BUILD_ONLY" -eq 0 ]; then
  NEED_CVAT_DIR=1
fi

if [ "$NEED_CVAT_DIR" -eq 1 ] && [ ! -f "$CVAT_DIR/docker-compose.yml" ]; then
  if [ ! -e "$CVAT_DIR" ] || [ -z "$(ls -A "$CVAT_DIR" 2>/dev/null || true)" ]; then
    echo "[CVAT] Cloning CVAT ${CVAT_VERSION} from ${CVAT_REPO_URL} into ${CVAT_DIR}..."
    mkdir -p "$(dirname "$CVAT_DIR")"
    git clone --branch "$CVAT_VERSION" --depth 1 "$CVAT_REPO_URL" "$CVAT_DIR"
  else
    echo "CVAT directory exists and is not empty, but docker-compose.yml was not found: $CVAT_DIR" >&2
    exit 1
  fi
fi

STAGE_DIR=""
cleanup() {
  if [ -z "$STAGE_ONLY_DIR" ] && [ -n "$STAGE_DIR" ] && [ -d "$STAGE_DIR" ]; then
    rm -rf "$STAGE_DIR"
  fi
}
trap cleanup EXIT

if [ "$BUILD_UI" -eq 1 ]; then
  if [ ! -d "$CVAT_DIR/cvat-ui" ]; then
    echo "CVAT UI source directory not found: $CVAT_DIR/cvat-ui" >&2
    exit 1
  fi

  if [ -n "$STAGE_ONLY_DIR" ]; then
    rm -rf "$STAGE_ONLY_DIR"
    mkdir -p "$STAGE_ONLY_DIR"
    STAGE_DIR="$STAGE_ONLY_DIR"
  else
    STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/sual-cvat-ui-build.XXXXXX")"
  fi

  echo "[UI 1/5] Staging CVAT frontend packages from $CVAT_DIR into $STAGE_DIR..."
  cp "$CVAT_DIR/.yarnrc.yml" "$CVAT_DIR/package.json" "$CVAT_DIR/yarn.lock" "$STAGE_DIR/"
  for pkg in cvat-data cvat-core cvat-canvas cvat-canvas3d cvat-ui; do
    cp -R "$CVAT_DIR/$pkg" "$STAGE_DIR/$pkg"
  done
  rm -rf "$STAGE_DIR"/*/node_modules "$STAGE_DIR/cvat-ui/dist"

  git -C "$STAGE_DIR" init -q
  git -C "$STAGE_DIR" config user.email "builder@local"
  git -C "$STAGE_DIR" config user.name "Builder"
  git -C "$STAGE_DIR" add -A
  git -C "$STAGE_DIR" commit -q -m "base"

  echo "[UI 2/5] Applying native Auto Label Drawer UI integration..."
  mkdir -p "$STAGE_DIR/cvat-ui/src/components/common"
  cp "$SCRIPT_DIR/src/components/common/auto-label-button.tsx" \
     "$STAGE_DIR/cvat-ui/src/components/common/auto-label-button.tsx"
  cp "$SCRIPT_DIR/src/components/common/auto-label-queue.tsx" \
     "$STAGE_DIR/cvat-ui/src/components/common/auto-label-queue.tsx"
  cp "$SCRIPT_DIR/src/components/common/cvat-logo.tsx" \
     "$STAGE_DIR/cvat-ui/src/components/common/cvat-logo.tsx"
  cp "$SCRIPT_DIR/src/components/common/cvat-logo.scss" \
     "$STAGE_DIR/cvat-ui/src/components/common/cvat-logo.scss"
  git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/autolabel-ui.patch"
  git -C "$STAGE_DIR" apply "$SCRIPT_DIR/autolabel-ui.patch"

  if [ -f "$SCRIPT_DIR/point-cloud-appearance.patch" ]; then
    echo "[UI 3/5] Applying 3D Point Cloud Appearance controls patch..."
    if git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/point-cloud-appearance.patch"; then
      git -C "$STAGE_DIR" apply "$SCRIPT_DIR/point-cloud-appearance.patch"
    else
      echo "ERROR: point-cloud-appearance.patch failed to apply." >&2
      exit 1
    fi
  fi

  if [ "$APPLY_GLASS" -eq 1 ]; then
    echo "[UI 3b/5] Applying Mi - CVAT Paper/Lab theme & browser favicon..."
    cp -R "$SCRIPT_DIR/src/liquid-glass" "$STAGE_DIR/cvat-ui/src/liquid-glass"
    git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/liquid-glass.patch"
    git -C "$STAGE_DIR" apply "$SCRIPT_DIR/liquid-glass.patch"
    # Inject static SVG favicon, editorial fonts, and "Mi - CVAT" title before first paint
    if [ -f "$STAGE_DIR/cvat-ui/src/index.html" ]; then
      python3 - "$STAGE_DIR/cvat-ui/src/index.html" <<'PYEOF'
import sys, pathlib
p = pathlib.Path(sys.argv[1])
html = p.read_text(encoding='utf-8')
favicon = (
    '        <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,'
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
    "%3Crect width='32' height='32' rx='6' fill='%23F4F1EA'/%3E"
    "%3Ccircle cx='16' cy='16' r='10' fill='none' stroke='%23181816' stroke-width='1.6' stroke-dasharray='3 2.5'/%3E"
    "%3Ccircle cx='16' cy='16' r='3.6' fill='%23C93F1A'/%3E%3C/svg%3E\" />\n"
    '        <link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700'
    '&family=JetBrains+Mono:wght@400;500;600'
    '&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400&display=swap" rel="stylesheet" />\n'
)
html = html.replace('<title>Computer Vision Annotation Tool</title>', favicon + '        <title>Mi - CVAT</title>')
p.write_text(html, encoding='utf-8')
PYEOF
    fi
  else
    echo "[UI 3b/5] Skipping Liquid Glass theme (--no-glass)."
  fi

  if [ "$APPLY_REVIEW_TOOLS" -eq 1 ]; then
    echo "[UI 3c/5] Applying review tools (best-view camera, review timing log)..."
    cp -R "$SCRIPT_DIR/src/review-log" "$STAGE_DIR/cvat-ui/src/review-log"
    git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/review-tools.patch"
    git -C "$STAGE_DIR" apply "$SCRIPT_DIR/review-tools.patch"
  else
    echo "[UI 3c/5] Skipping review tools (--no-review-tools)."
  fi

  # UI rebuild (docs/archive/UI_REBUILD_PLAN.md): states and tooltips that CSS cannot do.
  # Its styles live in liquid-glass.scss and its diff sits on top of review-tools.
  if [ "$APPLY_GLASS" -eq 1 ] && [ "$APPLY_REVIEW_TOOLS" -eq 1 ] && [ -f "$SCRIPT_DIR/ui-rebuild.patch" ]; then
    echo "[UI 3d/5] Applying UI rebuild (save state, empty object list, tooltips, error messages)..."
    git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/ui-rebuild.patch"
    git -C "$STAGE_DIR" apply "$SCRIPT_DIR/ui-rebuild.patch"
  else
    echo "[UI 3d/5] Skipping UI rebuild (needs the theme and review tools)."
  fi

  # Global map: all frames of a 3D job stacked in one world frame, with playback and box IDs.
  # Its button sits in the top bar next to Auto Label, so it applies after the autolabel patch.
  if [ -f "$SCRIPT_DIR/global-map.patch" ]; then
    echo "[UI 3e/5] Applying Global map (stacked point clouds, playback, box IDs)..."
    git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/global-map.patch"
    git -C "$STAGE_DIR" apply "$SCRIPT_DIR/global-map.patch"
  fi

  # VinFast-style annotation tools (docs/BAO_CAO_HE_THONG.md, section 5.2): new code lives in src/vf-tools,
  # vf-tools.patch only wires it into CVAT (menus, top bar, shortcuts, cvat-core). Applied last.
  if [ "$APPLY_VF_TOOLS" -eq 1 ] && [ -d "$SCRIPT_DIR/src/vf-tools" ]; then
    echo "[UI 3f/5] Applying VinFast-style annotation tools..."
    cp -R "$SCRIPT_DIR/src/vf-tools" "$STAGE_DIR/cvat-ui/src/vf-tools"
    if [ -f "$SCRIPT_DIR/vf-tools.patch" ]; then
      git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/vf-tools.patch"
      git -C "$STAGE_DIR" apply "$SCRIPT_DIR/vf-tools.patch"
    fi
  fi

  cp "$SCRIPT_DIR/Dockerfile.cvat-ui" "$STAGE_DIR/Dockerfile.cvat-ui"

  if [ -n "$STAGE_ONLY_DIR" ]; then
    echo "[UI] Staged CVAT UI source ready in $STAGE_DIR (--stage-only)."
    exit 0
  fi

  echo "[UI 5/5] Building UI image $UI_IMAGE_TAG (dashboard URL: $DASHBOARD_URL)..."
  docker build \
    --file "$STAGE_DIR/Dockerfile.cvat-ui" \
    --build-arg "REACT_APP_AUTOLABEL_DASHBOARD_URL=$DASHBOARD_URL" \
    --tag "$UI_IMAGE_TAG" \
    "$STAGE_DIR"
fi

if [ "$BUILD_BACKEND" -eq 1 ]; then
  echo "[Backend] Building image $BACKEND_IMAGE_TAG (TORCH_VARIANT=$TORCH_VARIANT)..."
  docker build \
    --file "$AUTOLABEL_ROOT/Dockerfile.backend" \
    --build-arg "TORCH_VARIANT=$TORCH_VARIANT" \
    --build-arg "TORCH_INDEX_URL=$TORCH_INDEX_URL" \
    --tag "$BACKEND_IMAGE_TAG" \
    "$AUTOLABEL_ROOT"
fi

if [ "$DEPLOY_BRIDGE" -eq 1 ] && [ "$PULL_IMAGES" -eq 0 ]; then
  # Small (no torch), so it is built even with --dev.
  echo "[Bridge] Building image $BRIDGE_IMAGE_TAG..."
  docker build --file "$AUTOLABEL_ROOT/Dockerfile.bridge" --tag "$BRIDGE_IMAGE_TAG" "$AUTOLABEL_ROOT"
fi

if [ "$BUILD_ONLY" -eq 1 ]; then
  echo "--build-only set; skipping docker compose deploy."
  exit 0
fi

COMPOSE_FILES=(-f "$CVAT_DIR/docker-compose.yml" -f "$SCRIPT_DIR/docker-compose.autolabel.yml")
SERVICES=()
if [ "$DEPLOY_UI" -eq 1 ]; then
  SERVICES+=(cvat_ui)
fi
if [ "$DEPLOY_BACKEND" -eq 1 ]; then
  SERVICES+=(cvat_autolabel)
fi
if [ "$DEPLOY_BRIDGE" -eq 1 ]; then
  SERVICES+=(cvat_det2d_bridge)
fi

if [ "$USE_GPU" -eq 1 ]; then
  COMPOSE_FILES+=(-f "$SCRIPT_DIR/docker-compose.autolabel.gpu.yml")
fi

if [ "$USE_DEV" -eq 1 ]; then
  COMPOSE_FILES+=(-f "$SCRIPT_DIR/docker-compose.autolabel.dev.yml")
fi

# Compose reads these when it builds the configuration, not from the container's env_file: take them from .env when
# the shell does not set them, so a server keeps every setting in .env. Only these lines are read; .env is not sourced.
for var in AUTOLABEL_DET2D_BRIDGE_URL AUTOLABEL_COLAB_GPU AUTOLABEL_COLAB_SESSION; do
  if [ -z "${!var:-}" ] && [ -f "$AUTOLABEL_ROOT/.env" ]; then
    value="$(grep -E "^${var}=" "$AUTOLABEL_ROOT/.env" | tail -n 1 | cut -d= -f2- | sed -e 's/^["'\'']//' -e 's/["'\'']$//')" || true
    if [ -n "$value" ]; then export "$var=$value"; fi
  fi
done

export AUTOLABEL_ROOT
export CVAT_AUTOLABEL_UI_IMAGE="$UI_IMAGE_TAG"
export CVAT_AUTOLABEL_BACKEND_IMAGE="$BACKEND_IMAGE_TAG"
export CVAT_AUTOLABEL_BRIDGE_IMAGE="$BRIDGE_IMAGE_TAG"

PULL_SERVICES=("${SERVICES[@]}")
if [ "$PULL_IMAGES" -eq 1 ] && [ "$DEPLOY_BRIDGE" -eq 1 ]; then
  # The bridge image is in the registry only once CI has built it on main. Without it, build it here (small, no
  # torch); if that is not possible either, deploy the rest: Cloud GPU stays off, the CPU path still works.
  PULL_SERVICES=()
  for svc in "${SERVICES[@]}"; do
    [ "$svc" != cvat_det2d_bridge ] && PULL_SERVICES+=("$svc")
  done
  if ! docker compose "${COMPOSE_FILES[@]}" pull cvat_det2d_bridge; then
    echo "[Bridge] $BRIDGE_IMAGE_TAG is not in the registry; building it from this checkout..."
    if ! docker build --file "$AUTOLABEL_ROOT/Dockerfile.bridge" --tag "$BRIDGE_IMAGE_TAG" "$AUTOLABEL_ROOT"; then
      echo "WARNING: could not pull or build $BRIDGE_IMAGE_TAG; deploying without the GPU bridge" \
           "(Cloud GPU stays off)." >&2
      SERVICES=("${PULL_SERVICES[@]}")
    fi
  fi
fi

if [ "$PULL_IMAGES" -eq 1 ]; then
  echo "[Deploy] Pulling ${PULL_SERVICES[*]} from registry..."
  docker compose "${COMPOSE_FILES[@]}" pull "${PULL_SERVICES[@]}"
  echo "[Deploy] Starting ${SERVICES[*]} via Docker Compose..."
  docker compose "${COMPOSE_FILES[@]}" up -d --no-deps "${SERVICES[@]}"
else
  echo "[Deploy] Starting ${SERVICES[*]} via Docker Compose..."
  docker compose "${COMPOSE_FILES[@]}" up -d --no-deps "${SERVICES[@]}"
fi

echo "Done! Services deployed: ${SERVICES[*]}"
