#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTOLABEL_ROOT="${AUTOLABEL_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"

CVAT_VERSION="${CVAT_VERSION:-v2.74.1}"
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

VF_PATCH="${VF_PATCH:-}"
USER_SET_UI_IMAGE="${CVAT_AUTOLABEL_UI_IMAGE:-}"
USER_SET_BACKEND_IMAGE="${CVAT_AUTOLABEL_BACKEND_IMAGE:-}"
UI_IMAGE_TAG="${USER_SET_UI_IMAGE:-sual/cvat-ui:${CVAT_VERSION}-autolabel}"
BACKEND_IMAGE_TAG="${USER_SET_BACKEND_IMAGE:-sual/cvat-lidar-3d-backend:latest}"
DASHBOARD_URL="${AUTOLABEL_DASHBOARD_URL:-/autolabel}"
TORCH_VARIANT="${TORCH_VARIANT:-cpu}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"

BUILD_ONLY=0
PULL_IMAGES=0
BUILD_UI=1
BUILD_BACKEND=1
DEPLOY_UI=1
DEPLOY_BACKEND=1
APPLY_VF=0
APPLY_GLASS=1
APPLY_REVIEW_TOOLS=1
APPLY_VF_TOOLS=1
USE_GPU=0
USE_DEV=0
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
    --no-vf)
      APPLY_VF=0
      ;;
    --with-vf)
      APPLY_VF=1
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
  --with-vf           Also apply optional VF_PATCH onto cvat-ui/cvat-canvas3d (disabled by default)
  --no-vf             Skip applying VF_PATCH (default)
  --no-glass          Build without the Liquid Glass theme (users can also open ?glass=off)
  --no-review-tools   Build without the review tools (best-view camera pop-up, review timing log)
  --no-vf-tools       Build without the VinFast-style annotation tools (src/vf-tools + vf-tools.patch)
  --dev               Run the cvat_autolabel sidecar from this checkout: mounts app/ and pose_frustum/
                      (docker-compose.autolabel.dev.yml) and skips the backend image build.
                      After editing Python: docker restart cvat_autolabel
                      Typical use: ./build-and-deploy.sh --backend-only --dev

Environment overrides:
  CVAT_DIR                       Path to CVAT v2.74.1 source & docker-compose.yml
                                 (default: ../cvat, ~/cvat-day2, or auto-cloned to .cvat-upstream)
  CVAT_VERSION                   CVAT upstream git tag to clone (default: v2.74.1)
  CVAT_REPO_URL                  CVAT upstream git URL (default: https://github.com/cvat-ai/cvat.git)
  DOCKERHUB_USERNAME             Docker Hub namespace for --pull (takes precedence over GHCR_OWNER)
  GHCR_OWNER                     GitHub owner/org for --pull GHCR images (default: hungtun)
  VF_PATCH                       Optional path to vf-ego-vehicle.patch
  CVAT_AUTOLABEL_UI_IMAGE        UI image tag override
  CVAT_AUTOLABEL_BACKEND_IMAGE   Backend image tag override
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

  if [ "$APPLY_VF" -eq 1 ] && [ -n "$VF_PATCH" ] && [ -f "$VF_PATCH" ]; then
    echo "[UI 2/5] Applying VF LiDAR 3D overlay patch: $VF_PATCH"
    git -C "$STAGE_DIR" apply --check "$VF_PATCH"
    git -C "$STAGE_DIR" apply "$VF_PATCH"
  elif [ "$APPLY_VF" -eq 1 ]; then
    echo "WARNING: --with-vf set, but VF_PATCH not found (${VF_PATCH:-unset}); skipping." >&2
  else
    echo "[UI 2/5] Skipping VF LiDAR 3D overlay patch (disabled or not found)."
  fi

  echo "[UI 3/5] Applying native Auto Label Drawer UI integration..."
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
    echo "[UI 4/5] Applying 3D Point Cloud Appearance controls patch..."
    if git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/point-cloud-appearance.patch"; then
      git -C "$STAGE_DIR" apply "$SCRIPT_DIR/point-cloud-appearance.patch"
    elif [ "$APPLY_VF" -eq 1 ]; then
      echo "WARNING: point-cloud-appearance.patch conflicts with --with-vf; attempting 3-way apply..." >&2
      git -C "$STAGE_DIR" apply --3way "$SCRIPT_DIR/point-cloud-appearance.patch"
    else
      echo "ERROR: point-cloud-appearance.patch failed to apply." >&2
      exit 1
    fi
  fi

  if [ "$APPLY_GLASS" -eq 1 ]; then
    echo "[UI 4b/5] Applying Mi - CVAT Paper/Lab theme & browser favicon..."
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
    echo "[UI 4b/5] Skipping Liquid Glass theme (--no-glass)."
  fi

  if [ "$APPLY_REVIEW_TOOLS" -eq 1 ]; then
    echo "[UI 4c/5] Applying review tools (best-view camera, review timing log)..."
    cp -R "$SCRIPT_DIR/src/review-log" "$STAGE_DIR/cvat-ui/src/review-log"
    git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/review-tools.patch"
    git -C "$STAGE_DIR" apply "$SCRIPT_DIR/review-tools.patch"
  else
    echo "[UI 4c/5] Skipping review tools (--no-review-tools)."
  fi

  # UI rebuild (docs/UI_REBUILD_PLAN.md): states and tooltips that CSS cannot do.
  # Its styles live in liquid-glass.scss and its diff sits on top of review-tools.
  if [ "$APPLY_GLASS" -eq 1 ] && [ "$APPLY_REVIEW_TOOLS" -eq 1 ] && [ -f "$SCRIPT_DIR/ui-rebuild.patch" ]; then
    echo "[UI 4d/5] Applying UI rebuild (save state, empty object list, tooltips, error messages)..."
    git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/ui-rebuild.patch"
    git -C "$STAGE_DIR" apply "$SCRIPT_DIR/ui-rebuild.patch"
  else
    echo "[UI 4d/5] Skipping UI rebuild (needs the theme and review tools)."
  fi

  # Global map: all frames of a 3D job stacked in one world frame, with playback and box IDs.
  # Its button sits in the top bar next to Auto Label, so it applies after the autolabel patch.
  if [ -f "$SCRIPT_DIR/global-map.patch" ]; then
    echo "[UI 4e/5] Applying Global map (stacked point clouds, playback, box IDs)..."
    git -C "$STAGE_DIR" apply --check "$SCRIPT_DIR/global-map.patch"
    git -C "$STAGE_DIR" apply "$SCRIPT_DIR/global-map.patch"
  fi

  # VinFast-style annotation tools (docs/VINFAST_TOOLS_PLAN.md): new code lives in src/vf-tools,
  # vf-tools.patch only wires it into CVAT (menus, top bar, shortcuts, cvat-core). Applied last.
  if [ "$APPLY_VF_TOOLS" -eq 1 ] && [ -d "$SCRIPT_DIR/src/vf-tools" ]; then
    echo "[UI 4f/5] Applying VinFast-style annotation tools..."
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

if [ "$USE_GPU" -eq 1 ]; then
  COMPOSE_FILES+=(-f "$SCRIPT_DIR/docker-compose.autolabel.gpu.yml")
fi

if [ "$USE_DEV" -eq 1 ]; then
  COMPOSE_FILES+=(-f "$SCRIPT_DIR/docker-compose.autolabel.dev.yml")
fi

POSE_FRUSTUM_HOST_DIR="${AUTOLABEL_POSE_FRUSTUM_HOST_DIR:-}"
if [ -z "$POSE_FRUSTUM_HOST_DIR" ] && [ ! -f "$AUTOLABEL_ROOT/pose_frustum/box_fitting/l_shape_fitter.py" ]; then
  if [ -d "$AUTOLABEL_ROOT/pose-frustum-3d/pose_frustum" ]; then
    POSE_FRUSTUM_HOST_DIR="$AUTOLABEL_ROOT/pose-frustum-3d"
  elif [ -d "$AUTOLABEL_ROOT/../pose-frustum-3d/pose_frustum" ]; then
    POSE_FRUSTUM_HOST_DIR="$(cd "$AUTOLABEL_ROOT/../pose-frustum-3d" && pwd)"
  fi
fi
if [ -n "$POSE_FRUSTUM_HOST_DIR" ] && [ -d "$POSE_FRUSTUM_HOST_DIR" ]; then
  COMPOSE_FILES+=(-f "$SCRIPT_DIR/docker-compose.autolabel.pose-frustum.yml")
  export AUTOLABEL_POSE_FRUSTUM_HOST_DIR="$POSE_FRUSTUM_HOST_DIR"
fi

export AUTOLABEL_ROOT
export CVAT_AUTOLABEL_UI_IMAGE="$UI_IMAGE_TAG"
export CVAT_AUTOLABEL_BACKEND_IMAGE="$BACKEND_IMAGE_TAG"

if [ "$PULL_IMAGES" -eq 1 ]; then
  echo "[Deploy] Pulling ${SERVICES[*]} from registry..."
  docker compose "${COMPOSE_FILES[@]}" pull "${SERVICES[@]}"
  echo "[Deploy] Starting ${SERVICES[*]} via Docker Compose..."
  docker compose "${COMPOSE_FILES[@]}" up -d --no-deps "${SERVICES[@]}"
else
  echo "[Deploy] Starting ${SERVICES[*]} via Docker Compose..."
  docker compose "${COMPOSE_FILES[@]}" up -d --no-deps --pull never "${SERVICES[@]}"
fi

echo "Done! Services deployed: ${SERVICES[*]}"
