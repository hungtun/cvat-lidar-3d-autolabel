#!/usr/bin/env bash
set -euo pipefail

# Xac dinh dung user SSH ngay ca khi script duoc chay bang sudo
TARGET_USER="${SUDO_USER:-$USER}"

echo "=== [1/4] Cap nhat he thong & cai cac goi phu thuoc ==="
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends \
  ca-certificates \
  curl \
  gnupg \
  lsb-release

echo "=== [2/4] Cai dat Docker Engine & Docker Compose v2 ==="
if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sudo sh
else
  echo "Docker da duoc cai dat san: $(docker --version)"
fi

if ! docker compose version >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y docker-compose-plugin
fi

echo "=== [3/4] Bat service Docker & cap quyen cho user '${TARGET_USER}' ==="
sudo systemctl enable --now docker
sudo usermod -aG docker "${TARGET_USER}"

echo "=== [4/4] Tao thu muc deploy & phan quyen cho container (UID 1000) ==="
TARGET_HOME="$(getent passwd "${TARGET_USER}" | cut -d: -f6)"
DEPLOY_DIR="${TARGET_HOME}/cvat-lidar-3d-autolabel"

mkdir -p "${DEPLOY_DIR}/weights/clip" "${DEPLOY_DIR}/workspaces"
sudo chown -R 1000:1000 "${DEPLOY_DIR}/weights" "${DEPLOY_DIR}/workspaces"

echo ""
echo "================================================================"
echo "Hoan tat cai dat!"
echo "  - Docker:         $(sudo docker --version)"
echo "  - Docker Compose: $(sudo docker compose version)"
echo "  - Deploy dir:     ${DEPLOY_DIR}"
echo ""
echo "QUAN TRONG: Hay chay 'exit' de thoat SSH roi dang nhap lai"
echo "de user '${TARGET_USER}' nhan quyen group 'docker'."
echo "Sau khi dang nhap lai, kiem tra bang lenh: docker ps"
echo "================================================================"
