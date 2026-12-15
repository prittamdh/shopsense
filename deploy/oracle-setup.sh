#!/usr/bin/env bash
# One-time setup on the server (Ubuntu/Oracle Linux, x86 or ARM). Run as your normal user:
#   curl -fsSL https://raw.githubusercontent.com/prittamdh/shopsense/main/deploy/oracle-setup.sh | bash
set -euo pipefail
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
  echo "Docker installed. Log out and back in once, then run this script again."; exit 0
fi
[ -d ~/shopsense ] || git clone https://github.com/prittamdh/shopsense.git ~/shopsense
cd ~/shopsense && git pull -q
[ -f .env ] || { cp deploy/env.example .env; echo "Created ~/shopsense/.env: add your keys there (nano .env), then re-run."; exit 0; }
docker compose up -d --build
echo "Up. Check: curl -s localhost:${SHOPSENSE_PORT:-8010}/health"
echo "Open the port in the instance's security list (or proxy it from nginx/Caddy) to reach it from outside."
