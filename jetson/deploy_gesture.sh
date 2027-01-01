#!/usr/bin/env bash
set -euo pipefail

# Deploy gesture_obs.py + gesture-obs.service to a headless Jetson Orin Nano.
# Usage:
#   ./jetson/deploy_gesture.sh <jetson-user>@<jetson-host>
# Example:
#   ./jetson/deploy_gesture.sh <user>@<jetson-host>.local

TARGET="${1:-${USER}@jetson.local}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="$REPO_ROOT/.env"
MODEL_LOCAL="$HOME/gesture-obs/hand_landmarker.task"
CONFIG_LOCAL="$REPO_ROOT/pointing.config.json"
MODEL_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

if [[ ! -f "$REPO_ROOT/gesture/gesture_obs.py" ]]; then
  echo "Error: $REPO_ROOT/gesture/gesture_obs.py not found." >&2
  exit 1
fi

# Read non-secret defaults and CONTROL_TOKEN from local .env if present
get_env() {
  local key="$1" default="${2:-}"
  if [[ -f "$ENV_FILE" ]]; then
    local val
    val="$(grep -E "^${key}=" "$ENV_FILE" | tail -n 1 | cut -d= -f2- || true)"
    val="${val%\"}" ; val="${val#\"}"
    val="${val%\'}" ; val="${val#\'}"
    if [[ -n "$val" ]]; then
      echo "$val"
      return
    fi
  fi
  echo "$default"
}

PANEL_PORT="$(get_env PANEL_PORT 8765)"
CONTROL_TOKEN="$(get_env CONTROL_TOKEN "")"
GESTURE_ENDING_HOLD="$(get_env GESTURE_ENDING_HOLD 0.8)"
MAC_HOST="$(scutil --get LocalHostName 2>/dev/null || hostname -s).local"
# Detect primary Mac LAN IP as an automatic failover behind mDNS (.local).
MAC_IP="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
SCHEME="http"
CONTROL_URL="${SCHEME}://${MAC_HOST}:${PANEL_PORT}"
if [[ -n "$MAC_IP" ]]; then
  CONTROL_URL="${CONTROL_URL},${SCHEME}://${MAC_IP}:${PANEL_PORT}"
fi

echo "==> Target Jetson : $TARGET"
echo "==> Control URL   : $CONTROL_URL"
echo "==> Creating ~/gesture-obs on Jetson..."
ssh "$TARGET" "mkdir -p ~/gesture-obs ~/.config/systemd/user"

echo "==> Copying gesture_obs.py, gesture_ml.py, and gesture-obs.service..."
scp "$REPO_ROOT/gesture/gesture_obs.py" \
    "$REPO_ROOT/gesture/gesture_ml.py" \
    "$REPO_ROOT/jetson/gesture-obs.service" \
    "${TARGET}:~/gesture-obs/"

GESTURE_CONFIG_ENV=""
if [[ -f "$CONFIG_LOCAL" ]]; then
  echo "==> Copying directional pointing config..."
  scp "$CONFIG_LOCAL" "${TARGET}:~/gesture-obs/gesture_config.json"
  GESTURE_CONFIG_ENV="GESTURE_CONFIG=~/gesture-obs/gesture_config.json"
fi

ML_MODEL_ENV=""
if [[ -f "$REPO_ROOT/gesture/gesture_mlp.json" ]]; then
  echo "==> Copying trained gesture_mlp.json..."
  scp "$REPO_ROOT/gesture/gesture_mlp.json" "${TARGET}:~/gesture-obs/gesture_mlp.json"
  ML_MODEL_ENV="GESTURE_ML_MODEL=~/gesture-obs/gesture_mlp.json"
fi

HAS_LOCAL_MODEL=0
if [[ -f "$MODEL_LOCAL" ]]; then
  echo "==> Copying local hand_landmarker.task..."
  scp "$MODEL_LOCAL" "${TARGET}:~/gesture-obs/hand_landmarker.task"
  HAS_LOCAL_MODEL=1
else
  echo "==> Local hand_landmarker.task not found at $MODEL_LOCAL; will download on Jetson."
fi

echo "==> Writing ~/gesture-obs/.env on Jetson..."
ssh "$TARGET" "cat > ~/gesture-obs/.env" <<EOF
GESTURE_CONTROL_URL=${CONTROL_URL}
CONTROL_TOKEN=${CONTROL_TOKEN}
GESTURE_ENDING_HOLD=${GESTURE_ENDING_HOLD}
GESTURE_SMOOTH_WINDOW=3
GESTURE_DEBUG_PORT=8093
${ML_MODEL_ENV}
${GESTURE_CONFIG_ENV}
CAM_INDEX=0
EOF

echo "==> Setting up Python venv, model, and systemd user service on Jetson..."
ssh "$TARGET" "bash -s" <<EOF
set -euo pipefail
cd ~/gesture-obs

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip
.venv/bin/pip install mediapipe opencv-python-headless obsws-python

if [[ "$HAS_LOCAL_MODEL" -eq 0 && ! -f hand_landmarker.task ]]; then
  curl -L -o hand_landmarker.task "$MODEL_URL"
fi

echo "==> Running quick synthetic benchmark..."
.venv/bin/python gesture_obs.py --benchmark 5 --synthetic || true

cp ~/gesture-obs/gesture-obs.service ~/.config/systemd/user/gesture-obs.service
systemctl --user daemon-reload
systemctl --user enable --now gesture-obs.service
systemctl --user status gesture-obs.service --no-pager -l || true
EOF

echo ""
echo "Done! Two quick one-time checks on the Jetson (require sudo password):"
echo "  ssh $TARGET \"sudo loginctl enable-linger \\\$USER && sudo usermod -aG video \\\$USER\""
echo ""
echo "Watch live logs:"
echo "  ssh $TARGET \"journalctl --user -u gesture-obs.service -f\""
echo ""
echo "Once heartbeats appear in your control panel, disable the local Mac watcher"
echo "by setting GESTURE_ENABLED=0 in $ENV_FILE."
