#!/usr/bin/env bash
# Launch the robot-client rollout (single process: hardware + inference + teleop + recording).
# Requires a real TTY for keyboard save/success/fail control.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="${CONFIG:-${REPO_DIR}/configs/host.yaml}"
PY="${PY:-python}"   # point at your robot-client venv python, e.g. PY=~/openpi_rollout_env/bin/python

if [[ ! -f "${CONFIG}" ]]; then
  echo "config not found: ${CONFIG}"
  echo "  cp ${REPO_DIR}/configs/host.example.yaml ${CONFIG}   # then edit for this host"
  exit 1
fi

# Robot-client runs in the py3.10 hardware env (pyrealsense2/ur_rtde/spnav + vendored openpi_client).
cd "${REPO_DIR}"
PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}" \
"${PY}" -m openpi_rollout.client.rollout --config "${CONFIG}" "$@"
