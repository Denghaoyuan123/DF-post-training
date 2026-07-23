#!/usr/bin/env bash
# Create the robot-client Python env (py3.10) for openpi_rollout on a NEW robot host.
# The policy SERVER env is separate (GPU box) — see docs/02_模型与权重.md.
#
# NOTE: pyrealsense2 / ur-rtde / spnav are hardware SDKs. Wheels must match your
# librealsense / UR PolyScope / libspnav versions; if pip wheels fail, install the
# system packages first (see docs/01_环境配置.md).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ENV_DIR="${ENV_DIR:-$HOME/openpi_rollout_env}"
PYTHON="${PYTHON:-python3.10}"

echo ">> creating venv at ${ENV_DIR} with ${PYTHON}"
"${PYTHON}" -m venv "${ENV_DIR}"
# shellcheck disable=SC1091
source "${ENV_DIR}/bin/activate"
python -m pip install -U pip wheel

echo ">> installing openpi_rollout (robot-client) from ${REPO_DIR}"
pip install -e "${REPO_DIR}"

echo ">> sanity: import without hardware"
python - <<'PY'
import openpi_rollout, openpi_client
from openpi_rollout.config import load_config
print("openpi_rollout", openpi_rollout.__version__, "+ vendored openpi_client OK")
PY

cat <<EOF

Done. Robot-client env: ${ENV_DIR}
Next:
  1) System prereqs (docs/01_环境配置.md): spacenavd running, RealSense udev, ffmpeg, UR RTDE/ExternalControl.
  2) cp configs/host.example.yaml configs/host.yaml  &&  edit for this host.
  3) PY=${ENV_DIR}/bin/python  PYTHONPATH=${REPO_DIR}  \\
     ${ENV_DIR}/bin/python scripts/selfcheck.py --config configs/host.yaml
  4) ./scripts/rollout.sh   (PY=${ENV_DIR}/bin/python)
EOF
