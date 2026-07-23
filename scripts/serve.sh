#!/usr/bin/env bash
# Launch the clean pi0.5 CFG policy server (GPU box). No RL_Token.
#
# The SERVER needs the (modified) openpi library + jax on the GPU box — see
# docs/02_模型与权重.md. This script runs serve.py inside the openpi uv workspace
# with this repo on PYTHONPATH so `import openpi_rollout` and `import openpi` both resolve.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OPENPI_DIR="${OPENPI_DIR:-/home/pine/openpi}"   # the modified openpi workspace (has cfg_policy + pine_foundry config)
CKPT="${CKPT:-/home/pine/post_training/force_all_45000on199999}"
PORT="${PORT:-8001}"
POLICY_CONFIG="${POLICY_CONFIG:-pine_foundry_rl_a1_0708}"

test -d "${OPENPI_DIR}" || { echo "OPENPI_DIR not found: ${OPENPI_DIR} (set OPENPI_DIR=/path/to/openpi)"; exit 1; }
test -d "${CKPT}/params" || { echo "checkpoint params/ missing: ${CKPT}"; exit 1; }
test -f "${CKPT}/assets/norm_stats.json" || echo "warn: ${CKPT}/assets/norm_stats.json not found (flat-layout fallback will try ${CKPT}/assets)"

cd "${OPENPI_DIR}"
PYTHONPATH="${REPO_DIR}:${PYTHONPATH:-}" \
XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}" \
uv run python -m openpi_rollout.server.serve \
  --checkpoint-dir "${CKPT}" \
  --policy-config "${POLICY_CONFIG}" \
  --port "${PORT}"
