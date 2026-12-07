#!/bin/zsh
# LaunchAgent service wrapper for throttlelm (converged Q8 KV + MTP + PLD).
# Execs the OpenAI-compatible server directly so launchd SIGTERM delivers straight to Python.
# Logs startup, health, and HTTP status lines only (never request bodies or message text).
set -euo pipefail

J="${0:A:h:h}"
cd "$J"

# SSD prefix-cache dir and logs dir (created if missing)
mkdir -p "$J/cache_live" "$J/logs"

# Converged Round 7 flags (Q8 KV, MTP depth 4 + coarse head + adaptive depth, PLD draft 5)
export FE_KV_BITS="${FE_KV_BITS:-8}"
export FE_KV_GROUP_SIZE="${FE_KV_GROUP_SIZE:-64}"
export FE_MTP="${FE_MTP:-1}"
export FE_MTP_DEPTH="${FE_MTP_DEPTH:-4}"
export FE_MTP_COARSE_HEAD="${FE_MTP_COARSE_HEAD:-1}"
export FE_MTP_ADAPTIVE_DEPTH="${FE_MTP_ADAPTIVE_DEPTH:-1}"
export FE_PLD="${FE_PLD:-1}"
export FE_PLD_DRAFT_LEN="${FE_PLD_DRAFT_LEN:-5}"
export FE_PLD_KEY_LEN="${FE_PLD_KEY_LEN:-3}"
export FE_SPEC_GATE="${FE_SPEC_GATE:-1}"
export FE_FASTPATH_B1="${FE_FASTPATH_B1:-1}"
export FE_FUSED_KERNELS="${FE_FUSED_KERNELS:-1}"
export FE_BATCH="${FE_BATCH:-1}"
export FE_MAX_BATCH_SIZE="${FE_MAX_BATCH_SIZE:-8}"
export FE_PREFIX_CACHE="${FE_PREFIX_CACHE:-1}"
export FE_SSD_CACHE="${FE_SSD_CACHE:-1}"
export FE_CHUNKED_PREFILL="${FE_CHUNKED_PREFILL:-1}"
export FE_PRIORITY="${FE_PRIORITY:-1}"
export FE_PREFILL_CHUNK="${FE_PREFILL_CHUNK:-2048}"
export FE_BLOCK_SIZE="${FE_BLOCK_SIZE:-256}"
export FE_CHECKPOINT_STRIDE="${FE_CHECKPOINT_STRIDE:-2048}"
export FE_SHORT_PROMPT_THRESHOLD="${FE_SHORT_PROMPT_THRESHOLD:-512}"
export FE_RAM_CACHE_GB="${FE_RAM_CACHE_GB:-4.0}"
export FE_SSD_CACHE_GB="${FE_SSD_CACHE_GB:-16.0}"
export FE_SSD_CACHE_DIR="${FE_SSD_CACHE_DIR:-$J/cache_live}"
export FE_DEFAULT_THINKING="${FE_DEFAULT_THINKING:-0}"
export FE_CONTEXT_LENGTH="${FE_CONTEXT_LENGTH:-32768}"
export FE_VISION="${FE_VISION:-1}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$J/src${PYTHONPATH:+:$PYTHONPATH}"

HOST="${FE_HOST:-127.0.0.1}"
PORT="${FE_PORT:-11234}"
MODEL_DIR="${FE_MODEL_DIR:?set FE_MODEL_DIR to the Flash-V31-map directory}"
MODEL_ID="${FE_MODEL_ID:-Flash-V31-map}"
LOG_FILE="${FE_LOG_FILE:-$J/logs/engine.log}"

exec "${FE_PYTHON:-python3}" -m flash_engine.server \
  --model "$MODEL_DIR" \
  --model-id "$MODEL_ID" \
  --host "$HOST" \
  --port "$PORT" \
  --context-length "$FE_CONTEXT_LENGTH" \
  >> "$LOG_FILE" 2>&1
