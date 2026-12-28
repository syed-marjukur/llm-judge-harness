#!/usr/bin/env bash
set -euo pipefail

# Launch an OpenAI-compatible vLLM server tuned for Colab T4/L4/A100/G4 GPUs.
# Usage:
#   bash scripts/run_vllm_server.sh <preset-or-hf-model-id> [port]
#
# Presets (ungated defaults first):
#   qwen2.5-3b       -> Qwen/Qwen2.5-3B-Instruct              (T4 / L4)
#   qwen2.5-7b       -> Qwen/Qwen2.5-7B-Instruct              (L4 / A100)
#   qwen2.5-32b-awq  -> Qwen/Qwen2.5-32B-Instruct-AWQ         (A100 / G4)
#   qwen3-30b-a3b    -> Qwen/Qwen3-30B-A3B-Instruct-2507      (A100 / G4, MoE)
#   llama3.2-3b      -> meta-llama/Llama-3.2-3B-Instruct      (T4 / L4, gated HF_TOKEN)
#   llama3.1-8b      -> meta-llama/Llama-3.1-8B-Instruct      (L4 / A100, gated HF_TOKEN)

TARGET="${1:-qwen2.5-7b}"
PORT="${2:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"

EXTRA_FLAGS=()
case "${TARGET}" in
  qwen2.5-3b)
    MODEL_ID="Qwen/Qwen2.5-3B-Instruct"
    EXTRA_FLAGS+=(--dtype auto)
    ;;
  qwen2.5-7b)
    MODEL_ID="Qwen/Qwen2.5-7B-Instruct"
    EXTRA_FLAGS+=(--dtype auto)
    ;;
  qwen2.5-32b-awq)
    MODEL_ID="Qwen/Qwen2.5-32B-Instruct-AWQ"
    EXTRA_FLAGS+=(--quantization awq_marlin --dtype half)
    ;;
  qwen3-30b-a3b)
    MODEL_ID="Qwen/Qwen3-30B-A3B-Instruct-2507"
    EXTRA_FLAGS+=(--dtype auto)
    ;;
  llama3.2-3b)
    MODEL_ID="meta-llama/Llama-3.2-3B-Instruct"
    EXTRA_FLAGS+=(--dtype auto)
    ;;
  llama3.1-8b)
    MODEL_ID="meta-llama/Llama-3.1-8B-Instruct"
    EXTRA_FLAGS+=(--dtype auto)
    ;;
  *)
    MODEL_ID="${TARGET}"
    EXTRA_FLAGS+=(--dtype auto)
    ;;
esac

echo "Starting vLLM server:"
echo "  model:                  ${MODEL_ID}"
echo "  port:                   ${PORT}"
echo "  max-model-len:          ${MAX_MODEL_LEN}"
echo "  gpu-memory-utilization: ${GPU_MEM_UTIL}"

exec vllm serve "${MODEL_ID}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  "${EXTRA_FLAGS[@]}"
