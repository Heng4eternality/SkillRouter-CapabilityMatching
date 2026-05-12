#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data/eval_core}"
BASELINE_RETRIEVAL_DIR="${BASELINE_RETRIEVAL_DIR:-outputs/open_model_eval/retrieval}"
ENCODER_MODEL_OR_PATH="${SKILLROUTER_EMB_MODEL_OR_PATH:-pipizhao/SkillRouter-Embedding-0.6B}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/deepseek_capability_candidate_retrieval}"
CACHE_DIR="${CACHE_DIR:-outputs/deepseek_capability_cache}"

if [[ -z "${DEEPSEEK_API_KEY:-}" && -z "${DEEPSEEK_API_KEY_FILE:-}" ]]; then
  echo "Set DEEPSEEK_API_KEY or DEEPSEEK_API_KEY_FILE before running this script." >&2
  exit 1
fi

python3 -m src.run_llm_capability_candidate_retrieval \
  --llm_provider deepseek \
  --deepseek_api_key_env DEEPSEEK_API_KEY \
  --deepseek_api_key_file "${DEEPSEEK_API_KEY_FILE:-}" \
  --deepseek_model "${DEEPSEEK_MODEL:-deepseek-v4-flash}" \
  --data_root "${DATA_ROOT}" \
  --baseline_retrieval_dir "${BASELINE_RETRIEVAL_DIR}" \
  --encoder_model_or_path "${ENCODER_MODEL_OR_PATH}" \
  --tiers easy hard \
  --candidate_top_k "${CANDIDATE_TOP_K:-50}" \
  --retrieval_top_k "${RETRIEVAL_TOP_K:-50}" \
  --encoder_batch_size "${ENCODER_BATCH_SIZE:-4}" \
  --encoder_max_length "${ENCODER_MAX_LENGTH:-4096}" \
  --deepseek_workers "${DEEPSEEK_WORKERS:-8}" \
  --deepseek_max_tokens "${DEEPSEEK_MAX_TOKENS:-800}" \
  --skill_body_chars "${SKILL_BODY_CHARS:-1200}" \
  --max_caps "${MAX_CAPS:-6}" \
  --alpha_values "${ALPHA_VALUES:-0,0.002,0.005,0.01,0.02,0.03,0.05,0.08,0.1,0.15,0.2}" \
  --score_modes "${SCORE_MODES:-fusion,coverage}" \
  --output_dir "${OUTPUT_DIR}" \
  --cache_dir "${CACHE_DIR}"
