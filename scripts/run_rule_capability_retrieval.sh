#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data/eval_core}"
ENCODER_MODEL_OR_PATH="${SKILLROUTER_EMB_MODEL_OR_PATH:-pipizhao/SkillRouter-Embedding-0.6B}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/rule_capability_retrieval}"
CACHE_DIR="${CACHE_DIR:-outputs/capability_cache}"

python3 -m src.run_rule_capability_retrieval \
  --data_root "${DATA_ROOT}" \
  --encoder_model_or_path "${ENCODER_MODEL_OR_PATH}" \
  --tiers easy hard \
  --retrieval_top_k 50 \
  --encoder_batch_size "${ENCODER_BATCH_SIZE:-24}" \
  --encoder_max_length "${ENCODER_MAX_LENGTH:-4096}" \
  --max_query_caps "${MAX_QUERY_CAPS:-10}" \
  --max_skill_caps "${MAX_SKILL_CAPS:-12}" \
  --skill_cap_body_chars "${SKILL_CAP_BODY_CHARS:-5000}" \
  --alpha_values "${ALPHA_VALUES:-0,0.05,0.1,0.2,0.3,0.5,0.8,1.0}" \
  --beta_values "${BETA_VALUES:-0,0.02,0.05,0.1}" \
  --output_dir "${OUTPUT_DIR}" \
  --cache_dir "${CACHE_DIR}"
