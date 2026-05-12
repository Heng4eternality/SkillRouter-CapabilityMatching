# Capability-Aware Retrieval Experiments

This note documents two first-stage retrieval variants built on top of the
released SkillRouter embedding model. Both variants keep the original benchmark
and metrics unchanged, and write normal retrieval prediction files that can be
scored with the existing evaluation scripts.

## Common Setup

Install dependencies and download the evaluation shards as described in the
main README:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_eval_data.sh
```

If using local checkpoints:

```bash
export SKILLROUTER_EMB_MODEL_OR_PATH=/path/to/SkillRouter-Embedding-0.6B
```

All outputs and caches are written under `outputs/`, which is ignored by git.

## Method A: Rule Capability Coverage

Script:

```text
src/run_rule_capability_retrieval.py
```

Wrapper:

```bash
bash scripts/run_rule_capability_retrieval.sh
```

The rule extractor creates short capability phrases from action verbs, concrete
tools, file formats, libraries, protocols, and task tags. It then computes:

```text
coverage(Q, S) = mean_i max_j cos(E(q_cap_i), E(s_cap_j))
score = full_sim + alpha * coverage + beta * specificity
```

Useful knobs:

```bash
ALPHA_VALUES=0,0.05,0.1,0.2,0.3
BETA_VALUES=0
MAX_QUERY_CAPS=10
MAX_SKILL_CAPS=12
SKILL_CAP_BODY_CHARS=5000
bash scripts/run_rule_capability_retrieval.sh
```

The script writes:

```text
outputs/rule_capability_retrieval/summary.json
outputs/rule_capability_retrieval/retrieval/<config>/{easy,hard}.json
outputs/capability_cache/
```

## Method B: DeepSeek Capability Candidate Reranking

Script:

```text
src/run_llm_capability_candidate_retrieval.py
```

Wrapper:

```bash
bash scripts/run_deepseek_capability_candidate_retrieval.sh
```

This variant uses DeepSeek to extract capabilities for each query and for the
baseline top-k candidate skills. It then reranks only those candidates using
vectorized coverage computation:

```text
coverage(Q, S) = mean_i max_j cos(E(q_cap_i), E(s_cap_j))
fusion_score = full_sim + alpha * coverage
coverage_score = coverage
```

The script supports both `fusion` and `coverage` scoring modes:

```bash
export DEEPSEEK_API_KEY=...
export BASELINE_RETRIEVAL_DIR=outputs/open_model_eval/retrieval
export SCORE_MODES=fusion,coverage
bash scripts/run_deepseek_capability_candidate_retrieval.sh
```

To avoid putting secrets in shell history, store the key in a private file:

```bash
read -s -p "DeepSeek API key: " KEY
echo
install -m 600 /dev/null ~/.deepseek_api_key
printf "%s" "$KEY" > ~/.deepseek_api_key
export DEEPSEEK_API_KEY_FILE=~/.deepseek_api_key
bash scripts/run_deepseek_capability_candidate_retrieval.sh
```

Do not commit `.env`, key files, or `outputs/`; these are ignored by `.gitignore`.

Useful knobs:

```bash
DEEPSEEK_MODEL=deepseek-v4-flash
DEEPSEEK_MAX_TOKENS=800
DEEPSEEK_WORKERS=8
CANDIDATE_TOP_K=50
ENCODER_BATCH_SIZE=4
ALPHA_VALUES=0,0.002,0.005,0.01,0.02,0.03,0.05,0.08,0.1
SCORE_MODES=fusion,coverage
bash scripts/run_deepseek_capability_candidate_retrieval.sh
```

The script writes:

```text
outputs/deepseek_capability_candidate_retrieval/summary.json
outputs/deepseek_capability_candidate_retrieval/retrieval/<config>/{easy,hard}.json
outputs/deepseek_capability_cache/
```

DeepSeek extraction is cached as JSONL, so interrupted runs can be resumed
without repeating completed API calls.

## Notes for Reproduction

- `fusion` mode is directly comparable to the original first-stage retrieval,
  because it preserves the baseline full-skill similarity and adds capability
  coverage.
- `coverage` mode ignores full-skill similarity and ranks candidates only by
  capability coverage.
- For full-pool retrieval with DeepSeek capabilities, generate candidates with
  the original embedding baseline first, then apply the candidate reranker. This
  keeps API usage and runtime manageable for the ~80K skill pool.
- Use a small `ENCODER_BATCH_SIZE` on 24-32GB GPUs when encoding many
  capability strings; `4` is conservative for a 32GB RTX 5090.
