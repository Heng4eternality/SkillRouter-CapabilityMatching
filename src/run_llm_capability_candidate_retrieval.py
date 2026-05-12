from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.common import (
    QUERY_INSTRUCTION,
    encode_texts,
    ensure_dir,
    format_query,
    format_skill,
    get_device,
    load_embedding_model,
    load_reranker_model,
)
from src.data_io import load_jsonl
from src.metrics import compute_all_metrics
from src.run_open_model_eval import TIER_FILES


def aggregate(metrics_list: list[dict]) -> dict:
    if not metrics_list:
        return {}
    out = {}
    for key in metrics_list[0]:
        out[key] = float(np.mean([m[key] for m in metrics_list]))
    out["count"] = len(metrics_list)
    return out


def parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def clean_text(text: str, max_chars: int) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def build_query_prompt(text: str) -> str:
    return (
        "You are an information extraction engine. Do not reason. Do not explain.\n"
        "Extract 3 to 8 atomic capabilities required to solve the task.\n"
        "Each capability must be concrete and executable, using verb-object wording.\n"
        "Include tools, file formats, libraries, protocols, algorithms, and validation constraints when present.\n"
        "Avoid broad domains like security, frontend, planning, data analysis, or expert help.\n"
        'Return only this JSON object shape: {"capabilities": ["verb object", "..."]}.\n\n'
        f"Task:\n{clean_text(text, 2200)}\n\nJSON:"
    )


def build_skill_prompt(skill: dict, body_chars: int) -> str:
    desc = skill.get("description") or skill.get("desc") or ""
    if not isinstance(desc, str):
        desc = json.dumps(desc, ensure_ascii=False)
    text = (
        f"Name: {skill.get('name', '')}\n"
        f"Description: {desc}\n"
        f"Body: {clean_text(skill.get('body') or '', body_chars)}"
    )
    return (
        "You are an information extraction engine. Do not reason. Do not explain.\n"
        "Extract 3 to 8 atomic capabilities this skill provides.\n"
        "Focus on concrete actions, tools, file formats, APIs, libraries, algorithms, and validation.\n"
        "Avoid generic claims like expert assistance, best practices, workflow, or general guidance.\n"
        'Return only this JSON object shape: {"capabilities": ["verb object", "..."]}.\n\n'
        f"Skill:\n{clean_text(text, body_chars + 800)}\n\nJSON:"
    )


def parse_capabilities(raw: str, max_caps: int) -> list[str]:
    raw = raw.strip()
    candidates: list[str] = []
    obj_start = raw.find("{")
    obj_end = raw.rfind("}")
    if obj_start >= 0 and obj_end > obj_start:
        try:
            parsed = json.loads(raw[obj_start : obj_end + 1])
            if isinstance(parsed, dict) and isinstance(parsed.get("capabilities"), list):
                candidates = [str(x) for x in parsed["capabilities"]]
        except json.JSONDecodeError:
            candidates = []
    start = raw.find("[")
    end = raw.rfind("]")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, list):
                candidates = [str(x) for x in parsed]
        except json.JSONDecodeError:
            candidates = []
    if not candidates:
        lines = re.split(r"[\n;]+", raw)
        for line in lines:
            line = re.sub(r"^\s*[-*\d.)]+\s*", "", line).strip(" \"',")
            if line:
                candidates.append(line)

    out: list[str] = []
    seen: set[str] = set()
    for cap in candidates:
        cap = re.sub(r"\s+", " ", cap).strip(" -,:;.\"'")
        key = re.sub(r"[^a-z0-9]+", " ", cap.lower()).strip()
        if len(key.split()) < 2 or key in seen:
            continue
        seen.add(key)
        out.append(cap)
        if len(out) >= max_caps:
            break
    return out or ["identify relevant task capability"]


def call_deepseek_api(prompt: str, args: argparse.Namespace) -> str:
    api_key = os.environ.get(args.deepseek_api_key_env)
    if not api_key and args.deepseek_api_key_file:
        key_path = Path(args.deepseek_api_key_file)
        if key_path.exists():
            api_key = key_path.read_text(encoding="utf-8").strip()
    if not api_key:
        raise RuntimeError(f"Missing API key env var: {args.deepseek_api_key_env}")
    payload = {
        "model": args.deepseek_model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You extract concrete capabilities. Return strict JSON only. "
                    "No markdown, no reasoning, no prose."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": args.deepseek_max_tokens,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        args.deepseek_base_url,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    last_error: Exception | None = None
    for attempt in range(args.deepseek_retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=args.deepseek_timeout) as response:
                body = response.read().decode("utf-8")
            parsed = json.loads(body)
            return parsed["choices"][0]["message"]["content"]
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
            last_error = exc
            sleep = min(20.0, 1.5 * (2**attempt))
            time.sleep(sleep)
    raise RuntimeError(f"DeepSeek API call failed after retries: {last_error}")


def generate_capabilities_deepseek(
    prompts: list[str],
    max_caps: int,
    args: argparse.Namespace,
) -> list[list[str]]:
    results: list[list[str] | None] = [None] * len(prompts)
    with ThreadPoolExecutor(max_workers=args.deepseek_workers) as executor:
        future_to_idx = {
            executor.submit(call_deepseek_api, prompt, args): idx for idx, prompt in enumerate(prompts)
        }
        for future in tqdm(as_completed(future_to_idx), total=len(future_to_idx), desc="deepseek extract"):
            idx = future_to_idx[future]
            raw = future.result()
            results[idx] = parse_capabilities(raw, max_caps)
    return [x if x is not None else ["identify relevant task capability"] for x in results]


def load_json_cache(path: Path) -> dict[str, list[str]]:
    if not path.exists():
        return {}
    cache: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            cache[item["id"]] = item["capabilities"]
    return cache


def append_cache(path: Path, key: str, caps: list[str]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"id": key, "capabilities": caps}, ensure_ascii=False) + "\n")


def generate_capabilities(
    model,
    tokenizer,
    prompts: list[str],
    max_caps: int,
    max_input_tokens: int,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
) -> list[list[str]]:
    all_caps: list[list[str]] = []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for start in tqdm(range(0, len(prompts), batch_size), desc="llm extract"):
        batch_prompts = prompts[start : start + batch_size]
        messages_batch = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            if getattr(tokenizer, "chat_template", None)
            else prompt
            for prompt in batch_prompts
        ]
        encoded = tokenizer(
            messages_batch,
            padding=True,
            truncation=True,
            max_length=max_input_tokens,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        input_len = encoded["input_ids"].shape[1]
        decoded = tokenizer.batch_decode(generated[:, input_len:], skip_special_tokens=True)
        all_caps.extend(parse_capabilities(text, max_caps) for text in decoded)
    return all_caps


def get_or_generate_caps(
    ids: list[str],
    prompts: list[str],
    cache_path: Path,
    model,
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
) -> list[list[str]]:
    cache = load_json_cache(cache_path)
    missing_ids = []
    missing_prompts = []
    for key, prompt in zip(ids, prompts):
        if key not in cache:
            missing_ids.append(key)
            missing_prompts.append(prompt)
    if missing_ids:
        ensure_dir(cache_path.parent)
        if args.llm_provider == "deepseek":
            caps_list = generate_capabilities_deepseek(missing_prompts, args.max_caps, args)
        else:
            caps_list = generate_capabilities(
                model,
                tokenizer,
                missing_prompts,
                args.max_caps,
                args.llm_max_input_tokens,
                args.llm_max_new_tokens,
                args.llm_batch_size,
                device,
            )
        for key, caps in zip(missing_ids, caps_list):
            cache[key] = caps
            append_cache(cache_path, key, caps)
    return [cache[key] for key in ids]


def encode_groups(
    groups: list[list[str]],
    model,
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
    query_prefix: bool,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    flat: list[str] = []
    spans: list[tuple[int, int]] = []
    for caps in groups:
        start = len(flat)
        texts = caps or ["identify relevant task capability"]
        if query_prefix:
            flat.extend(f"{QUERY_INSTRUCTION}{cap}" for cap in texts)
        else:
            flat.extend(texts)
        spans.append((start, len(flat)))
    embs = encode_texts(model, tokenizer, flat, args.encoder_max_length, args.encoder_batch_size, device)
    return embs, spans


def build_index_matrix(spans: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(end - start for start, end in spans)
    index = torch.full((len(spans), width), -1, dtype=torch.long)
    mask = torch.zeros((len(spans), width), dtype=torch.bool)
    for row, (start, end) in enumerate(spans):
        size = end - start
        index[row, :size] = torch.arange(start, end, dtype=torch.long)
        mask[row, :size] = True
    return index, mask


def coverage_matrix(
    query_cap_embs: torch.Tensor,
    query_spans: list[tuple[int, int]],
    skill_cap_embs: torch.Tensor,
    skill_index: torch.Tensor,
    skill_mask: torch.Tensor,
) -> torch.Tensor:
    rows = []
    safe_index = skill_index.clamp(min=0)
    grouped_mask = skill_mask.unsqueeze(0)
    for q_start, q_end in tqdm(query_spans, desc="coverage"):
        sims = query_cap_embs[q_start:q_end] @ skill_cap_embs.T
        grouped = sims[:, safe_index].masked_fill(~grouped_mask, -float("inf"))
        rows.append(grouped.max(dim=2).values.mean(dim=0))
    return torch.stack(rows, dim=0)


def main():
    parser = argparse.ArgumentParser(description="Candidate reranking with LLM-extracted capability coverage.")
    parser.add_argument("--data_root", default="data/eval_core")
    parser.add_argument("--baseline_retrieval_dir", default="outputs/open_model_eval_5090/retrieval")
    parser.add_argument("--encoder_model_or_path", default="pipizhao/SkillRouter-Embedding-0.6B")
    parser.add_argument("--llm_model_or_path", default="pipizhao/SkillRouter-Reranker-0.6B")
    parser.add_argument("--llm_provider", choices=["deepseek", "local"], default="deepseek")
    parser.add_argument("--task_mode", choices=["core", "all", "single"], default="core")
    parser.add_argument("--tiers", nargs="+", choices=["easy", "hard"], default=["easy", "hard"])
    parser.add_argument("--candidate_top_k", type=int, default=50)
    parser.add_argument("--retrieval_top_k", type=int, default=50)
    parser.add_argument("--encoder_max_length", type=int, default=4096)
    parser.add_argument("--encoder_batch_size", type=int, default=32)
    parser.add_argument("--llm_batch_size", type=int, default=8)
    parser.add_argument("--llm_max_input_tokens", type=int, default=1536)
    parser.add_argument("--llm_max_new_tokens", type=int, default=96)
    parser.add_argument("--deepseek_api_key_env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--deepseek_api_key_file", default="")
    parser.add_argument("--deepseek_base_url", default="https://api.deepseek.com/chat/completions")
    parser.add_argument("--deepseek_model", default="deepseek-chat")
    parser.add_argument("--deepseek_max_tokens", type=int, default=180)
    parser.add_argument("--deepseek_workers", type=int, default=8)
    parser.add_argument("--deepseek_timeout", type=int, default=60)
    parser.add_argument("--deepseek_retries", type=int, default=4)
    parser.add_argument("--skill_body_chars", type=int, default=1600)
    parser.add_argument("--max_caps", type=int, default=8)
    parser.add_argument("--alpha_values", default="0,0.05,0.1,0.2,0.3,0.5,0.8,1.0")
    parser.add_argument("--score_modes", default="fusion", help="Comma separated: fusion,coverage")
    parser.add_argument("--cache_dir", default="outputs/llm_capability_cache")
    parser.add_argument("--output_dir", default="outputs/llm_capability_candidate_retrieval")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    baseline_dir = Path(args.baseline_retrieval_dir)
    output_dir = ensure_dir(args.output_dir)
    pred_dir = ensure_dir(output_dir / "retrieval")
    debug_dir = ensure_dir(output_dir / "capabilities")
    cache_dir = ensure_dir(args.cache_dir)

    device = get_device()
    emb_model, emb_tokenizer = load_embedding_model(args.encoder_model_or_path)
    emb_model.to(device).eval()
    llm_model = None
    llm_tokenizer = None
    if args.llm_provider == "local":
        llm_model, llm_tokenizer = load_reranker_model(args.llm_model_or_path)
        llm_model.to(device).eval()
    elif not os.environ.get(args.deepseek_api_key_env):
        key_file_ok = bool(args.deepseek_api_key_file and Path(args.deepseek_api_key_file).exists())
        if not key_file_ok:
            raise SystemExit(f"Missing API key env var: {args.deepseek_api_key_env}")

    tasks = load_jsonl(data_root / "tasks.jsonl")
    relevance = json.loads((data_root / "relevance.json").read_text())
    filtered_tasks = []
    for task in tasks:
        rel_entry = relevance.get(task["task_id"], {})
        task_type = rel_entry.get("task_type")
        if args.task_mode == "core" and task_type == "generic_only":
            continue
        if args.task_mode == "single":
            gt_ids = set(rel_entry.get("gt_skill_ids", []))
            if len(gt_ids) != 1:
                continue
        filtered_tasks.append(task)
    task_ids = [task["task_id"] for task in filtered_tasks]

    query_texts = [format_query(task["instruction_text"], max_len=2000) for task in filtered_tasks]
    query_embs = encode_texts(
        emb_model, emb_tokenizer, query_texts, args.encoder_max_length, args.encoder_batch_size, device
    )
    query_prompts = [build_query_prompt(task["instruction_text"]) for task in filtered_tasks]
    query_caps = get_or_generate_caps(
        task_ids,
        query_prompts,
        cache_dir / "query_caps.jsonl",
        llm_model,
        llm_tokenizer,
        args,
        device,
    )
    (debug_dir / "query_capabilities.json").write_text(
        json.dumps(dict(zip(task_ids, query_caps)), indent=2, ensure_ascii=False)
    )
    query_cap_embs, query_cap_spans = encode_groups(
        query_caps, emb_model, emb_tokenizer, args, device, query_prefix=True
    )

    alpha_values = parse_float_list(args.alpha_values)
    score_modes = [x.strip() for x in args.score_modes.split(",") if x.strip()]
    unknown_modes = set(score_modes) - {"fusion", "coverage"}
    if unknown_modes:
        raise SystemExit(f"Unknown score_modes: {sorted(unknown_modes)}")
    summary = {}
    for tier in args.tiers:
        print(f"[tier] {tier}")
        pool = load_jsonl(data_root / TIER_FILES[tier])
        pool_by_id = {skill["skill_id"]: skill for skill in pool}
        pool_ids = [skill["skill_id"] for skill in pool]
        pool_id_set = set(pool_ids)
        pool_index = {skill_id: idx for idx, skill_id in enumerate(pool_ids)}

        baseline_predictions = json.loads((baseline_dir / f"{tier}.json").read_text())
        candidate_ids: list[str] = []
        seen: set[str] = set()
        candidates_by_task: dict[str, list[str]] = {}
        for task_id in task_ids:
            ids = [sid for sid in baseline_predictions[task_id][: args.candidate_top_k] if sid in pool_id_set]
            candidates_by_task[task_id] = ids
            for sid in ids:
                if sid not in seen:
                    seen.add(sid)
                    candidate_ids.append(sid)
        print(f"[tier] {tier}: {len(candidate_ids)} unique candidates from top{args.candidate_top_k}")

        candidate_skills = [pool_by_id[sid] for sid in candidate_ids]
        skill_prompts = [build_skill_prompt(skill, args.skill_body_chars) for skill in candidate_skills]
        skill_caps = get_or_generate_caps(
            [f"{tier}:{sid}" for sid in candidate_ids],
            skill_prompts,
            cache_dir / f"{tier}_skill_caps_top{args.candidate_top_k}.jsonl",
            llm_model,
            llm_tokenizer,
            args,
            device,
        )
        (debug_dir / f"{tier}_skill_capabilities_sample.json").write_text(
            json.dumps(dict(zip(candidate_ids[:200], skill_caps[:200])), indent=2, ensure_ascii=False)
        )

        if "fusion" in score_modes:
            candidate_texts = [format_skill(skill, desc_max=500, body_max=8000) for skill in candidate_skills]
            candidate_embs = encode_texts(
                emb_model, emb_tokenizer, candidate_texts, args.encoder_max_length, args.encoder_batch_size, device
            )
            full_sim = query_embs @ candidate_embs.T
        else:
            full_sim = None
        skill_cap_embs, skill_cap_spans = encode_groups(
            skill_caps, emb_model, emb_tokenizer, args, device, query_prefix=False
        )
        skill_index, skill_mask = build_index_matrix(skill_cap_spans)
        cap_coverage = coverage_matrix(query_cap_embs, query_cap_spans, skill_cap_embs, skill_index, skill_mask)

        metrics_by_config = {}
        predictions_by_config: dict[str, dict[str, list[str]]] = {}
        if "coverage" in score_modes:
            metrics_by_config["coverage"] = {"all": [], "single": [], "multi": []}
            predictions_by_config["coverage"] = {}
        if "fusion" in score_modes:
            for alpha in alpha_values:
                metrics_by_config[f"a{alpha:g}"] = {"all": [], "single": [], "multi": []}
                predictions_by_config[f"a{alpha:g}"] = {}

        for qi, task in enumerate(filtered_tasks):
            task_id = task["task_id"]
            rel_entry = relevance[task_id]
            if args.task_mode == "core":
                gt_ids = set(rel_entry.get("core_gt_ids", rel_entry.get("gt_skill_ids", [])))
            else:
                gt_ids = set(rel_entry.get("gt_skill_ids", []))
            gt_ids = gt_ids & pool_id_set
            if not gt_ids:
                continue
            tier_relevance = {k: float(v) for k, v in rel_entry.get("relevance", {}).items() if k in pool_id_set}
            candidate_positions = torch.tensor([candidate_ids.index(sid) for sid in candidates_by_task[task_id]])

            score_items = []
            if "coverage" in score_modes:
                score_items.append(("coverage", cap_coverage[qi, candidate_positions]))
            if "fusion" in score_modes:
                assert full_sim is not None
                for alpha in alpha_values:
                    score_items.append((f"a{alpha:g}", full_sim[qi, candidate_positions] + alpha * cap_coverage[qi, candidate_positions]))

            for config_name, scores in score_items:
                order = torch.argsort(scores, descending=True)
                ranked = [candidates_by_task[task_id][idx] for idx in order.tolist()]
                ranked = ranked[: args.retrieval_top_k]
                predictions_by_config[config_name][task_id] = ranked
                metrics = compute_all_metrics(ranked, gt_ids, tier_relevance or None)
                metrics_by_config[config_name]["all"].append(metrics)
                if len(gt_ids) == 1:
                    metrics_by_config[config_name]["single"].append(metrics)
                else:
                    metrics_by_config[config_name]["multi"].append(metrics)

        tier_summary = {}
        for config_name, metrics_by_stratum in metrics_by_config.items():
            tier_summary[config_name] = {k: aggregate(v) for k, v in metrics_by_stratum.items() if v}
            cfg_dir = ensure_dir(pred_dir / config_name)
            (cfg_dir / f"{tier}.json").write_text(
                json.dumps(predictions_by_config[config_name], indent=2, ensure_ascii=False)
            )
        summary[tier] = tier_summary

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
