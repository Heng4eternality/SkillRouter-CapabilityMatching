from __future__ import annotations

import argparse
import hashlib
import json
import re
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
)
from src.data_io import load_jsonl
from src.metrics import compute_all_metrics
from src.run_open_model_eval import TIER_FILES


ACTION_PATTERNS = [
    r"\b(parse|read|load|extract|convert|transform|normalize|clean|validate|verify|detect|identify|classify)\b",
    r"\b(compute|calculate|measure|estimate|simulate|model|fit|optimize|tune|rank|search|retrieve|match)\b",
    r"\b(generate|write|save|export|report|summarize|visualize|plot|render|transcribe|translate|dub)\b",
    r"\b(debug|fix|patch|migrate|upgrade|test|benchmark|profile|audit|scan|triage|review)\b",
    r"\b(implement|build|create|design|configure|deploy|package|install|run)\b",
]

SPECIFIC_TERM_PATTERNS = [
    r"\b(?:csv|tsv|json|jsonl|yaml|yml|xml|html|markdown|md|pdf|xlsx|xls|docx|pptx|sqlite|parquet)\b",
    r"\b(?:png|jpg|jpeg|gif|tiff|webp|mp4|mov|mkv|wav|mp3|aac|flac|srt|vtt|stl|obj|ply)\b",
    r"\b(?:python|java|javascript|typescript|scala|rust|go|erlang|lean4|sql|bash|powershell)\b",
    r"\b(?:react|next\.?js|spring boot|hibernate|jackson|maven|gradle|pytest|junit|temporal)\b",
    r"\b(?:ffmpeg|opencv|pillow|pandas|numpy|scipy|sklearn|rdkit|pubchem|qutip|pymatgen|sympy|casadi|ipopt)\b",
    r"\b(?:docker|kubernetes|github actions|travis|ci|ssh|api|rest|graphql|oauth|bgp|dns|tls|cve|cvss)\b",
    r"\b(?:ocr|rag|tf-?idf|pid|nlp|llm|stl|mesh|video|audio|invoice|citation|bibtex|wyckoff)\b",
]

GENERIC_TERMS = {
    "expert",
    "assistant",
    "workflow",
    "guide",
    "mastery",
    "planner",
    "helper",
    "best practices",
    "general",
    "analysis",
    "support",
}


def aggregate(metrics_list: list[dict]) -> dict:
    if not metrics_list:
        return {}
    out = {}
    for key in metrics_list[0]:
        out[key] = float(np.mean([m[key] for m in metrics_list]))
    out["count"] = len(metrics_list)
    return out


def normalize_text(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[/\\][\w./\\-]+", lambda m: " " + Path(m.group(0)).suffix.lstrip(".") + " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    parts = re.split(r"(?:\n\s*[-*]\s+|\n\s*\d+[.)]\s+|[.;]\s+|\n{2,})", text)
    return [normalize_text(x) for x in parts if normalize_text(x)]


def find_specific_terms(text: str) -> list[str]:
    low = text.lower()
    terms: list[str] = []
    for pattern in SPECIFIC_TERM_PATTERNS:
        terms.extend(m.group(0).lower() for m in re.finditer(pattern, low))
    for raw in re.findall(r"\b[A-Za-z][A-Za-z0-9_.+-]{2,}\b", text):
        token = raw.lower()
        if any(ch.isdigit() for ch in token) or any(ch in token for ch in ".+-_"):
            terms.append(token)
    seen = set()
    out = []
    for term in terms:
        term = term.strip(".,:;()[]{}").lower()
        if len(term) < 2 or term in seen:
            continue
        seen.add(term)
        out.append(term)
    return out[:16]


def action_spans(sentence: str) -> list[str]:
    low = sentence.lower()
    spans: list[str] = []
    for pattern in ACTION_PATTERNS:
        for match in re.finditer(pattern, low):
            start = max(0, match.start() - 24)
            end = min(len(sentence), match.end() + 96)
            span = sentence[start:end].strip(" ,.;:-")
            if span:
                spans.append(span)
    return spans


def clean_capability(text: str) -> str:
    text = normalize_text(text)
    text = re.sub(r"^(you need to|then|next|finally|first|step \d+:?)\s+", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip(" -,:;.")
    words = text.split()
    if len(words) > 18:
        text = " ".join(words[:18])
    return text


def dedupe_caps(caps: list[str], max_caps: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for cap in caps:
        cap = clean_capability(cap)
        key = re.sub(r"[^a-z0-9]+", " ", cap.lower()).strip()
        if len(key.split()) < 2 or key in seen:
            continue
        if key in GENERIC_TERMS:
            continue
        seen.add(key)
        out.append(cap)
        if len(out) >= max_caps:
            break
    return out


def extract_rule_capabilities(text: str, max_caps: int) -> list[str]:
    sentences = split_sentences(text)
    caps: list[str] = []

    for sentence in sentences:
        low = sentence.lower()
        if any(re.search(pattern, low) for pattern in ACTION_PATTERNS):
            caps.extend(action_spans(sentence) or [sentence])

    term_caps = []
    terms = find_specific_terms(text)
    for term in terms:
        term_caps.append(f"use or handle {term}")

    caps.extend(term_caps)
    return dedupe_caps(caps, max_caps=max_caps)


def extract_query_capabilities(task: dict, max_caps: int) -> list[str]:
    caps = extract_rule_capabilities(task["instruction_text"], max_caps=max_caps)
    tags = task.get("tags") or []
    for tag in tags:
        tag = str(tag).strip()
        if tag:
            caps.append(f"handle {tag}")
    return dedupe_caps(caps, max_caps=max_caps)


def extract_skill_capabilities(skill: dict, max_caps: int, body_max_chars: int) -> list[str]:
    name = str(skill.get("name") or "")
    desc = skill.get("description") or skill.get("desc") or ""
    if not isinstance(desc, str):
        desc = json.dumps(desc, ensure_ascii=False)
    body = str(skill.get("body") or "")[:body_max_chars]
    seed = f"{name}. {desc}"
    caps = []
    if name:
        caps.append(f"provide {name.replace('-', ' ')} capability")
    caps.extend(extract_rule_capabilities(seed, max_caps=max_caps))
    caps.extend(extract_rule_capabilities(body, max_caps=max_caps))
    return dedupe_caps(caps, max_caps=max_caps)


def cache_path(args: argparse.Namespace, name: str) -> Path:
    payload = {
        "name": name,
        "encoder_model_or_path": str(args.encoder_model_or_path),
        "encoder_max_length": args.encoder_max_length,
        "max_query_caps": args.max_query_caps,
        "max_skill_caps": args.max_skill_caps,
        "skill_cap_body_chars": args.skill_cap_body_chars,
        "version": 1,
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return Path(args.cache_dir) / f"{name}_{digest}.pt"


def parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def encode_capability_groups(
    groups: list[list[str]],
    model,
    tokenizer,
    args: argparse.Namespace,
    device: torch.device,
    prefix_query_instruction: bool,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    flat: list[str] = []
    spans: list[tuple[int, int]] = []
    for caps in groups:
        start = len(flat)
        if not caps:
            caps = [""]
        if prefix_query_instruction:
            flat.extend(f"{QUERY_INSTRUCTION}{cap}" for cap in caps)
        else:
            flat.extend(caps)
        spans.append((start, len(flat)))
    embs = encode_texts(model, tokenizer, flat, args.encoder_max_length, args.encoder_batch_size, device)
    return embs, spans


def build_cap_index_matrix(spans: list[tuple[int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(end - start for start, end in spans)
    index_matrix = torch.full((len(spans), width), -1, dtype=torch.long)
    mask = torch.zeros((len(spans), width), dtype=torch.bool)
    for row, (start, end) in enumerate(spans):
        size = end - start
        index_matrix[row, :size] = torch.arange(start, end, dtype=torch.long)
        mask[row, :size] = True
    return index_matrix, mask


def coverage_scores_for_query(
    query_cap_embs: torch.Tensor,
    skill_cap_embs: torch.Tensor,
    skill_cap_index_matrix: torch.Tensor,
    skill_cap_index_mask: torch.Tensor,
) -> torch.Tensor:
    cap_sims = query_cap_embs @ skill_cap_embs.T
    safe_index = skill_cap_index_matrix.clamp(min=0)
    grouped = cap_sims[:, safe_index]
    grouped = grouped.masked_fill(~skill_cap_index_mask.unsqueeze(0), -float("inf"))
    return grouped.max(dim=2).values.mean(dim=0)


def specificity_scores(cap_groups: list[list[str]]) -> torch.Tensor:
    vals = []
    for caps in cap_groups:
        text = " ".join(caps).lower()
        terms = len(find_specific_terms(text))
        generic = sum(1 for term in GENERIC_TERMS if term in text)
        length = np.mean([len(c.split()) for c in caps]) if caps else 0.0
        vals.append(float(np.log1p(terms) + 0.03 * length - 0.25 * generic))
    arr = np.array(vals, dtype=np.float32)
    if arr.std() > 1e-6:
        arr = (arr - arr.mean()) / arr.std()
    else:
        arr = arr * 0.0
    return torch.tensor(arr, dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description="First-stage retrieval with rule-extracted capability coverage.")
    parser.add_argument("--data_root", default="data/eval_core")
    parser.add_argument("--encoder_model_or_path", default="pipizhao/SkillRouter-Embedding-0.6B")
    parser.add_argument("--task_mode", choices=["core", "all", "single"], default="core")
    parser.add_argument("--tiers", nargs="+", choices=["easy", "hard"], default=["easy", "hard"])
    parser.add_argument("--retrieval_top_k", type=int, default=50)
    parser.add_argument("--encoder_max_length", type=int, default=4096)
    parser.add_argument("--encoder_batch_size", type=int, default=32)
    parser.add_argument("--max_query_caps", type=int, default=10)
    parser.add_argument("--max_skill_caps", type=int, default=6)
    parser.add_argument("--skill_cap_body_chars", type=int, default=1500)
    parser.add_argument("--alpha_values", default="0,0.05,0.1,0.2,0.3,0.5,0.8,1.0")
    parser.add_argument("--beta_values", default="0,0.02,0.05,0.1")
    parser.add_argument("--cache_dir", default="outputs/capability_cache")
    parser.add_argument("--output_dir", default="outputs/rule_capability_retrieval")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_dir = ensure_dir(args.output_dir)
    pred_dir = ensure_dir(output_dir / "retrieval")
    debug_dir = ensure_dir(output_dir / "capabilities")
    ensure_dir(args.cache_dir)

    device = get_device()
    emb_model, emb_tokenizer = load_embedding_model(args.encoder_model_or_path)
    emb_model.to(device).eval()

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

    query_ids = [task["task_id"] for task in filtered_tasks]
    query_texts = [format_query(task["instruction_text"], max_len=2000) for task in filtered_tasks]
    print(f"[encode] {len(query_texts)} full queries")
    query_embs = encode_texts(
        emb_model, emb_tokenizer, query_texts, args.encoder_max_length, args.encoder_batch_size, device
    )

    query_cap_groups = [extract_query_capabilities(task, args.max_query_caps) for task in filtered_tasks]
    (debug_dir / "query_capabilities.json").write_text(
        json.dumps(dict(zip(query_ids, query_cap_groups)), indent=2, ensure_ascii=False)
    )
    print(f"[encode] {sum(len(x) for x in query_cap_groups)} query capabilities")
    query_cap_embs, query_cap_spans = encode_capability_groups(
        query_cap_groups, emb_model, emb_tokenizer, args, device, prefix_query_instruction=True
    )

    alpha_values = parse_float_list(args.alpha_values)
    beta_values = parse_float_list(args.beta_values)
    configs = [(a, b) for a in alpha_values for b in beta_values]
    summary = {}

    for tier in args.tiers:
        print(f"[tier] {tier}")
        pool = load_jsonl(data_root / TIER_FILES[tier])
        pool_ids = [skill["skill_id"] for skill in pool]
        pool_id_set = set(pool_ids)
        pool_texts = [format_skill(skill, desc_max=500, body_max=8000) for skill in pool]
        print(f"[encode] {tier}: {len(pool_texts)} full skills")
        pool_embs = encode_texts(
            emb_model, emb_tokenizer, pool_texts, args.encoder_max_length, args.encoder_batch_size, device
        )
        full_sim_matrix = query_embs @ pool_embs.T

        cap_cache = cache_path(args, f"{tier}_skill_caps")
        if cap_cache.exists():
            print(f"[cache] load {cap_cache}")
            cached = torch.load(cap_cache, map_location="cpu")
            skill_cap_groups = cached["groups"]
            skill_cap_embs = cached["embs"]
            skill_cap_spans = cached["spans"]
        else:
            skill_cap_groups = [
                extract_skill_capabilities(skill, args.max_skill_caps, args.skill_cap_body_chars) for skill in pool
            ]
            print(f"[encode] {tier}: {sum(len(x) for x in skill_cap_groups)} skill capabilities")
            skill_cap_embs, skill_cap_spans = encode_capability_groups(
                skill_cap_groups, emb_model, emb_tokenizer, args, device, prefix_query_instruction=False
            )
            torch.save({"groups": skill_cap_groups, "embs": skill_cap_embs, "spans": skill_cap_spans}, cap_cache)
            print(f"[cache] saved {cap_cache}")
        (debug_dir / f"{tier}_skill_capabilities_sample.json").write_text(
            json.dumps(dict(zip(pool_ids[:200], skill_cap_groups[:200])), indent=2, ensure_ascii=False)
        )

        skill_cap_index_matrix, skill_cap_index_mask = build_cap_index_matrix(skill_cap_spans)
        spec_scores = specificity_scores(skill_cap_groups)
        predictions_by_config: dict[str, dict[str, list[str]]] = {
            f"a{a:g}_b{b:g}": {} for a, b in configs
        }
        metrics_by_config: dict[str, dict[str, list[dict]]] = {
            f"a{a:g}_b{b:g}": {"all": [], "single": [], "multi": []} for a, b in configs
        }
        debug_rows = []

        for qi, task in enumerate(tqdm(filtered_tasks, desc=f"score {tier}")):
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

            q_start, q_end = query_cap_spans[qi]
            coverage_scores = coverage_scores_for_query(
                query_cap_embs[q_start:q_end],
                skill_cap_embs,
                skill_cap_index_matrix,
                skill_cap_index_mask,
            )
            full_scores = full_sim_matrix[qi]

            for alpha, beta in configs:
                config_name = f"a{alpha:g}_b{beta:g}"
                scores = full_scores + alpha * coverage_scores + beta * spec_scores
                _, top_idx = torch.topk(scores, min(args.retrieval_top_k, len(pool_ids)))
                ranked_ids = [pool_ids[idx] for idx in top_idx.tolist()]
                predictions_by_config[config_name][task_id] = ranked_ids
                metrics = compute_all_metrics(ranked_ids, gt_ids, tier_relevance or None)
                metrics_by_config[config_name]["all"].append(metrics)
                if len(gt_ids) == 1:
                    metrics_by_config[config_name]["single"].append(metrics)
                else:
                    metrics_by_config[config_name]["multi"].append(metrics)

            if len(debug_rows) < 50:
                base_idx = int(torch.argmax(full_scores).item())
                cap_idx = int(torch.argmax(coverage_scores).item())
                debug_rows.append(
                    {
                        "task_id": task_id,
                        "query_caps": query_cap_groups[qi],
                        "baseline_top1": pool_ids[base_idx],
                        "coverage_top1": pool_ids[cap_idx],
                        "gt_ids": sorted(gt_ids),
                    }
                )

        tier_summary = {}
        for config_name, metrics_by_stratum in metrics_by_config.items():
            tier_summary[config_name] = {k: aggregate(v) for k, v in metrics_by_stratum.items() if v}
            config_dir = ensure_dir(pred_dir / config_name)
            (config_dir / f"{tier}.json").write_text(
                json.dumps(predictions_by_config[config_name], indent=2, ensure_ascii=False)
            )
        summary[tier] = tier_summary
        (debug_dir / f"{tier}_debug_top1.json").write_text(json.dumps(debug_rows, indent=2, ensure_ascii=False))

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
