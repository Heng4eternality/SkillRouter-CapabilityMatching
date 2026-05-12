from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.common import (
    ensure_dir,
    format_query,
    format_skill,
    get_device,
    load_embedding_model,
    encode_texts,
)
from src.data_io import load_jsonl
from src.metrics import compute_all_metrics
from src.run_chunked_model_eval import (
    TIER_FILES,
    build_query_chunks,
    load_or_encode_pool_chunks,
)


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


def group_chunk_scores(
    query_emb: torch.Tensor,
    pool_chunk_embs: torch.Tensor,
    chunk_index_matrix: torch.Tensor,
    chunk_index_mask: torch.Tensor,
    topk_for_mean: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    chunk_scores = query_emb @ pool_chunk_embs.T
    safe_index_matrix = chunk_index_matrix.clamp(min=0)
    grouped_scores = chunk_scores[safe_index_matrix]
    grouped_scores = grouped_scores.masked_fill(~chunk_index_mask, -float("inf"))
    max_scores = grouped_scores.max(dim=1).values

    if topk_for_mean <= 1:
        return max_scores, max_scores

    k = min(topk_for_mean, grouped_scores.shape[1])
    topk_scores = torch.topk(grouped_scores, k=k, dim=1).values
    valid = topk_scores > -float("inf")
    sums = torch.where(valid, topk_scores, torch.zeros_like(topk_scores)).sum(dim=1)
    counts = valid.sum(dim=1).clamp(min=1)
    mean_topk = sums / counts
    return max_scores, mean_topk


def build_chunk_index_matrix(
    skill_indices: torch.Tensor,
    num_skills: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    chunk_lists: list[list[int]] = [[] for _ in range(num_skills)]
    for chunk_idx, skill_idx in enumerate(skill_indices.tolist()):
        chunk_lists[int(skill_idx)].append(chunk_idx)
    width = max(len(x) for x in chunk_lists)
    index_matrix = torch.full((num_skills, width), -1, dtype=torch.long)
    mask = torch.zeros((num_skills, width), dtype=torch.bool)
    for skill_idx, chunks in enumerate(chunk_lists):
        if not chunks:
            continue
        index_matrix[skill_idx, : len(chunks)] = torch.tensor(chunks, dtype=torch.long)
        mask[skill_idx, : len(chunks)] = True
    return index_matrix, mask


def full_embedding_cache_path(args: argparse.Namespace, tier: str) -> Path:
    fingerprint = hashlib.sha1(
        json.dumps(
            {
                "model": args.encoder_model_or_path,
                "max_length": args.encoder_max_length,
                "skill_chunk_tokens": args.skill_chunk_tokens,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:12]
    return Path(args.cache_dir) / f"{tier}_full_skill_embs_{fingerprint}.pt"


def main():
    parser = argparse.ArgumentParser(description="Evaluate first-stage retrieval with full-skill and chunk-score fusion.")
    parser.add_argument("--data_root", default="data/eval_core")
    parser.add_argument("--encoder_model_or_path", default="pipizhao/SkillRouter-Embedding-0.6B")
    parser.add_argument("--task_mode", choices=["core", "all", "single"], default="core")
    parser.add_argument("--tiers", nargs="+", choices=["easy", "hard"], default=["easy", "hard"])
    parser.add_argument("--retrieval_top_k", type=int, default=50)
    parser.add_argument("--encoder_max_length", type=int, default=4096)
    parser.add_argument("--encoder_batch_size", type=int, default=32)
    parser.add_argument("--skill_chunk_tokens", type=int, default=1200)
    parser.add_argument("--query_chunk_tokens", type=int, default=512)
    parser.add_argument("--chunk_overlap_tokens", type=int, default=80)
    parser.add_argument("--max_chunks_per_skill", type=int, default=8)
    parser.add_argument("--max_chunks_per_query", type=int, default=8)
    parser.add_argument("--topk_chunk_mean", type=int, default=3)
    parser.add_argument("--lambda_max_values", default="0,0.1,0.2,0.3,0.5")
    parser.add_argument("--lambda_mean_values", default="0,0.1,0.2,0.3,0.5")
    parser.add_argument("--cache_dir", default="outputs/chunk_cache")
    parser.add_argument("--output_dir", default="outputs/chunked_retrieval_fusion")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_dir = ensure_dir(args.output_dir)
    pred_dir = ensure_dir(output_dir / "retrieval")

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

    query_texts = [format_query(t["instruction_text"], max_len=2000) for t in filtered_tasks]
    print(f"[encode] {len(query_texts)} full queries")
    query_embs = encode_texts(
        emb_model,
        emb_tokenizer,
        query_texts,
        args.encoder_max_length,
        args.encoder_batch_size,
        device,
    )
    chunk_query_texts, query_chunk_indices = build_query_chunks(
        filtered_tasks,
        emb_tokenizer,
        args.query_chunk_tokens,
        args.chunk_overlap_tokens,
        args.max_chunks_per_query,
    )
    print(f"[encode] {len(chunk_query_texts)} query chunks")
    query_chunk_embs = encode_texts(
        emb_model,
        emb_tokenizer,
        chunk_query_texts,
        args.encoder_max_length,
        args.encoder_batch_size,
        device,
    )

    lambda_max_values = parse_float_list(args.lambda_max_values)
    lambda_mean_values = parse_float_list(args.lambda_mean_values)
    configs = [(lm, lt) for lm in lambda_max_values for lt in lambda_mean_values]
    summary = {}

    for tier in args.tiers:
        print(f"[tier] {tier}")
        pool = load_jsonl(data_root / TIER_FILES[tier])
        pool_ids = [x["skill_id"] for x in pool]
        pool_id_set = set(pool_ids)
        pool_texts = [format_skill(x, desc_max=500, body_max=8000) for x in pool]
        full_cache = full_embedding_cache_path(args, tier)
        if full_cache.exists():
            print(f"[cache] load {tier} full skill embeddings: {full_cache}")
            pool_embs = torch.load(full_cache, map_location="cpu")
        else:
            print(f"[encode] {tier}: {len(pool_texts)} full skills")
            pool_embs = encode_texts(
                emb_model,
                emb_tokenizer,
                pool_texts,
                args.encoder_max_length,
                args.encoder_batch_size,
                device,
            )
            ensure_dir(full_cache.parent)
            torch.save(pool_embs, full_cache)
        pool_chunk_embs, _chunk_bodies, skill_indices = load_or_encode_pool_chunks(
            args,
            tier,
            pool,
            emb_model,
            emb_tokenizer,
            device,
        )
        skill_indices = skill_indices.to(torch.long)
        chunk_index_matrix, chunk_index_mask = build_chunk_index_matrix(skill_indices, len(pool_ids))
        full_sim_matrix = query_embs @ pool_embs.T

        predictions_by_config: dict[str, dict[str, list[str]]] = {
            f"max{lm:g}_mean{lt:g}": {} for lm, lt in configs
        }
        metrics_by_config: dict[str, dict[str, list[dict]]] = {
            f"max{lm:g}_mean{lt:g}": {"all": [], "single": [], "multi": []} for lm, lt in configs
        }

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

            full_scores = full_sim_matrix[qi]
            max_scores_accum = torch.full_like(full_scores, -float("inf"))
            mean_scores_accum = torch.full_like(full_scores, -float("inf"))
            for query_chunk_idx in query_chunk_indices[qi]:
                max_scores, mean_scores = group_chunk_scores(
                    query_chunk_embs[query_chunk_idx],
                    pool_chunk_embs,
                    chunk_index_matrix,
                    chunk_index_mask,
                    args.topk_chunk_mean,
                )
                max_scores_accum = torch.maximum(max_scores_accum, max_scores)
                mean_scores_accum = torch.maximum(mean_scores_accum, mean_scores)

            for lambda_max, lambda_mean in configs:
                config_name = f"max{lambda_max:g}_mean{lambda_mean:g}"
                fused_scores = full_scores + lambda_max * max_scores_accum + lambda_mean * mean_scores_accum
                _, top_idx = torch.topk(fused_scores, min(args.retrieval_top_k, len(pool_ids)))
                ranked_ids = [pool_ids[idx] for idx in top_idx.tolist()]
                predictions_by_config[config_name][task_id] = ranked_ids
                metrics = compute_all_metrics(ranked_ids, gt_ids, tier_relevance or None)
                metrics_by_config[config_name]["all"].append(metrics)
                if len(gt_ids) == 1:
                    metrics_by_config[config_name]["single"].append(metrics)
                else:
                    metrics_by_config[config_name]["multi"].append(metrics)

        tier_summary = {}
        for config_name, metrics_by_stratum in metrics_by_config.items():
            tier_summary[config_name] = {
                k: aggregate(v) for k, v in metrics_by_stratum.items() if v
            }
            config_path = ensure_dir(pred_dir / config_name)
            (config_path / f"{tier}.json").write_text(
                json.dumps(predictions_by_config[config_name], indent=2, ensure_ascii=False)
            )
        summary[tier] = tier_summary

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
