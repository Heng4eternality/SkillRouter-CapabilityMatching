from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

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
    cache_key,
    load_or_encode_pool_chunks,
)
from src.run_chunked_retrieval_fusion import (
    aggregate,
    full_embedding_cache_path,
    parse_float_list,
)


def pool_query_chunks(query_chunk_embs: torch.Tensor, query_chunk_indices: list[list[int]]) -> torch.Tensor:
    pooled = []
    for indices in query_chunk_indices:
        chunk_vecs = query_chunk_embs[indices]
        pooled.append(F.normalize(chunk_vecs.mean(dim=0, keepdim=True), p=2, dim=1).squeeze(0))
    return torch.stack(pooled, dim=0)


def load_cached_pool_chunks(args, tier: str):
    path = Path(args.cache_dir) / f"{tier}_{cache_key(args, tier)}.pt"
    if not path.exists():
        return None
    cached = torch.load(path, map_location="cpu")
    print(f"[cache] loaded {path}")
    return cached["embs"], cached["skill_indices"].to(torch.long)


def select_farthest_representatives(chunk_embs: torch.Tensor, num_reps: int) -> torch.Tensor:
    if len(chunk_embs) <= num_reps:
        return chunk_embs
    centroid = F.normalize(chunk_embs.mean(dim=0, keepdim=True), p=2, dim=1)
    selected = [int(torch.argmax((chunk_embs @ centroid.T).squeeze(1)).item())]
    while len(selected) < num_reps:
        selected_embs = chunk_embs[selected]
        max_sim_to_selected = (chunk_embs @ selected_embs.T).max(dim=1).values
        max_sim_to_selected[selected] = float("inf")
        selected.append(int(torch.argmin(max_sim_to_selected).item()))
    return chunk_embs[selected]


def build_multivector_tensor(
    pool_embs: torch.Tensor,
    pool_chunk_embs: torch.Tensor,
    skill_indices: torch.Tensor,
    num_skills: int,
    num_reps: int,
    include_full: bool,
    include_chunk_mean: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    vectors_by_skill: list[torch.Tensor] = []
    max_vectors = 0
    for skill_idx in range(num_skills):
        pieces = []
        if include_full:
            pieces.append(pool_embs[skill_idx : skill_idx + 1])
        chunk_rows = pool_chunk_embs[skill_indices == skill_idx]
        if len(chunk_rows) > 0:
            if include_chunk_mean:
                pieces.append(F.normalize(chunk_rows.mean(dim=0, keepdim=True), p=2, dim=1))
            pieces.append(select_farthest_representatives(chunk_rows, num_reps))
        skill_vectors = F.normalize(torch.cat(pieces, dim=0), p=2, dim=1)
        vectors_by_skill.append(skill_vectors)
        max_vectors = max(max_vectors, len(skill_vectors))

    dim = pool_embs.shape[1]
    multivectors = torch.zeros((num_skills, max_vectors, dim), dtype=pool_embs.dtype)
    mask = torch.zeros((num_skills, max_vectors), dtype=torch.bool)
    for skill_idx, skill_vectors in enumerate(vectors_by_skill):
        multivectors[skill_idx, : len(skill_vectors)] = skill_vectors
        mask[skill_idx, : len(skill_vectors)] = True
    return multivectors, mask


def score_multivectors(
    query_vec: torch.Tensor,
    multivectors: torch.Tensor,
    mask: torch.Tensor,
    aggregate_mode: str,
    topk_mean: int,
) -> torch.Tensor:
    scores = torch.einsum("d,nvd->nv", query_vec, multivectors)
    scores = scores.masked_fill(~mask, -float("inf"))
    if aggregate_mode == "max":
        return scores.max(dim=1).values
    if aggregate_mode == "mean":
        valid_scores = scores.masked_fill(~mask, 0.0)
        return valid_scores.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    if aggregate_mode == "topk_mean":
        k = min(topk_mean, scores.shape[1])
        top_values = torch.topk(scores, k=k, dim=1).values
        valid = top_values > -float("inf")
        return top_values.masked_fill(~valid, 0.0).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
    raise ValueError(f"Unknown aggregate mode: {aggregate_mode}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate first-stage retrieval with multi-vector skill representations.")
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
    parser.add_argument("--alpha_query_values", default="0,0.5,1")
    parser.add_argument("--num_rep_values", default="1,2,4")
    parser.add_argument("--aggregate_modes", nargs="+", choices=["max", "mean", "topk_mean"], default=["max", "topk_mean"])
    parser.add_argument("--topk_mean", type=int, default=2)
    parser.add_argument("--fusion_lambda_values", default="")
    parser.add_argument("--include_full", action="store_true")
    parser.add_argument("--include_chunk_mean", action="store_true")
    parser.add_argument("--cache_dir", default="outputs/chunk_cache")
    parser.add_argument("--output_dir", default="outputs/multivector_retrieval")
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
    pooled_query_embs = pool_query_chunks(query_chunk_embs, query_chunk_indices)

    alpha_query_values = parse_float_list(args.alpha_query_values)
    num_rep_values = [int(x) for x in parse_float_list(args.num_rep_values)]
    fusion_lambda_values = parse_float_list(args.fusion_lambda_values) if args.fusion_lambda_values else []
    fused_queries = {
        aq: F.normalize((1.0 - aq) * query_embs + aq * pooled_query_embs, p=2, dim=1)
        for aq in alpha_query_values
    }
    configs = [
        (aq, nr, mode, fusion_lambda)
        for aq in alpha_query_values
        for nr in num_rep_values
        for mode in args.aggregate_modes
        for fusion_lambda in ([None] + fusion_lambda_values)
    ]

    summary = {}
    for tier in args.tiers:
        print(f"[tier] {tier}")
        pool = load_jsonl(data_root / TIER_FILES[tier])
        pool_ids = [x["skill_id"] for x in pool]
        pool_id_set = set(pool_ids)
        full_cache = full_embedding_cache_path(args, tier)
        if full_cache.exists():
            print(f"[cache] load {tier} full skill embeddings: {full_cache}")
            pool_embs = torch.load(full_cache, map_location="cpu")
        else:
            pool_texts = [format_skill(x, desc_max=500, body_max=8000) for x in pool]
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

        cached_chunks = load_cached_pool_chunks(args, tier)
        if cached_chunks is None:
            pool_chunk_embs, _chunk_bodies, skill_indices = load_or_encode_pool_chunks(
                args,
                tier,
                pool,
                emb_model,
                emb_tokenizer,
                device,
            )
            skill_indices = skill_indices.to(torch.long)
        else:
            pool_chunk_embs, skill_indices = cached_chunks

        multivector_by_rep = {
            nr: build_multivector_tensor(
                pool_embs,
                pool_chunk_embs,
                skill_indices,
                len(pool_ids),
                nr,
                args.include_full,
                args.include_chunk_mean,
            )
            for nr in num_rep_values
        }

        predictions_by_config: dict[str, dict[str, list[str]]] = {
            (
                f"q{aq:g}_r{nr:g}_{mode}"
                if fusion_lambda is None
                else f"q{aq:g}_r{nr:g}_{mode}_lam{fusion_lambda:g}"
            ): {}
            for aq, nr, mode, fusion_lambda in configs
        }
        metrics_by_config: dict[str, dict[str, list[dict]]] = {
            (
                f"q{aq:g}_r{nr:g}_{mode}"
                if fusion_lambda is None
                else f"q{aq:g}_r{nr:g}_{mode}_lam{fusion_lambda:g}"
            ): {"all": [], "single": [], "multi": []}
            for aq, nr, mode, fusion_lambda in configs
        }

        full_sim_by_alpha = {aq: fused_queries[aq] @ pool_embs.T for aq in alpha_query_values}

        for alpha_query, num_reps, aggregate_mode, fusion_lambda in configs:
            config_name = (
                f"q{alpha_query:g}_r{num_reps:g}_{aggregate_mode}"
                if fusion_lambda is None
                else f"q{alpha_query:g}_r{num_reps:g}_{aggregate_mode}_lam{fusion_lambda:g}"
            )
            multivectors, mask = multivector_by_rep[num_reps]
            multivectors = multivectors.to(device)
            mask = mask.to(device)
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
                tier_relevance = {
                    k: float(v)
                    for k, v in rel_entry.get("relevance", {}).items()
                    if k in pool_id_set
                }

                multivector_scores = score_multivectors(
                    fused_queries[alpha_query][qi].to(device),
                    multivectors,
                    mask,
                    aggregate_mode,
                    args.topk_mean,
                )
                if fusion_lambda is None:
                    scores = multivector_scores
                else:
                    scores = full_sim_by_alpha[alpha_query][qi].to(device) + fusion_lambda * multivector_scores
                _, top_idx = torch.topk(scores, min(args.retrieval_top_k, len(pool_ids)))
                ranked_ids = [pool_ids[idx] for idx in top_idx.cpu().tolist()]
                predictions_by_config[config_name][task_id] = ranked_ids
                metrics = compute_all_metrics(ranked_ids, gt_ids, tier_relevance or None)
                metrics_by_config[config_name]["all"].append(metrics)
                if len(gt_ids) == 1:
                    metrics_by_config[config_name]["single"].append(metrics)
                else:
                    metrics_by_config[config_name]["multi"].append(metrics)
            del multivectors, mask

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
