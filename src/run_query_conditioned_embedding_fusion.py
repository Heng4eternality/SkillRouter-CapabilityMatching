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
    build_chunk_index_matrix,
    full_embedding_cache_path,
    parse_float_list,
)


def pool_query_chunks(
    query_chunk_embs: torch.Tensor,
    query_chunk_indices: list[list[int]],
) -> torch.Tensor:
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


def query_conditioned_skill_pool(
    query_emb: torch.Tensor,
    pool_chunk_embs: torch.Tensor,
    grouped_chunk_embs: torch.Tensor,
    chunk_index_matrix: torch.Tensor,
    chunk_index_mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    chunk_scores = query_emb @ pool_chunk_embs.T
    grouped_scores = chunk_scores[chunk_index_matrix.clamp(min=0)]
    grouped_scores = grouped_scores.masked_fill(~chunk_index_mask, -float("inf"))
    weights = torch.softmax(grouped_scores / temperature, dim=1)
    weights = weights.masked_fill(~chunk_index_mask, 0.0)
    pooled = (grouped_chunk_embs * weights.unsqueeze(-1)).sum(dim=1)
    return F.normalize(pooled, p=2, dim=1)


def main():
    parser = argparse.ArgumentParser(description="Evaluate first-stage retrieval with query-conditioned skill chunk pooling.")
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
    parser.add_argument("--alpha_skill_values", default="0,0.3,0.5,0.7,1")
    parser.add_argument("--temperature_values", default="0.03,0.07,0.1")
    parser.add_argument("--cache_dir", default="outputs/chunk_cache")
    parser.add_argument("--output_dir", default="outputs/query_conditioned_embedding_fusion")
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
    alpha_skill_values = parse_float_list(args.alpha_skill_values)
    temperature_values = parse_float_list(args.temperature_values)
    fused_queries = {
        aq: F.normalize((1.0 - aq) * query_embs + aq * pooled_query_embs, p=2, dim=1)
        for aq in alpha_query_values
    }
    configs = [(aq, ask, temp) for aq in alpha_query_values for ask in alpha_skill_values for temp in temperature_values]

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

        chunk_index_matrix, chunk_index_mask = build_chunk_index_matrix(skill_indices, len(pool_ids))
        pool_embs = pool_embs.to(device)
        pool_chunk_embs = pool_chunk_embs.to(device)
        chunk_index_matrix = chunk_index_matrix.to(device)
        chunk_index_mask = chunk_index_mask.to(device)
        grouped_chunk_embs = pool_chunk_embs[chunk_index_matrix.clamp(min=0)]

        predictions_by_config: dict[str, dict[str, list[str]]] = {
            f"q{aq:g}_s{ask:g}_t{temp:g}": {} for aq, ask, temp in configs
        }
        metrics_by_config: dict[str, dict[str, list[dict]]] = {
            f"q{aq:g}_s{ask:g}_t{temp:g}": {"all": [], "single": [], "multi": []}
            for aq, ask, temp in configs
        }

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

            conditioned_by_query: dict[tuple[float, float], torch.Tensor] = {}
            for aq in alpha_query_values:
                q = fused_queries[aq][qi].to(device)
                for temp in temperature_values:
                    conditioned_by_query[(aq, temp)] = query_conditioned_skill_pool(
                        q,
                        pool_chunk_embs,
                        grouped_chunk_embs,
                        chunk_index_matrix,
                        chunk_index_mask,
                        temp,
                    )

            for alpha_query, alpha_skill, temperature in configs:
                config_name = f"q{alpha_query:g}_s{alpha_skill:g}_t{temperature:g}"
                query_vec = fused_queries[alpha_query][qi].to(device)
                conditioned_skills = conditioned_by_query[(alpha_query, temperature)]
                fused_skills = F.normalize(
                    (1.0 - alpha_skill) * pool_embs + alpha_skill * conditioned_skills,
                    p=2,
                    dim=1,
                )
                scores = query_vec @ fused_skills.T
                _, top_idx = torch.topk(scores, min(args.retrieval_top_k, len(pool_ids)))
                ranked_ids = [pool_ids[idx] for idx in top_idx.cpu().tolist()]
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
