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
)


def parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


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


def build_chunk_position_matrix(skill_indices: torch.Tensor, num_skills: int) -> tuple[torch.Tensor, torch.Tensor]:
    chunk_index_matrix, mask = build_chunk_index_matrix(skill_indices, num_skills)
    positions = torch.zeros_like(chunk_index_matrix, dtype=torch.float32)
    for skill_idx in range(num_skills):
        count = int(mask[skill_idx].sum().item())
        if count:
            positions[skill_idx, :count] = torch.arange(count, dtype=torch.float32)
    return positions, mask


def group_chunk_features(
    query_vec: torch.Tensor,
    pool_chunk_embs: torch.Tensor,
    chunk_index_matrix: torch.Tensor,
    chunk_mask: torch.Tensor,
    chunk_positions: torch.Tensor,
) -> torch.Tensor:
    chunk_scores = query_vec @ pool_chunk_embs.T
    grouped = chunk_scores[chunk_index_matrix.clamp(min=0)]
    grouped = grouped.masked_fill(~chunk_mask, -float("inf"))

    max_scores, best_pos = grouped.max(dim=1)
    valid = grouped > -float("inf")
    filled = grouped.masked_fill(~valid, 0.0)
    counts = valid.sum(dim=1).clamp(min=1)
    mean_scores = filled.sum(dim=1) / counts
    std_scores = (((filled - mean_scores.unsqueeze(1)) ** 2) * valid).sum(dim=1).div(counts).sqrt()

    top3 = torch.topk(grouped, k=min(3, grouped.shape[1]), dim=1).values
    top5 = torch.topk(grouped, k=min(5, grouped.shape[1]), dim=1).values
    top3_valid = top3 > -float("inf")
    top5_valid = top5 > -float("inf")
    top3_mean = top3.masked_fill(~top3_valid, 0.0).sum(dim=1) / top3_valid.sum(dim=1).clamp(min=1)
    top5_mean = top5.masked_fill(~top5_valid, 0.0).sum(dim=1) / top5_valid.sum(dim=1).clamp(min=1)

    logsumexp = torch.logsumexp(grouped, dim=1)
    best_chunk_position = chunk_positions.gather(1, best_pos.unsqueeze(1)).squeeze(1)
    best_chunk_position = best_chunk_position / counts.float().clamp(min=1)
    num_chunks = counts.float().log1p()

    return torch.stack(
        [
            max_scores,
            top3_mean,
            top5_mean,
            logsumexp,
            std_scores,
            best_chunk_position,
            num_chunks,
        ],
        dim=1,
    )


def compute_features_for_tier(
    args,
    tier: str,
    pool: list[dict],
    query_embs: torch.Tensor,
    pooled_query_embs: torch.Tensor,
    query_chunk_embs: torch.Tensor,
    query_chunk_indices: list[list[int]],
    emb_model,
    emb_tokenizer,
    device: torch.device,
) -> tuple[torch.Tensor, list[str]]:
    cache_dir = ensure_dir(ensure_dir(args.output_dir) / "feature_cache")
    feature_cache = cache_dir / f"{tier}_features.pt"
    pool_ids = [x["skill_id"] for x in pool]
    if feature_cache.exists():
        cached = torch.load(feature_cache, map_location="cpu")
        if cached.get("pool_ids") == pool_ids:
            print(f"[cache] load features: {feature_cache}")
            return cached["features"], pool_ids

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

    num_skills = len(pool_ids)
    chunk_index_matrix, chunk_mask = build_chunk_index_matrix(skill_indices, num_skills)
    chunk_positions, _ = build_chunk_position_matrix(skill_indices, num_skills)

    full_sim = query_embs @ pool_embs.T
    pooled_query_full_sim = pooled_query_embs @ pool_embs.T
    all_features = []
    for qi, chunk_indices in enumerate(query_chunk_indices):
        chunk_feature_accum = None
        for query_chunk_idx in chunk_indices:
            chunk_features = group_chunk_features(
                query_chunk_embs[query_chunk_idx],
                pool_chunk_embs,
                chunk_index_matrix,
                chunk_mask,
                chunk_positions,
            )
            if chunk_feature_accum is None:
                chunk_feature_accum = chunk_features
            else:
                # Use max across query chunks for score-like features; keep the strongest evidence.
                chunk_feature_accum[:, :5] = torch.maximum(chunk_feature_accum[:, :5], chunk_features[:, :5])
                chunk_feature_accum[:, 5:] = chunk_features[:, 5:]
        features = torch.cat(
            [
                full_sim[qi].unsqueeze(1),
                pooled_query_full_sim[qi].unsqueeze(1),
                chunk_feature_accum,
            ],
            dim=1,
        )
        all_features.append(features)
    feature_tensor = torch.stack(all_features, dim=0).float()
    torch.save({"features": feature_tensor, "pool_ids": pool_ids}, feature_cache)
    print(f"[cache] saved features: {feature_cache}")
    return feature_tensor, pool_ids


def zscore_rows(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True).clamp(min=1e-6)
    return (x - mean) / std


def train_logistic_ranker(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    epochs: int,
    lr: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp(min=1e-6)
    x = (train_x - mean) / std
    y = train_y.float()
    weights = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    pos_weight = ((len(y) - y.sum()) / y.sum().clamp(min=1)).clamp(min=1.0, max=100.0)
    opt = torch.optim.Adam([weights, bias], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        logits = x @ weights + bias
        loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
        loss.backward()
        opt.step()
    params = torch.cat([weights.detach(), bias.detach().view(1)])
    stats = torch.cat([mean.squeeze(0), std.squeeze(0)])
    return params, stats


def apply_logistic_ranker(x: torch.Tensor, params: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    dim = x.shape[1]
    weights = params[:dim]
    bias = params[dim]
    mean = stats[:dim]
    std = stats[dim:].clamp(min=1e-6)
    return ((x - mean) / std) @ weights + bias


def main():
    parser = argparse.ArgumentParser(description="Evaluate feature-level fusion rankers for first-stage retrieval.")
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
    parser.add_argument("--candidate_top_n", type=int, default=200)
    parser.add_argument("--logreg_epochs", type=int, default=80)
    parser.add_argument("--logreg_lr", type=float, default=0.05)
    parser.add_argument("--heuristic_lambdas", default="0.05,0.1,0.2,0.3,0.5")
    parser.add_argument("--cache_dir", default="outputs/chunk_cache")
    parser.add_argument("--output_dir", default="outputs/feature_fusion_ranker")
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

    heuristic_lambdas = parse_float_list(args.heuristic_lambdas)
    summary = {}
    for tier in args.tiers:
        print(f"[tier] {tier}")
        pool = load_jsonl(data_root / TIER_FILES[tier])
        features, pool_ids = compute_features_for_tier(
            args,
            tier,
            pool,
            query_embs,
            pooled_query_embs,
            query_chunk_embs,
            query_chunk_indices,
            emb_model,
            emb_tokenizer,
            device,
        )
        pool_id_set = set(pool_ids)
        task_gt_indices: list[set[int]] = []
        task_rel_maps = []
        for task in filtered_tasks:
            rel_entry = relevance[task["task_id"]]
            if args.task_mode == "core":
                gt_ids = set(rel_entry.get("core_gt_ids", rel_entry.get("gt_skill_ids", [])))
            else:
                gt_ids = set(rel_entry.get("gt_skill_ids", []))
            gt_ids = gt_ids & pool_id_set
            task_gt_indices.append({pool_ids.index(skill_id) for skill_id in gt_ids})
            task_rel_maps.append({k: float(v) for k, v in rel_entry.get("relevance", {}).items() if k in pool_id_set})

        configs: dict[str, torch.Tensor] = {}
        full_scores = features[:, :, 0]
        configs["full_baseline"] = full_scores
        z = zscore_rows(features)
        chunk_combo = z[:, :, 2] + z[:, :, 3] + z[:, :, 4] + z[:, :, 5] - 0.2 * z[:, :, 6]
        for lam in heuristic_lambdas:
            configs[f"heuristic_lam{lam:g}"] = full_scores + lam * chunk_combo
        configs["pooled_query_full"] = features[:, :, 1]

        # Leave-one-query-out logistic ranker. Train only on union top-N candidates from other queries.
        cv_scores = torch.empty_like(full_scores)
        for heldout in range(len(filtered_tasks)):
            train_rows = []
            train_labels = []
            for qi in range(len(filtered_tasks)):
                if qi == heldout:
                    continue
                candidate_idx = set()
                for feature_col in [0, 2, 3, 5]:
                    _, idx = torch.topk(features[qi, :, feature_col], min(args.candidate_top_n, features.shape[1]))
                    candidate_idx.update(idx.tolist())
                candidate_idx.update(task_gt_indices[qi])
                idx_tensor = torch.tensor(sorted(candidate_idx), dtype=torch.long)
                labels = torch.zeros(len(idx_tensor), dtype=torch.float32)
                gt = task_gt_indices[qi]
                for row_pos, skill_idx in enumerate(idx_tensor.tolist()):
                    labels[row_pos] = 1.0 if skill_idx in gt else 0.0
                if labels.sum() == 0:
                    continue
                train_rows.append(features[qi, idx_tensor])
                train_labels.append(labels)
            train_x = torch.cat(train_rows, dim=0)
            train_y = torch.cat(train_labels, dim=0)
            params, stats = train_logistic_ranker(train_x, train_y, args.logreg_epochs, args.logreg_lr)
            cv_scores[heldout] = apply_logistic_ranker(features[heldout], params, stats)
        configs["loo_logreg"] = cv_scores

        tier_summary = {}
        for config_name, score_matrix in configs.items():
            predictions = {}
            metrics_by_stratum = {"all": [], "single": [], "multi": []}
            for qi, task in enumerate(filtered_tasks):
                gt_indices = task_gt_indices[qi]
                if not gt_indices:
                    continue
                _, top_idx = torch.topk(score_matrix[qi], min(args.retrieval_top_k, len(pool_ids)))
                ranked_ids = [pool_ids[idx] for idx in top_idx.tolist()]
                predictions[task["task_id"]] = ranked_ids
                gt_ids = {pool_ids[idx] for idx in gt_indices}
                metrics = compute_all_metrics(ranked_ids, gt_ids, task_rel_maps[qi] or None)
                metrics_by_stratum["all"].append(metrics)
                if len(gt_ids) == 1:
                    metrics_by_stratum["single"].append(metrics)
                else:
                    metrics_by_stratum["multi"].append(metrics)
            config_path = ensure_dir(pred_dir / config_name)
            (config_path / f"{tier}.json").write_text(json.dumps(predictions, indent=2, ensure_ascii=False))
            tier_summary[config_name] = {
                k: aggregate(v) for k, v in metrics_by_stratum.items() if v
            }
        summary[tier] = tier_summary

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
