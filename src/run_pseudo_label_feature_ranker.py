from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.common import (
    ensure_dir,
    format_rerank_prompt,
    get_device,
    get_reranker_template_tokens,
    load_embedding_model,
    load_reranker_model,
    tokenize_reranker_text,
)
from src.data_io import load_jsonl
from src.metrics import compute_all_metrics
from src.run_chunked_model_eval import TIER_FILES
from src.run_feature_fusion_ranker import (
    aggregate,
    compute_features_for_tier,
    pool_query_chunks,
)
from src.common import format_query, encode_texts


def score_candidates_with_reranker(
    model,
    tokenizer,
    query_text: str,
    candidates: list[dict],
    prompt_format: str,
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> list[float]:
    prefix_tokens, suffix_tokens = get_reranker_template_tokens(tokenizer)
    token_true_id = tokenizer.convert_tokens_to_ids("yes")
    token_false_id = tokenizer.convert_tokens_to_ids("no")
    texts = [
        format_rerank_prompt(
            c["name"],
            c.get("description", c.get("desc", "")),
            c["body"],
            query_text,
            prompt_format=prompt_format,
        )
        for c in candidates
    ]
    tokenized = [
        tokenize_reranker_text(text, tokenizer, prefix_tokens, suffix_tokens, max_length)
        for text in texts
    ]
    scores: list[float] = []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    for i in range(0, len(tokenized), batch_size):
        batch_ids = tokenized[i : i + batch_size]
        max_len = max(len(x) for x in batch_ids)
        padded, masks = [], []
        for ids in batch_ids:
            pad_len = max_len - len(ids)
            padded.append([pad_id] * pad_len + ids)
            masks.append([0] * pad_len + [1] * len(ids))
        input_ids = torch.tensor(padded, dtype=torch.long, device=device)
        attention_mask = torch.tensor(masks, dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1, :]
            batch_scores = (logits[:, token_true_id] - logits[:, token_false_id]).float().cpu().tolist()
        scores.extend(batch_scores)
    return scores


def candidate_indices(features: torch.Tensor, top_n: int) -> list[torch.Tensor]:
    out = []
    for qi in range(features.shape[0]):
        idx_set: set[int] = set()
        for col in [0, 1, 2, 3, 5]:
            _, idx = torch.topk(features[qi, :, col], min(top_n, features.shape[1]))
            idx_set.update(idx.tolist())
        out.append(torch.tensor(sorted(idx_set), dtype=torch.long))
    return out


def load_or_score_teacher(
    args,
    tier: str,
    tasks: list[dict],
    pool: list[dict],
    features: torch.Tensor,
    rr_model,
    rr_tokenizer,
    device: torch.device,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    cache_dir = ensure_dir(Path(args.output_dir) / "teacher_cache")
    cache_path = cache_dir / f"{tier}_teacher_top{args.teacher_candidate_top_n}.pt"
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu")
        print(f"[cache] load teacher scores: {cache_path}")
        return cached["candidate_indices"], cached["teacher_scores"]

    cand_indices = candidate_indices(features, args.teacher_candidate_top_n)
    teacher_scores = []
    for qi, idx in enumerate(cand_indices):
        candidates = [pool[i] for i in idx.tolist()]
        scores = score_candidates_with_reranker(
            rr_model,
            rr_tokenizer,
            tasks[qi]["instruction_text"],
            candidates,
            args.prompt_format,
            args.reranker_max_length,
            args.reranker_batch_size,
            device,
        )
        teacher_scores.append(torch.tensor(scores, dtype=torch.float32))
        print(f"[teacher] {tier} query {qi + 1}/{len(tasks)} candidates={len(candidates)}")
    torch.save(
        {"candidate_indices": cand_indices, "teacher_scores": teacher_scores},
        cache_path,
    )
    print(f"[cache] saved teacher scores: {cache_path}")
    return cand_indices, teacher_scores


def train_linear_regressor(train_x: torch.Tensor, train_y: torch.Tensor, ridge: float) -> tuple[torch.Tensor, torch.Tensor]:
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp(min=1e-6)
    x = (train_x - mean) / std
    y = (train_y - train_y.mean()) / train_y.std().clamp(min=1e-6)
    x_aug = torch.cat([x, torch.ones(len(x), 1)], dim=1)
    eye = torch.eye(x_aug.shape[1])
    eye[-1, -1] = 0.0
    weights = torch.linalg.solve(x_aug.T @ x_aug + ridge * eye, x_aug.T @ y)
    stats = torch.cat([mean.squeeze(0), std.squeeze(0)])
    return weights, stats


def apply_linear_regressor(x: torch.Tensor, weights: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
    dim = x.shape[1]
    mean = stats[:dim]
    std = stats[dim:].clamp(min=1e-6)
    x_norm = (x - mean) / std
    return torch.cat([x_norm, torch.ones(len(x_norm), 1)], dim=1) @ weights


def main():
    parser = argparse.ArgumentParser(description="Train a lightweight first-stage ranker from reranker pseudo labels.")
    parser.add_argument("--data_root", default="data/eval_core")
    parser.add_argument("--encoder_model_or_path", default="pipizhao/SkillRouter-Embedding-0.6B")
    parser.add_argument("--reranker_model_or_path", default="pipizhao/SkillRouter-Reranker-0.6B")
    parser.add_argument("--task_mode", choices=["core", "all", "single"], default="core")
    parser.add_argument("--tiers", nargs="+", choices=["easy", "hard"], default=["easy", "hard"])
    parser.add_argument("--retrieval_top_k", type=int, default=50)
    parser.add_argument("--encoder_max_length", type=int, default=4096)
    parser.add_argument("--reranker_max_length", type=int, default=4096)
    parser.add_argument("--encoder_batch_size", type=int, default=32)
    parser.add_argument("--reranker_batch_size", type=int, default=2)
    parser.add_argument("--skill_chunk_tokens", type=int, default=1200)
    parser.add_argument("--query_chunk_tokens", type=int, default=512)
    parser.add_argument("--chunk_overlap_tokens", type=int, default=80)
    parser.add_argument("--max_chunks_per_skill", type=int, default=8)
    parser.add_argument("--max_chunks_per_query", type=int, default=8)
    parser.add_argument("--teacher_candidate_top_n", type=int, default=40)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--prompt_format", default="flat-full", choices=["flat-full", "flat-nd", "struct"])
    parser.add_argument("--cache_dir", default="outputs/chunk_cache")
    parser.add_argument("--output_dir", default="outputs/pseudo_label_feature_ranker")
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
        emb_model, emb_tokenizer, query_texts, args.encoder_max_length, args.encoder_batch_size, device
    )
    from src.run_chunked_model_eval import build_query_chunks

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
    emb_model.to("cpu")
    torch.cuda.empty_cache()

    rr_model, rr_tokenizer = load_reranker_model(args.reranker_model_or_path)
    rr_model.to(device).eval()

    summary = {}
    for tier in args.tiers:
        print(f"[tier] {tier}")
        pool = load_jsonl(data_root / TIER_FILES[tier])
        pool_ids = [x["skill_id"] for x in pool]
        pool_id_set = set(pool_ids)
        features, _ = compute_features_for_tier(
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
        cand_idx, teacher_scores = load_or_score_teacher(
            args, tier, filtered_tasks, pool, features, rr_model, rr_tokenizer, device
        )

        score_matrix = torch.empty(features.shape[:2])
        for heldout in range(len(filtered_tasks)):
            train_rows = []
            train_scores = []
            for qi in range(len(filtered_tasks)):
                if qi == heldout:
                    continue
                train_rows.append(features[qi, cand_idx[qi]])
                train_scores.append(teacher_scores[qi])
            train_x = torch.cat(train_rows, dim=0)
            train_y = torch.cat(train_scores, dim=0)
            weights, stats = train_linear_regressor(train_x, train_y, args.ridge)
            score_matrix[heldout] = apply_linear_regressor(features[heldout], weights, stats)

        configs = {
            "full_baseline": features[:, :, 0],
            "pooled_query_full": features[:, :, 1],
            "pseudo_ridge": score_matrix,
            "pseudo_ridge_plus_full": features[:, :, 0] + 0.1 * score_matrix,
        }

        tier_summary = {}
        for config_name, scores in configs.items():
            predictions = {}
            metrics_by_stratum = {"all": [], "single": [], "multi": []}
            for qi, task in enumerate(filtered_tasks):
                rel_entry = relevance[task["task_id"]]
                if args.task_mode == "core":
                    gt_ids = set(rel_entry.get("core_gt_ids", rel_entry.get("gt_skill_ids", [])))
                else:
                    gt_ids = set(rel_entry.get("gt_skill_ids", []))
                gt_ids = gt_ids & pool_id_set
                if not gt_ids:
                    continue
                tier_relevance = {k: float(v) for k, v in rel_entry.get("relevance", {}).items() if k in pool_id_set}
                _, top_idx = torch.topk(scores[qi], min(args.retrieval_top_k, len(pool_ids)))
                ranked_ids = [pool_ids[idx] for idx in top_idx.tolist()]
                predictions[task["task_id"]] = ranked_ids
                metrics = compute_all_metrics(ranked_ids, gt_ids, tier_relevance or None)
                metrics_by_stratum["all"].append(metrics)
                if len(gt_ids) == 1:
                    metrics_by_stratum["single"].append(metrics)
                else:
                    metrics_by_stratum["multi"].append(metrics)
            config_path = ensure_dir(pred_dir / config_name)
            (config_path / f"{tier}.json").write_text(json.dumps(predictions, indent=2, ensure_ascii=False))
            tier_summary[config_name] = {k: aggregate(v) for k, v in metrics_by_stratum.items() if v}
        summary[tier] = tier_summary

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
