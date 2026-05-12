from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.common import (
    ensure_dir,
    format_query,
    get_device,
    load_embedding_model,
    load_reranker_model,
    encode_texts,
)
from src.data_io import load_jsonl
from src.metrics import compute_all_metrics
from src.run_chunked_model_eval import (
    TIER_FILES,
    build_query_chunks,
    load_or_encode_pool_chunks,
    score_candidates_with_reranker,
    top_skills_from_chunks,
)


def aggregate(metrics_list: list[dict]) -> dict:
    out = {}
    if not metrics_list:
        return out
    for key in metrics_list[0]:
        out[key] = float(np.mean([m[key] for m in metrics_list]))
    out["count"] = len(metrics_list)
    return out


def best_chunk_for_skill(
    query_embs: torch.Tensor,
    pool_chunk_embs: torch.Tensor,
    skill_indices: torch.Tensor,
    skill_idx: int,
) -> int:
    candidate_chunks = torch.nonzero(skill_indices == skill_idx, as_tuple=False).flatten()
    if len(candidate_chunks) == 0:
        return -1
    chunk_scores = query_embs @ pool_chunk_embs[candidate_chunks].T
    per_chunk_scores = torch.max(chunk_scores, dim=0).values
    best_pos = int(torch.argmax(per_chunk_scores).item())
    return int(candidate_chunks[best_pos].item())


def main():
    parser = argparse.ArgumentParser(description="Rerank baseline retrieval candidates with best semantic skill chunks.")
    parser.add_argument("--data_root", default="data/eval_core")
    parser.add_argument("--baseline_retrieval_dir", required=True)
    parser.add_argument("--encoder_model_or_path", default="pipizhao/SkillRouter-Embedding-0.6B")
    parser.add_argument("--reranker_model_or_path", default="pipizhao/SkillRouter-Reranker-0.6B")
    parser.add_argument("--task_mode", choices=["core", "all", "single"], default="core")
    parser.add_argument("--tiers", nargs="+", choices=["easy", "hard"], default=["easy", "hard"])
    parser.add_argument("--encoder_max_length", type=int, default=4096)
    parser.add_argument("--reranker_max_length", type=int, default=4096)
    parser.add_argument("--encoder_batch_size", type=int, default=32)
    parser.add_argument("--reranker_batch_size", type=int, default=8)
    parser.add_argument("--skill_chunk_tokens", type=int, default=1200)
    parser.add_argument("--query_chunk_tokens", type=int, default=512)
    parser.add_argument("--chunk_overlap_tokens", type=int, default=80)
    parser.add_argument("--max_chunks_per_skill", type=int, default=8)
    parser.add_argument("--max_chunks_per_query", type=int, default=8)
    parser.add_argument("--prefix_chars", type=int, default=0)
    parser.add_argument("--full_body_chars", type=int, default=2000)
    parser.add_argument("--candidate_mode", choices=["baseline", "union", "adaptive_union"], default="baseline")
    parser.add_argument("--chunk_retrieval_top_k", type=int, default=20)
    parser.add_argument("--score_mode", choices=["chunk", "fusion", "adaptive"], default="chunk")
    parser.add_argument("--fusion_lambda", type=float, default=0.5)
    parser.add_argument("--adaptive_margin", type=float, default=1.0)
    parser.add_argument("--cache_dir", default="outputs/chunk_cache")
    parser.add_argument("--output_dir", default="outputs/chunked_rerank_eval")
    parser.add_argument("--prompt_format", default="flat-full", choices=["flat-full", "flat-nd", "struct"])
    args = parser.parse_args()

    data_root = Path(args.data_root)
    baseline_retrieval_dir = Path(args.baseline_retrieval_dir)
    output_dir = ensure_dir(args.output_dir)
    reranked_dir = ensure_dir(output_dir / "reranked")
    selected_chunk_dir = ensure_dir(output_dir / "selected_chunks")

    device = get_device()
    emb_model, emb_tokenizer = load_embedding_model(args.encoder_model_or_path)
    emb_model.to(device).eval()
    rr_model, rr_tokenizer = load_reranker_model(args.reranker_model_or_path)
    rr_model.to(device).eval()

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

    query_texts, query_chunk_indices = build_query_chunks(
        filtered_tasks,
        emb_tokenizer,
        args.query_chunk_tokens,
        args.chunk_overlap_tokens,
        args.max_chunks_per_query,
    )
    print(f"[encode] {len(query_texts)} query chunks for {len(filtered_tasks)} tasks")
    query_chunk_embs = encode_texts(
        emb_model,
        emb_tokenizer,
        query_texts,
        args.encoder_max_length,
        args.encoder_batch_size,
        device,
    )

    summary = {}
    for tier in args.tiers:
        print(f"[tier] {tier}")
        pool = load_jsonl(data_root / TIER_FILES[tier])
        pool_ids = [x["skill_id"] for x in pool]
        pool_id_set = set(pool_ids)
        skill_id_to_idx = {sid: idx for idx, sid in enumerate(pool_ids)}
        baseline_predictions = json.loads((baseline_retrieval_dir / f"{tier}.json").read_text())

        pool_chunk_embs, chunk_bodies, skill_indices = load_or_encode_pool_chunks(
            args,
            tier,
            pool,
            emb_model,
            emb_tokenizer,
            device,
        )
        skill_indices = skill_indices.to(torch.long)

        reranked_results = {}
        selected_chunks = {}
        metrics_pipeline = {"all": [], "single": [], "multi": []}
        adaptive_used = 0
        adaptive_union_used = 0

        def add_chunk_candidates(candidate_ids: list[str], task_query_embs: torch.Tensor) -> list[str]:
            merged_scores = torch.full((len(pool_ids),), -float("inf"), dtype=pool_chunk_embs.dtype)
            for query_emb in task_query_embs:
                _, _, chunk_skill_scores = top_skills_from_chunks(
                    query_emb,
                    pool_chunk_embs,
                    skill_indices,
                    len(pool_ids),
                    args.chunk_retrieval_top_k,
                )
                merged_scores = torch.maximum(merged_scores, chunk_skill_scores)
            _, chunk_top_idx = torch.topk(
                merged_scores,
                min(args.chunk_retrieval_top_k, len(pool_ids)),
            )
            out = list(candidate_ids)
            for skill_idx in chunk_top_idx.tolist():
                sid = pool_ids[skill_idx]
                if sid not in out:
                    out.append(sid)
            return out

        def build_candidate_payload(candidate_ids: list[str], task_query_embs: torch.Tensor):
            candidate_indices = [skill_id_to_idx[sid] for sid in candidate_ids]
            candidates = [pool[idx] for idx in candidate_indices]
            full_bodies = [(pool[idx].get("body") or "")[:args.full_body_chars] for idx in candidate_indices]
            candidate_bodies = []
            chunk_debug = []
            for sid, skill_idx in zip(candidate_ids, candidate_indices):
                chunk_idx = best_chunk_for_skill(task_query_embs, pool_chunk_embs, skill_indices, skill_idx)
                body_chunk = chunk_bodies[chunk_idx] if chunk_idx >= 0 else (pool[skill_idx].get("body") or "")
                if args.prefix_chars > 0:
                    prefix = (pool[skill_idx].get("body") or "")[:args.prefix_chars].strip()
                    if prefix and not body_chunk.startswith(prefix):
                        body_chunk = f"{prefix}\n\n[Best matching section]\n{body_chunk}"
                candidate_bodies.append(body_chunk)
                chunk_debug.append(
                    {
                        "skill_id": sid,
                        "chunk_index": int(chunk_idx),
                        "chunk_preview": body_chunk[:300],
                    }
                )
            return candidates, full_bodies, candidate_bodies, chunk_debug

        for qi, task in enumerate(tqdm(filtered_tasks, desc=f"rerank {tier}")):
            task_id = task["task_id"]
            rel_entry = relevance[task_id]
            if args.task_mode == "core":
                gt_ids = set(rel_entry.get("core_gt_ids", rel_entry.get("gt_skill_ids", [])))
            else:
                gt_ids = set(rel_entry.get("gt_skill_ids", []))
            gt_ids = gt_ids & pool_id_set
            if not gt_ids or task_id not in baseline_predictions:
                continue

            task_query_embs = query_chunk_embs[query_chunk_indices[qi]]
            candidate_ids = [sid for sid in baseline_predictions[task_id] if sid in skill_id_to_idx]
            if args.candidate_mode == "union":
                candidate_ids = add_chunk_candidates(candidate_ids, task_query_embs)

            candidates, full_bodies, candidate_bodies, chunk_debug = build_candidate_payload(
                candidate_ids,
                task_query_embs,
            )
            selected_chunks[task_id] = chunk_debug

            chunk_scores = score_candidates_with_reranker(
                rr_model,
                rr_tokenizer,
                task["instruction_text"],
                candidates,
                candidate_bodies,
                args.prompt_format,
                args.reranker_max_length,
                args.reranker_batch_size,
                device,
            )

            full_scores = None
            full_margin = None
            if args.score_mode in {"fusion", "adaptive"} or args.candidate_mode == "adaptive_union":
                full_scores = score_candidates_with_reranker(
                    rr_model,
                    rr_tokenizer,
                    task["instruction_text"],
                    candidates,
                    full_bodies,
                    args.prompt_format,
                    args.reranker_max_length,
                    args.reranker_batch_size,
                    device,
                )
                sorted_full = sorted(full_scores, reverse=True)
                full_margin = (
                    sorted_full[0] - sorted_full[1]
                    if len(sorted_full) > 1
                    else float("inf")
                )

            if args.candidate_mode == "adaptive_union" and full_margin is not None and full_margin <= args.adaptive_margin:
                expanded_candidate_ids = add_chunk_candidates(candidate_ids, task_query_embs)
                if len(expanded_candidate_ids) > len(candidate_ids):
                    adaptive_union_used += 1
                    candidate_ids = expanded_candidate_ids
                    candidates, full_bodies, candidate_bodies, chunk_debug = build_candidate_payload(
                        candidate_ids,
                        task_query_embs,
                    )
                    selected_chunks[task_id] = chunk_debug
                    chunk_scores = score_candidates_with_reranker(
                        rr_model,
                        rr_tokenizer,
                        task["instruction_text"],
                        candidates,
                        candidate_bodies,
                        args.prompt_format,
                        args.reranker_max_length,
                        args.reranker_batch_size,
                        device,
                    )
                    full_scores = score_candidates_with_reranker(
                        rr_model,
                        rr_tokenizer,
                        task["instruction_text"],
                        candidates,
                        full_bodies,
                        args.prompt_format,
                        args.reranker_max_length,
                        args.reranker_batch_size,
                        device,
                    )

            if args.score_mode == "fusion":
                assert full_scores is not None
                scores = [
                    full_score + args.fusion_lambda * chunk_score
                    for full_score, chunk_score in zip(full_scores, chunk_scores)
                ]
            elif args.score_mode == "adaptive":
                assert full_scores is not None
                if full_margin is not None and full_margin <= args.adaptive_margin:
                    adaptive_used += 1
                    scores = [
                        full_score + args.fusion_lambda * chunk_score
                        for full_score, chunk_score in zip(full_scores, chunk_scores)
                    ]
                else:
                    scores = full_scores
            else:
                scores = chunk_scores
            ranked_pairs = sorted(zip(candidate_ids, scores), key=lambda x: x[1], reverse=True)
            reranked_ids = [rid for rid, _ in ranked_pairs]
            reranked_results[task_id] = reranked_ids

            tier_relevance = {k: float(v) for k, v in rel_entry.get("relevance", {}).items() if k in pool_id_set}
            metrics = compute_all_metrics(reranked_ids, gt_ids, tier_relevance or None)
            metrics_pipeline["all"].append(metrics)
            if len(gt_ids) == 1:
                metrics_pipeline["single"].append(metrics)
            else:
                metrics_pipeline["multi"].append(metrics)

        (reranked_dir / f"{tier}.json").write_text(json.dumps(reranked_results, indent=2, ensure_ascii=False))
        (selected_chunk_dir / f"{tier}.json").write_text(json.dumps(selected_chunks, indent=2, ensure_ascii=False))
        summary[tier] = {
            "pipeline": {k: aggregate(v) for k, v in metrics_pipeline.items() if v},
            "chunking": {
                "skill_chunk_tokens": args.skill_chunk_tokens,
                "query_chunk_tokens": args.query_chunk_tokens,
                "chunk_overlap_tokens": args.chunk_overlap_tokens,
                "max_chunks_per_skill": args.max_chunks_per_skill,
                "max_chunks_per_query": args.max_chunks_per_query,
                "prefix_chars": args.prefix_chars,
                "full_body_chars": args.full_body_chars,
                "candidate_mode": args.candidate_mode,
                "chunk_retrieval_top_k": args.chunk_retrieval_top_k,
                "score_mode": args.score_mode,
                "fusion_lambda": args.fusion_lambda,
                "adaptive_margin": args.adaptive_margin,
                "adaptive_used": adaptive_used,
                "adaptive_union_used": adaptive_union_used,
                "skill_chunk_count": int(len(chunk_bodies)),
            },
        }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
