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
    ensure_dir,
    format_query,
    format_rerank_prompt,
    get_device,
    get_reranker_template_tokens,
    load_embedding_model,
    load_reranker_model,
    tokenize_reranker_text,
    encode_texts,
)
from src.data_io import load_jsonl
from src.metrics import compute_all_metrics


TIER_FILES = {
    "easy": "easy",
    "hard": "hard",
}


def aggregate(metrics_list: list[dict]) -> dict:
    out = {}
    if not metrics_list:
        return out
    for key in metrics_list[0]:
        out[key] = float(np.mean([m[key] for m in metrics_list]))
    out["count"] = len(metrics_list)
    return out


def normalize_space(text: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", text.strip())


def split_markdown_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False

    def flush() -> None:
        nonlocal current
        block = "\n".join(current).strip()
        if block:
            blocks.append(block)
        current = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            current.append(line)
            in_fence = not in_fence
            if not in_fence:
                flush()
            continue
        if in_fence:
            current.append(line)
            continue
        if not stripped:
            flush()
            continue
        if stripped.startswith("#"):
            flush()
            current.append(line)
            continue
        current.append(line)
    flush()
    return blocks or [text.strip()]


def token_len(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def split_long_block(tokenizer, block: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    ids = tokenizer.encode(block, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return [block]
    pieces = []
    step = max(1, max_tokens - overlap_tokens)
    for start in range(0, len(ids), step):
        part_ids = ids[start:start + max_tokens]
        if not part_ids:
            continue
        pieces.append(tokenizer.decode(part_ids, skip_special_tokens=True))
        if start + max_tokens >= len(ids):
            break
    return pieces


def semantic_chunks(
    tokenizer,
    text: str,
    max_tokens: int,
    overlap_tokens: int,
    max_chunks: int,
) -> list[str]:
    blocks = split_markdown_blocks(text)
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens
        chunk = normalize_space("\n\n".join(current))
        if chunk:
            chunks.append(chunk)
        current = []
        current_tokens = 0

    for block in blocks:
        block_tokens = token_len(tokenizer, block)
        if block_tokens > max_tokens:
            flush()
            chunks.extend(split_long_block(tokenizer, block, max_tokens, overlap_tokens))
            continue
        if current and current_tokens + block_tokens > max_tokens:
            flush()
        current.append(block)
        current_tokens += block_tokens
    flush()

    if not chunks:
        chunks = [""]
    if max_chunks > 0:
        chunks = chunks[:max_chunks]
    return chunks


def format_skill_chunk(skill: dict, body_chunk: str, desc_max: int = 500) -> str:
    name = skill.get("name", "")
    desc = (skill.get("description") or skill.get("desc") or "")[:desc_max]
    return f"{name} | {desc} | {body_chunk}"


def build_skill_chunks(
    pool: list[dict],
    tokenizer,
    chunk_tokens: int,
    overlap_tokens: int,
    max_chunks_per_skill: int,
) -> tuple[list[str], list[str], torch.Tensor]:
    chunk_texts: list[str] = []
    chunk_bodies: list[str] = []
    skill_indices: list[int] = []
    for skill_idx, skill in enumerate(tqdm(pool, desc="chunk skills")):
        body = skill.get("body") or ""
        body_chunks = semantic_chunks(
            tokenizer,
            body,
            max_tokens=chunk_tokens,
            overlap_tokens=overlap_tokens,
            max_chunks=max_chunks_per_skill,
        )
        for body_chunk in body_chunks:
            chunk_texts.append(format_skill_chunk(skill, body_chunk))
            chunk_bodies.append(body_chunk)
            skill_indices.append(skill_idx)
    return chunk_texts, chunk_bodies, torch.tensor(skill_indices, dtype=torch.long)


def build_query_chunks(
    tasks: list[dict],
    tokenizer,
    chunk_tokens: int,
    overlap_tokens: int,
    max_chunks_per_query: int,
) -> tuple[list[str], list[list[int]]]:
    query_texts: list[str] = []
    query_chunk_indices: list[list[int]] = []
    for task in tasks:
        chunks = semantic_chunks(
            tokenizer,
            task["instruction_text"],
            max_tokens=chunk_tokens,
            overlap_tokens=overlap_tokens,
            max_chunks=max_chunks_per_query,
        )
        indices = []
        for chunk in chunks:
            indices.append(len(query_texts))
            query_texts.append(f"{QUERY_INSTRUCTION}{chunk}")
        query_chunk_indices.append(indices)
    return query_texts, query_chunk_indices


def cache_key(args, tier: str) -> str:
    payload = {
        "tier": tier,
        "encoder_model_or_path": str(args.encoder_model_or_path),
        "encoder_max_length": args.encoder_max_length,
        "skill_chunk_tokens": args.skill_chunk_tokens,
        "chunk_overlap_tokens": args.chunk_overlap_tokens,
        "max_chunks_per_skill": args.max_chunks_per_skill,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def load_or_encode_pool_chunks(
    args,
    tier: str,
    pool: list[dict],
    emb_model,
    emb_tokenizer,
    device: torch.device,
) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    chunk_texts, chunk_bodies, skill_indices = build_skill_chunks(
        pool,
        emb_tokenizer,
        args.skill_chunk_tokens,
        args.chunk_overlap_tokens,
        args.max_chunks_per_skill,
    )
    cache_dir = ensure_dir(args.cache_dir)
    path = cache_dir / f"{tier}_{cache_key(args, tier)}.pt"
    if path.exists():
        cached = torch.load(path, map_location="cpu")
        if cached["chunk_count"] == len(chunk_texts):
            print(f"[cache] loaded {path}")
            return cached["embs"], chunk_bodies, cached["skill_indices"]
        print(f"[cache] ignored stale cache: {path}")

    print(f"[encode] {tier}: {len(chunk_texts)} skill chunks")
    embs = encode_texts(
        emb_model,
        emb_tokenizer,
        chunk_texts,
        args.encoder_max_length,
        args.encoder_batch_size,
        device,
    )
    torch.save(
        {
            "embs": embs,
            "skill_indices": skill_indices,
            "chunk_count": len(chunk_texts),
        },
        path,
    )
    print(f"[cache] saved {path}")
    return embs, chunk_bodies, skill_indices


def top_skills_from_chunks(
    query_emb: torch.Tensor,
    pool_chunk_embs: torch.Tensor,
    skill_indices: torch.Tensor,
    num_skills: int,
    top_k: int,
) -> tuple[list[int], dict[int, int], torch.Tensor]:
    chunk_scores = query_emb @ pool_chunk_embs.T
    skill_scores = torch.full((num_skills,), -float("inf"), dtype=chunk_scores.dtype)
    skill_scores.scatter_reduce_(0, skill_indices, chunk_scores, reduce="amax", include_self=True)
    _, top_skill_idx = torch.topk(skill_scores, min(top_k, num_skills))

    best_chunk_by_skill: dict[int, int] = {}
    for skill_idx in top_skill_idx.tolist():
        candidate_chunks = torch.nonzero(skill_indices == skill_idx, as_tuple=False).flatten()
        local_scores = chunk_scores[candidate_chunks]
        best_pos = int(torch.argmax(local_scores).item())
        best_chunk_by_skill[skill_idx] = int(candidate_chunks[best_pos].item())
    return top_skill_idx.tolist(), best_chunk_by_skill, skill_scores


def score_candidates_with_reranker(
    model,
    tokenizer,
    query_text: str,
    candidates: list[dict],
    candidate_bodies: list[str],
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
            body,
            query_text,
            prompt_format=prompt_format,
            body_max=1000000,
        )
        for c, body in zip(candidates, candidate_bodies)
    ]
    tokenized = [
        tokenize_reranker_text(text, tokenizer, prefix_tokens, suffix_tokens, max_length)
        for text in texts
    ]

    scores: list[float] = []
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    for i in range(0, len(tokenized), batch_size):
        batch_ids = tokenized[i:i + batch_size]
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


def main():
    parser = argparse.ArgumentParser(description="Chunked SkillRouter evaluation with semantic skill/query chunks.")
    parser.add_argument("--data_root", default="data/eval_core")
    parser.add_argument("--encoder_model_or_path", default="pipizhao/SkillRouter-Embedding-0.6B")
    parser.add_argument("--reranker_model_or_path", default="pipizhao/SkillRouter-Reranker-0.6B")
    parser.add_argument("--task_mode", choices=["core", "all", "single"], default="core")
    parser.add_argument("--tiers", nargs="+", choices=["easy", "hard"], default=["easy", "hard"])
    parser.add_argument("--retrieval_top_k", type=int, default=20)
    parser.add_argument("--encoder_max_length", type=int, default=4096)
    parser.add_argument("--reranker_max_length", type=int, default=4096)
    parser.add_argument("--encoder_batch_size", type=int, default=32)
    parser.add_argument("--reranker_batch_size", type=int, default=8)
    parser.add_argument("--skill_chunk_tokens", type=int, default=1200)
    parser.add_argument("--query_chunk_tokens", type=int, default=512)
    parser.add_argument("--chunk_overlap_tokens", type=int, default=80)
    parser.add_argument("--max_chunks_per_skill", type=int, default=8)
    parser.add_argument("--max_chunks_per_query", type=int, default=8)
    parser.add_argument("--cache_dir", default="outputs/chunk_cache")
    parser.add_argument("--output_dir", default="outputs/chunked_model_eval")
    parser.add_argument("--prompt_format", default="flat-full", choices=["flat-full", "flat-nd", "struct"])
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_dir = ensure_dir(args.output_dir)
    retrieval_dir = ensure_dir(output_dir / "retrieval")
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
        pool_chunk_embs, chunk_bodies, skill_indices = load_or_encode_pool_chunks(
            args,
            tier,
            pool,
            emb_model,
            emb_tokenizer,
            device,
        )
        skill_indices = skill_indices.to(torch.long)

        retrieval_results = {}
        reranked_results = {}
        selected_chunks = {}
        metrics_retrieval = {"all": [], "single": [], "multi": []}
        metrics_pipeline = {"all": [], "single": [], "multi": []}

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

            query_indices = query_chunk_indices[qi]
            per_chunk = []
            merged_best_chunks: dict[int, int] = {}
            merged_scores = torch.full((len(pool_ids),), -float("inf"), dtype=pool_chunk_embs.dtype)
            for query_chunk_idx in query_indices:
                top_skill_idx, best_chunks, skill_scores = top_skills_from_chunks(
                    query_chunk_embs[query_chunk_idx],
                    pool_chunk_embs,
                    skill_indices,
                    len(pool_ids),
                    args.retrieval_top_k,
                )
                per_chunk.append(top_skill_idx)
                improved = skill_scores > merged_scores
                merged_scores = torch.maximum(merged_scores, skill_scores)
                for skill_idx, chunk_idx in best_chunks.items():
                    if improved[skill_idx].item():
                        merged_best_chunks[skill_idx] = chunk_idx

            _, top_skill_idx = torch.topk(merged_scores, min(args.retrieval_top_k, len(pool_ids)))
            top_skill_idx_list = top_skill_idx.tolist()
            top_ids = [pool_ids[idx] for idx in top_skill_idx_list]
            retrieval_results[task_id] = top_ids

            tier_relevance = {k: float(v) for k, v in rel_entry.get("relevance", {}).items() if k in pool_id_set}
            m_ret = compute_all_metrics(top_ids, gt_ids, tier_relevance or None)
            metrics_retrieval["all"].append(m_ret)
            if len(gt_ids) == 1:
                metrics_retrieval["single"].append(m_ret)
            else:
                metrics_retrieval["multi"].append(m_ret)

            candidates = [pool[idx] for idx in top_skill_idx_list]
            candidate_bodies = []
            chunk_debug = []
            for skill_idx in top_skill_idx_list:
                chunk_idx = merged_best_chunks.get(skill_idx)
                if chunk_idx is None:
                    candidate_chunks = torch.nonzero(skill_indices == skill_idx, as_tuple=False).flatten()
                    chunk_idx = int(candidate_chunks[0].item())
                body_chunk = chunk_bodies[chunk_idx]
                candidate_bodies.append(body_chunk)
                chunk_debug.append(
                    {
                        "skill_id": pool_ids[skill_idx],
                        "chunk_index": int(chunk_idx),
                        "chunk_preview": body_chunk[:300],
                    }
                )
            selected_chunks[task_id] = chunk_debug

            scores = score_candidates_with_reranker(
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
            ranked_pairs = sorted(zip(top_ids, scores), key=lambda x: x[1], reverse=True)
            reranked_ids = [rid for rid, _ in ranked_pairs]
            reranked_results[task_id] = reranked_ids
            m_pipe = compute_all_metrics(reranked_ids, gt_ids, tier_relevance or None)
            metrics_pipeline["all"].append(m_pipe)
            if len(gt_ids) == 1:
                metrics_pipeline["single"].append(m_pipe)
            else:
                metrics_pipeline["multi"].append(m_pipe)

        (retrieval_dir / f"{tier}.json").write_text(json.dumps(retrieval_results, indent=2, ensure_ascii=False))
        (reranked_dir / f"{tier}.json").write_text(json.dumps(reranked_results, indent=2, ensure_ascii=False))
        (selected_chunk_dir / f"{tier}.json").write_text(json.dumps(selected_chunks, indent=2, ensure_ascii=False))
        summary[tier] = {
            "retrieval": {k: aggregate(v) for k, v in metrics_retrieval.items() if v},
            "pipeline": {k: aggregate(v) for k, v in metrics_pipeline.items() if v},
            "chunking": {
                "skill_chunk_tokens": args.skill_chunk_tokens,
                "query_chunk_tokens": args.query_chunk_tokens,
                "chunk_overlap_tokens": args.chunk_overlap_tokens,
                "max_chunks_per_skill": args.max_chunks_per_skill,
                "max_chunks_per_query": args.max_chunks_per_query,
                "skill_chunk_count": int(len(chunk_bodies)),
            },
        }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
