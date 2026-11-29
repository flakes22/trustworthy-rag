"""Search the chunk corpus with BM25, MiniLM, or reciprocal rank fusion."""

import argparse
import json
import math
from pathlib import Path

from src.bm25_retriever import BM25Retriever
from src.config import PROCESSED_DIR
from src.embedding_retriever import EmbeddingRetriever


def _check_constant(c):
    if type(c) not in (int, float) or not math.isfinite(c) or c < 0:
        raise ValueError("c must be a finite nonnegative number")


def reciprocal_rank_fusion(bm25_hits, dense_hits, *, c=60):
    """Fuse ordered candidates. A repeated ID keeps its first position in each list."""
    _check_constant(c)
    fused = {}
    for name, hits in (("bm25", bm25_hits), ("dense", dense_hits)):
        for position, hit in enumerate(hits, 1):
            cid = hit["chunk_id"]
            if cid not in fused:
                fused[cid] = {**hit, "score": 0.0, "components": {"bm25": None, "dense": None}}
            components = fused[cid]["components"]
            if components[name] is None:
                components[name] = {"rank": position, "score": hit["score"]}
                fused[cid]["score"] += 1 / (c + position)

    ordered = sorted(fused.values(), key=lambda h: (-h["score"], h["chunk_id"]))
    for rank, hit in enumerate(ordered, 1):
        hit["rank"] = rank
    return ordered


class HybridRetriever:
    def __init__(self, bm25, dense, *, candidate_depth=20, c=60):
        if type(candidate_depth) is not int or candidate_depth < 1:
            raise ValueError("candidate_depth must be a positive integer")
        _check_constant(c)
        self.bm25 = bm25
        self.dense = dense
        self.candidate_depth = candidate_depth
        self.c = c

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            return []
        bm25_hits = self.bm25.search(query, top_k=self.candidate_depth)
        dense_hits = self.dense.search(query, top_k=self.candidate_depth)
        return reciprocal_rank_fusion(bm25_hits, dense_hits, c=self.c)[:top_k]


def load_retriever(mode="hybrid", processed_dir: Path = PROCESSED_DIR, *,
                   candidate_depth=20, c=60, offline=False):
    """Return the selected implementation of search(query, top_k=5)."""
    if mode == "bm25":
        with (processed_dir / "chunks.jsonl").open(encoding="utf-8") as chunks:
            return BM25Retriever(map(json.loads, chunks))
    if mode not in ("dense", "hybrid"):
        raise ValueError("mode must be bm25, dense or hybrid")
    dense = EmbeddingRetriever(processed_dir, offline=offline)
    if mode == "dense":
        return dense
    # Use the very same in-memory chunk snapshot for both candidate lists.
    return HybridRetriever(BM25Retriever(dense.chunks), dense, candidate_depth=candidate_depth, c=c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="+", help="One or more quoted queries")
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid"), default="hybrid")
    parser.add_argument("--candidate-depth", type=int, default=20)
    parser.add_argument("--rrf-c", type=float, default=60)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--offline", action="store_true", help="Require local weights for MiniLM")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be a positive integer")
    try:
        retriever = load_retriever(args.mode, args.processed_dir, candidate_depth=args.candidate_depth,
                                   c=args.rrf_c, offline=args.offline)
        queries = [{"query": q, "results": retriever.search(q, args.top_k)} for q in args.queries]
    except ValueError as error:
        parser.error(str(error))
    output = {"mode": args.mode, "top_k": args.top_k, "queries": queries}
    if args.mode == "hybrid":
        output.update(candidate_depth=args.candidate_depth, c=args.rrf_c,
                      chunks_sha256=retriever.dense.settings["chunks_sha256"],
                      embedding_model=retriever.dense.settings["model"],
                      embedding_revision=retriever.dense.settings["revision"])
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
