"""Keyword retrieval over the Python documentation chunks using Okapi BM25."""

import argparse
import hashlib
import json
import re
from importlib.metadata import version
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.config import PROCESSED_DIR

TERM = re.compile(r"\w+(?:\.\w+)*")
QUESTION_SCAFFOLD = frozenset({"a", "an", "do", "does", "how", "is", "the", "what", "which"})


def tokenize(text: str) -> list[str]:
    """Keep dotted and underscored spellings and also emit searchable components."""
    tokens = []
    for match in TERM.finditer(text.casefold()):
        full = match.group()
        parts = full.split(".")
        forms = [full, *parts]
        if len(parts) > 2:
            forms.append(".".join(parts[-2:]))
        for part in parts:
            forms.extend(part.split("_"))
        # Deduplicate aliases within one occurrence; retain genuine repetitions.
        tokens.extend(form for form in dict.fromkeys(forms) if form.strip("_"))
    return tokens


def _number_variants(term: str) -> list[str]:
    """Return a conservative singular/plural pair for an alphabetic term."""
    if not term.isalpha() or len(term) < 3:
        return [term]
    if term.endswith("ies") and len(term) > 3:
        return [term, term[:-3] + "y"]
    if term.endswith(("sses", "ches", "shes", "xes", "zes")):
        return [term, term[:-2]]
    if term.endswith("s") and not term.endswith(("ss", "us")):
        return [term, term[:-1]]
    if term.endswith("y") and term[-2] not in "aeiou":
        return [term, term[:-1] + "ies"]
    if term.endswith(("s", "x", "z", "ch", "sh")):
        return [term, term + "es"]
    return [term, term + "s"]


def query_tokens(text: str, *, expand=False) -> list[str]:
    """Tokenize a query, optionally removing scaffolding and adding number variants."""
    terms = tokenize(text)
    if not expand:
        return terms
    expanded = []
    for term in terms:
        if term in QUESTION_SCAFFOLD:
            continue
        expanded.extend(_number_variants(term))
    # Expansion is a recall aid, not extra term frequency.
    return list(dict.fromkeys(expanded))


def indexed_text(chunk: dict) -> str:
    labels = [chunk.get("document_title", ""), chunk.get("section_title", "")]
    labels.extend(anchor for anchor in chunk.get("source_anchors", [])
                  if anchor and anchor != chunk.get("section_anchor"))
    return "\n".join([*dict.fromkeys(labels), chunk["text"]])


class BM25Retriever:
    """Build once per chunk snapshot and reuse search() for subsequent queries."""

    def __init__(self, chunks, *, expand_queries=False):
        if not isinstance(expand_queries, bool):
            raise TypeError("expand_queries must be a boolean")
        self.expand_queries = expand_queries
        self.chunks = sorted(chunks, key=lambda c: c["chunk_id"])
        if len({c["chunk_id"] for c in self.chunks}) != len(self.chunks):
            raise ValueError("Chunk IDs must be unique")
        corpus = [tokenize(indexed_text(c)) for c in self.chunks]
        # BM25Okapi requires at least one term to compute average IDF.
        self.index = BM25Okapi(corpus) if any(corpus) else None

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        terms = query_tokens(query, expand=self.expand_queries)
        if not terms or self.index is None:
            return []

        scores = self.index.get_scores(terms)
        matches = [i for i, score in enumerate(scores) if score > 0]
        matches.sort(key=lambda i: (-scores[i], self.chunks[i]["chunk_id"]))
        return [
            {**self.chunks[i], "rank": rank, "score": float(scores[i])}
            for rank, i in enumerate(matches[:top_k], start=1)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="+", help="One or more quoted questions or identifiers")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunks", type=Path, default=PROCESSED_DIR / "chunks.jsonl")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be a positive integer")

    raw = args.chunks.read_bytes()
    retriever = BM25Retriever(json.loads(line) for line in raw.splitlines())
    output = {
        "retriever": "rank_bm25.BM25Okapi", "library_version": version("rank-bm25"),
        "parameters": {key: getattr(retriever.index, key) for key in ("k1", "b", "epsilon")}
                      if retriever.index is not None else {},
        "chunks_indexed": len(retriever.chunks), "chunks_sha256": hashlib.sha256(raw).hexdigest(),
        "top_k": args.top_k,
        "queries": [{"query": q, "results": retriever.search(q, args.top_k)} for q in args.queries],
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
