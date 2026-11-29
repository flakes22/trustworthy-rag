"""Local MiniLM retrieval with a reusable NumPy cosine index."""

import argparse
import io
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np

from src.chunking import embedding_input
from src.config import DEFAULT_SEED, EMBEDDING_MODEL, EMBEDDING_REVISION, PROCESSED_DIR, set_seed
from src.ingest import sha256, write_bytes


def load_model(offline):
    from sentence_transformers import SentenceTransformer

    set_seed(DEFAULT_SEED)
    return SentenceTransformer(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu",
                               local_files_only=offline)


def encode_checked(model, texts, batch_size):
    """Fail before inference if model tokenization would drop or change any tokens."""
    dim = model.get_sentence_embedding_dimension()
    if not texts:
        return np.empty((0, dim), dtype=np.float32), 0
    longest = 0
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        uncut = model.tokenizer(batch, truncation=False, verbose=False)["input_ids"]
        longest = max(longest, max(map(len, uncut)))
        if longest > model.max_seq_length:
            raise ValueError(f"Input has {longest} tokens; encoder limit is {model.max_seq_length}")
        actual = model.tokenize(batch)
        for ids, mask, expected in zip(actual["input_ids"], actual["attention_mask"], uncut):
            if ids[mask.bool()].tolist() != expected:
                raise ValueError("Encoder token IDs differ from the untruncated input")
    raw = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                       show_progress_bar=False, prompt="")
    vectors = np.asarray(raw, dtype=np.float32)
    if vectors.shape != (len(texts), dim):
        raise ValueError("Unexpected embedding matrix shape")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise ValueError("Cannot normalize a zero or non-finite embedding")
    return vectors / norms, longest


def read_cache(path, settings, chunk_ids):
    """Load only a complete snapshot with the expected identity, rows and unit norms."""
    try:
        with np.load(path, allow_pickle=False) as cache:
            metadata = json.loads(cache["metadata"].item())
            if metadata["settings"] != settings or cache["chunk_ids"].tolist() != chunk_ids:
                return None
            vectors = cache["embeddings"]
            if vectors.dtype != np.float32 or vectors.shape != (len(chunk_ids), settings["dimensions"]):
                return None
            if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5, rtol=0):
                return None
            return vectors, metadata["generation"]
    except (FileNotFoundError, KeyError, TypeError, ValueError, EOFError, BadZipFile):
        return None


class EmbeddingRetriever:
    """Open the chunk snapshot, load/build its index once, then reuse search()."""

    def __init__(self, processed_dir: Path = PROCESSED_DIR, *, batch_size=32, offline=False):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        raw = (processed_dir / "chunks.jsonl").read_bytes()
        digest = sha256(raw)
        stats = json.loads((processed_dir / "chunking_stats.json").read_text())
        if stats["chunks_sha256"] != digest:
            raise ValueError("Chunking statistics do not match chunks.jsonl; rebuild the chunk snapshot")
        self.chunks = sorted(map(json.loads, raw.splitlines()), key=lambda c: c["chunk_id"])
        chunk_ids = [c["chunk_id"] for c in self.chunks]
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Chunk IDs must be unique")

        self.model = load_model(offline)
        self.settings = {
            "model": EMBEDDING_MODEL, "revision": EMBEDDING_REVISION,
            "documents_sha256": stats["documents_sha256"], "chunks_sha256": digest,
            "chunk_size": stats["chunk_size"], "overlap": stats["overlap"],
            "num_chunks": len(chunk_ids), "dimensions": self.model.get_sentence_embedding_dimension(),
            "max_sequence_length": self.model.max_seq_length, "device": "cpu", "dtype": "float32",
            "normalization": "l2", "passage_format": "leaf-heading, blank line, passage (v1)",
            "batch_size": batch_size, "seed": DEFAULT_SEED,
            "versions": {p: version(p) for p in ("sentence-transformers", "transformers", "tokenizers", "torch", "numpy")},
        }
        cache_path = processed_dir / "indexes" / "minilm.npz"
        cached = read_cache(cache_path, self.settings, chunk_ids)
        self.cache_hit = cached is not None
        if cached is not None:
            self.vectors, self.generation = cached
            return

        texts = [embedding_input(c["section_title"], c["text"]) for c in self.chunks]
        start = perf_counter()
        self.vectors, longest = encode_checked(self.model, texts, batch_size)
        elapsed = perf_counter() - start
        norms = np.linalg.norm(self.vectors, axis=1)
        self.generation = {
            "validation_and_encoding_seconds": elapsed,
            "chunks_per_second": len(texts) / elapsed,
            "batches": (len(texts) + batch_size - 1) // batch_size,
            "max_input_tokens": longest, "inputs_verified": len(texts),
            "matrix_bytes": self.vectors.nbytes,
            "min_vector_norm": float(norms.min()) if len(norms) else None,
            "max_vector_norm": float(norms.max()) if len(norms) else None,
        }
        metadata = {"settings": self.settings, "generation": self.generation}
        archive = io.BytesIO()
        np.savez(archive, embeddings=self.vectors, chunk_ids=np.asarray(chunk_ids, dtype=str),
                 metadata=json.dumps(metadata))
        write_bytes(cache_path, archive.getvalue())

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip() or not self.chunks:
            return []
        vector, _ = encode_checked(self.model, [query], 1)
        scores = self.vectors @ vector[0]
        # Stable sorting preserves ascending chunk_id for equal similarities.
        indices = np.argsort(-scores, kind="stable")[:top_k]
        return [{**self.chunks[i], "rank": rank, "score": float(scores[i])}
                for rank, i in enumerate(indices, start=1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="*", help="Quoted queries; omit to build or check the index")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--offline", action="store_true", help="Require locally cached model weights")
    args = parser.parse_args()
    if min(args.top_k, args.batch_size) < 1:
        parser.error("--top-k and --batch-size must be positive")
    index = EmbeddingRetriever(args.processed_dir, batch_size=args.batch_size, offline=args.offline)
    output = {"settings": index.settings, "generation": index.generation, "cache_hit": index.cache_hit,
              "top_k": args.top_k, "queries": [{"query": q, "results": index.search(q, args.top_k)}
                                               for q in args.queries]}
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
