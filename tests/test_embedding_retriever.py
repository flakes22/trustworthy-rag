"""Test index mechanics with known vectors, independently of downloaded model weights."""

import json

import numpy as np
import pytest
import torch

from src import embedding_retriever as dense
from src.ingest import sha256


class FixtureEncoder:
    max_seq_length = 8

    def __init__(self):
        self.encoded = []

    def get_sentence_embedding_dimension(self):
        return 2

    def tokenizer(self, texts, **kwargs):
        return {"input_ids": [[101, *range(len(t.split())), 102] for t in texts]}

    def tokenize(self, texts):
        rows = self.tokenizer(texts)["input_ids"]
        width = max(map(len, rows))
        ids = torch.tensor([row + [0] * (width - len(row)) for row in rows])
        mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows])
        return {"input_ids": ids, "attention_mask": mask}

    def encode(self, texts, **kwargs):
        self.encoded.append(list(texts))
        vectors = {"east": [3, 0], "north": [0, 4], "diagonal": [3, 4], "west": [-7, 0]}
        return [vectors[t.split()[-1]] for t in texts]


def write_chunks(directory, items, size=6):
    rows = [{"chunk_id": cid, "section_title": "Heading", "text": text,
             "doc_id": cid, "source_url": f"https://example.invalid/{cid}"} for cid, text in items]
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (directory / "chunks.jsonl").write_bytes(raw)
    (directory / "chunking_stats.json").write_text(json.dumps({
        "chunk_size": size, "overlap": 1, "documents_sha256": "fixture", "chunks_sha256": sha256(raw)}))


@pytest.fixture
def model(monkeypatch):
    encoder = FixtureEncoder()
    monkeypatch.setattr(dense, "load_model", lambda offline: encoder)
    return encoder


def test_cosine_normalization_metadata_and_ties(tmp_path, model):
    write_chunks(tmp_path, [("z", "diagonal"), ("s", "west"), ("a", "diagonal"), ("b", "north")])
    index = dense.EmbeddingRetriever(tmp_path)
    np.testing.assert_allclose(np.linalg.norm(index.vectors, axis=1), 1)
    hits = index.search("east", top_k=7)
    assert [c["chunk_id"] for c in hits] == ["a", "z", "b", "s"]
    assert [c["rank"] for c in hits] == [1, 2, 3, 4]
    np.testing.assert_allclose([c["score"] for c in hits], [0.6, 0.6, 0, -1])
    assert hits[0]["source_url"].endswith("/a") and hits[0]["text"] == "diagonal"
    assert index.search("east", 2) == hits[:2]
    with np.load(tmp_path / "indexes/minilm.npz", allow_pickle=False) as cache:
        assert cache["chunk_ids"].tolist() == ["a", "b", "s", "z"]
        np.testing.assert_allclose(cache["embeddings"][1], [0, 1])


def test_cache_reuse_and_invalidation(tmp_path, model, monkeypatch):
    items = [("a", "east"), ("b", "north")]
    write_chunks(tmp_path, items)
    assert not dense.EmbeddingRetriever(tmp_path).cache_hit
    assert dense.EmbeddingRetriever(tmp_path).cache_hit
    assert len(model.encoded) == 1
    write_chunks(tmp_path, [("a", "west"), ("b", "north")])
    rebuilt = dense.EmbeddingRetriever(tmp_path)
    assert not rebuilt.cache_hit
    assert rebuilt.search("west", 1)[0]["chunk_id"] == "a"
    monkeypatch.setattr(dense, "EMBEDDING_REVISION", "different-revision")
    assert not dense.EmbeddingRetriever(tmp_path).cache_hit
    write_chunks(tmp_path, [("a", "west"), ("b", "north")], size=5)
    assert not dense.EmbeddingRetriever(tmp_path).cache_hit
    assert not dense.EmbeddingRetriever(tmp_path, batch_size=1).cache_hit


def test_cache_mapping_and_corruption(tmp_path, model):
    write_chunks(tmp_path, [("a", "east"), ("b", "north")])
    dense.EmbeddingRetriever(tmp_path)
    path = tmp_path / "indexes/minilm.npz"
    with np.load(path, allow_pickle=False) as original:
        arrays = dict(original)
    arrays["chunk_ids"] = arrays["chunk_ids"][::-1]
    np.savez(path, **arrays)
    assert not dense.EmbeddingRetriever(tmp_path).cache_hit
    path.write_bytes(b"broken archive")
    assert not dense.EmbeddingRetriever(tmp_path).cache_hit


def test_input_limits_queries_and_empty_index(tmp_path, model):
    write_chunks(tmp_path, [("a", "east")])
    index = dense.EmbeddingRetriever(tmp_path)
    assert index.search(" \t ") == []
    with pytest.raises(TypeError):
        index.search(None)
    for k in [True, 0, -1, 1.5]:
        with pytest.raises(ValueError, match="top_k"):
            index.search("east", k)
    with pytest.raises(ValueError, match="encoder limit"):
        index.search("east " * 7)
    write_chunks(tmp_path, [("a", "east " * 6)])  # Heading plus two specials also consume tokens.
    with pytest.raises(ValueError, match="encoder limit"):
        dense.EmbeddingRetriever(tmp_path)
    assert len(model.encoded) == 1
    write_chunks(tmp_path, [])
    empty = dense.EmbeddingRetriever(tmp_path)
    assert empty.vectors.shape == (0, 2) and empty.search("east") == []


def test_silent_token_changes_are_rejected(tmp_path, model, monkeypatch):
    write_chunks(tmp_path, [("a", "east")])
    original = model.tokenize

    def truncate(texts):
        features = original(texts)
        features["attention_mask"][:, -1] = 0
        return features

    monkeypatch.setattr(model, "tokenize", truncate)
    with pytest.raises(ValueError, match="token IDs differ"):
        dense.EmbeddingRetriever(tmp_path)
    assert not model.encoded
