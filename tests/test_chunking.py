"""Offline invariants for source-aligned MiniLM-style WordPiece windows."""

import json
from pathlib import Path

import pytest
from transformers import BertTokenizerFast

from src.chunking import chunk_document, embedding_input
from src.config import PROCESSED_DIR
from src.ingest import sha256


@pytest.fixture
def tokenizer(tmp_path):
    # Local WordPiece vocabulary exercises the BERT tokenizer without requiring model downloads.
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "alpha", "beta", "gamma", "delta",
             "test", "title", "##ing", ".", "(", ")", "=", "1"]
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocab))
    return BertTokenizerFast(vocab_file=str(path), do_lower_case=True)


def document(*texts):
    return {"doc_id": "library/test", "title": "Test title", "documentation_version": "3.12.8",
            "source_url": "https://example.invalid/library/test.html", "sections": [
                {"anchor": f"s{i}", "heading_path": ["Test title", "alpha"],
                 "blocks": [{"kind": "paragraph", "text": text, "anchor": "api"}]}
                for i, text in enumerate(texts)]}


def test_overlapping_windows(tokenizer):
    doc = document("alpha beta testing gamma delta. " * 12)
    source = doc["sections"][0]["blocks"][0]["text"]
    chunks = chunk_document(doc, tokenizer, max_length=16, size=10, overlap=3)
    assert len(chunks) > 2
    assert chunks[0]["char_start"] == 0 and chunks[-1]["char_end"] == len(source)
    for row in chunks:
        assert row["text"] == source[row["char_start"]:row["char_end"]]
        assert row["token_count"] == len(tokenizer.encode(row["text"], add_special_tokens=False)) <= 10
        model_text = embedding_input(row["section_title"], row["text"])
        assert row["embedding_token_count"] == len(tokenizer.encode(model_text)) <= 16
    for a, b in zip(chunks, chunks[1:]):
        assert a["token_end"] - b["token_start"] == 3
        shared = source[b["char_start"]:a["char_end"]]
        assert a["text"].endswith(shared) and b["text"].startswith(shared)
        assert len(tokenizer.encode(shared, add_special_tokens=False)) == 3


def test_metadata_ids_and_short_sections(tokenizer):
    doc = document("alpha", "alpha")
    chunks = chunk_document(doc, tokenizer, 16, 8, 2)
    assert len(chunks) == len({c["chunk_id"] for c in chunks}) == 2
    assert chunks == chunk_document(doc, tokenizer, 16, 8, 2)
    assert chunks[0]["chunk_id"] != chunk_document(doc, tokenizer, 16, 8, 1)[0]["chunk_id"]
    for i, c in enumerate(chunks):
        assert c["doc_id"] == doc["doc_id"] and c["document_title"] == doc["title"]
        assert c["source_url"] == doc["source_url"] and c["documentation_version"] == "3.12.8"
        assert c["heading_path"] == ["Test title", "alpha"] and c["section_title"] == "alpha"
        assert c["section_anchor"] == f"s{i}" and c["source_anchors"] == ["api"]
        assert (c["section_index"], c["block_start"], c["block_end"]) == (i, 0, 1)
        assert c["text"] == "alpha" and c["token_count"] == 1


def test_empty_and_blank_documents(tokenizer):
    assert chunk_document(document(), tokenizer, 16, 8, 2) == []
    assert chunk_document(document(" ", "\n\t"), tokenizer, 16, 8, 2) == []


def test_heading_budget_and_zero_overlap(tokenizer):
    doc = document("alpha " * 24)
    doc["sections"][0]["heading_path"] = ["beta beta beta"]
    chunks = chunk_document(doc, tokenizer, 12, 10, 0)
    assert all(c["token_count"] <= 7 and c["embedding_token_count"] <= 12 for c in chunks)
    assert "".join(c["text"] for c in chunks) == doc["sections"][0]["blocks"][0]["text"]
    with pytest.raises(ValueError, match="Heading"):
        chunk_document(doc, tokenizer, 12, 10, 7)


def test_preserves_code_when_it_fits(tokenizer):
    doc = document("alpha beta gamma delta alpha beta")
    code = "alpha = 1\n    beta = 1"
    doc["sections"][0]["blocks"].append({"kind": "code", "text": code})
    chunks = chunk_document(doc, tokenizer, 16, 10, 2)
    assert len(chunks) == 2 and code in chunks[1]["text"]
    assert chunks[0]["block_end"] == 1


def test_code_boundary_does_not_change_wordpieces_in_overlap(tokenizer):
    doc = document("alpha alpha alpha testing beta")
    doc["sections"][0]["blocks"].append({"kind": "code", "text": "gamma " * 6})
    a, b = chunk_document(doc, tokenizer, 16, 10, 2)
    ids_a = tokenizer.encode(a["text"], add_special_tokens=False)
    ids_b = tokenizer.encode(b["text"], add_special_tokens=False)
    assert ids_a[-2:] == ids_b[:2]
    assert "gamma " * 6 in b["text"]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (8, -1), (8, 8), (15, 0)])
def test_invalid_config(tokenizer, size, overlap):
    with pytest.raises(ValueError):
        chunk_document(document("alpha"), tokenizer, 16, size, overlap)


def test_published_chunk_spans_and_statistics():
    rows = (PROCESSED_DIR / "chunks.jsonl").read_bytes()
    stats = json.loads((PROCESSED_DIR / "chunking_stats.json").read_text())
    original = (PROCESSED_DIR / "documents.jsonl").read_bytes()
    assert sha256(original) == stats["documents_sha256"]
    assert sha256(rows) == stats["chunks_sha256"]
    docs = {doc["doc_id"]: doc for doc in map(json.loads, original.splitlines())}
    counts = dict.fromkeys(docs, 0)
    ids = set()
    previous = None
    for c in map(json.loads, rows.splitlines()):
        doc = docs[c["doc_id"]]
        section = doc["sections"][c["section_index"]]
        body = "\n\n".join(b["text"] for b in section["blocks"])
        assert c["text"] == body[c["char_start"]:c["char_end"]]
        assert c["heading_path"] == section["heading_path"] and c["section_anchor"] == section["anchor"]
        assert c["chunk_id"] not in ids and c["text"].strip()
        assert 0 < c["token_count"] <= stats["chunk_size"]
        assert c["embedding_token_count"] <= stats["encoder_max_seq_length"]
        if previous and (c["doc_id"], c["section_index"]) == (previous["doc_id"], previous["section_index"]):
            assert previous["token_end"] - c["token_start"] == stats["overlap"]
        else:
            assert c["token_start"] == c["char_start"] == 0
        previous = c
        ids.add(c["chunk_id"])
        counts[c["doc_id"]] += 1
    assert len(ids) == stats["total_chunks"]
    assert len(counts) == stats["documents"] and counts == stats["chunks_per_document"]
    assert stats["empty_chunks"] == stats["overlength_chunks"] == 0


def test_cached_encoder_inputs_and_adjacent_wordpieces():
    """Audit real model inputs when its pinned weights are cached, including in offline runs."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from sentence_transformers import SentenceTransformer

    from src.config import EMBEDDING_MODEL, EMBEDDING_REVISION

    try:
        snapshot = snapshot_download(EMBEDDING_MODEL, revision=EMBEDDING_REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip("Run python -m src.chunking once to cache the pinned model")
    if not any((Path(snapshot) / name).is_file()
               for name in ("model.safetensors", "pytorch_model.bin")):
        pytest.skip("Pinned model weights are not cached")
    model = SentenceTransformer(snapshot, device="cpu", local_files_only=True)
    rows = [json.loads(line) for line in (PROCESSED_DIR / "chunks.jsonl").read_bytes().splitlines()]
    stats = json.loads((PROCESSED_DIR / "chunking_stats.json").read_text())
    assert model.max_seq_length == stats["encoder_max_seq_length"]
    prev, prev_ids = None, []
    for start in range(0, len(rows), 64):
        batch = rows[start:start + 64]
        texts = [embedding_input(c["section_title"], c["text"]) for c in batch]
        features = model.tokenize(texts)
        complete = model.tokenizer(texts, truncation=False)["input_ids"]
        passages = model.tokenizer([c["text"] for c in batch], add_special_tokens=False)["input_ids"]
        for i, c in enumerate(batch):
            actual = features["input_ids"][i][features["attention_mask"][i].bool()].tolist()
            assert actual == complete[i] and len(actual) == c["embedding_token_count"]
            assert len(passages[i]) == c["token_count"]
            overlap = stats["overlap"]
            if overlap and prev and (c["doc_id"], c["section_index"]) == (prev["doc_id"], prev["section_index"]):
                assert prev_ids[-overlap:] == passages[i][:overlap]
            prev, prev_ids = c, passages[i]
