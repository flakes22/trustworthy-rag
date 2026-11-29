"""Offline label checks; no retrieval, network or language model calls."""

import csv
import json
from copy import deepcopy

import pytest

from evaluation.dataset import COUNTS, DATA, Corpus, export_review, fingerprint, read_rows, remap, validate


@pytest.fixture(scope="module")
def corpus():
    return Corpus(read_rows(DATA / "processed/documents.jsonl"), read_rows(DATA / "processed/chunks.jsonl"))


@pytest.fixture
def splits():
    return {s: read_rows(DATA / (s + ".jsonl")) for s in COUNTS}


def test_shipped_validation_and_review(corpus, splits, tmp_path):
    report = json.loads((DATA / "dataset_validation.json").read_text())
    assert report["splits"] == validate(splits, corpus)
    for path in [DATA / "dev.jsonl", DATA / "eval.jsonl", DATA / "processed/documents.jsonl",
                 DATA / "processed/chunks.jsonl"]:
        assert report["sha256"][path.name] == fingerprint(path)
    export_review(splits["eval"], tmp_path / "review.csv")
    assert (tmp_path / "review.csv").read_bytes() == (DATA / "eval_review.csv").read_bytes()
    with (tmp_path / "review.csv").open(newline="") as f:
        assert {r["question_id"] for r in csv.DictReader(f)} == {r["question_id"] for r in splits["eval"]}


@pytest.mark.parametrize("mutation", ["count", "id", "question", "doc_id", "chunk_id", "quote", "url",
                                      "multi", "cross_split_span", "negative"])
def test_invalid_labels_are_rejected(corpus, splits, mutation):
    rows = splits["eval"]
    first = rows[0]["required_evidence_groups"][0]["passages"][0]
    if mutation == "count":
        rows.pop()
    elif mutation == "id":
        rows[1]["question_id"] = rows[0]["question_id"]
    elif mutation == "question":
        splits["dev"][0]["question"] = rows[0]["question"].upper()
    elif mutation == "doc_id":
        first["doc_id"] = "missing"
    elif mutation == "chunk_id":
        first["matching_chunk_ids"].append("missing")
    elif mutation == "quote":
        first["text"] += "!"
    elif mutation == "url":
        first["source_url"] += "-missing"
    elif mutation == "multi":
        row = next(r for r in rows if r["question_type"] == "multi_document")
        row["required_evidence_groups"].pop()
        row["supporting_doc_ids"] = [row["required_evidence_groups"][0]["passages"][0]["doc_id"]]
    elif mutation == "cross_split_span":
        splits["dev"][0]["required_evidence_groups"] = deepcopy(rows[0]["required_evidence_groups"])
        splits["dev"][0]["supporting_doc_ids"] = rows[0]["supporting_doc_ids"]
    elif mutation == "negative":
        rows[-1]["supporting_doc_ids"] = ["library/json"]
    with pytest.raises(ValueError):
        validate(splits, corpus)


def test_alternative_single_hits_and_joint_cover(splits):
    # Re-segment one real dev passage without changing any source label.
    row = next(r for r in splits["dev"] if r["answerable"])
    p = row["required_evidence_groups"][0]["passages"][0]
    doc = next(d for d in read_rows(DATA / "processed/documents.jsonl") if d["doc_id"] == p["doc_id"])
    sec = next(s for s in doc["sections"] if s["anchor"] == p["section_anchor"])
    body = "\n\n".join(b["text"] for b in sec["blocks"])
    lo, hi = p["char_start"], p["char_end"]
    mid = (lo + hi) // 2

    def chunk(cid, a, b):
        return dict(chunk_id=cid, doc_id=p["doc_id"], section_anchor=sec["anchor"],
                    char_start=a, char_end=b, text=body[a:b])

    original = deepcopy(row)
    for windows, singles, joint in [
        ([chunk("a", lo-1, hi), chunk("b", lo, hi+1)], ["a", "b"], []),
        ([chunk("a", lo, mid+2), chunk("b", mid, hi)], [], ["a", "b"]),
    ]:
        result = remap([row], Corpus([doc], windows))[0]["required_evidence_groups"][0]["passages"][0]
        assert result["matching_chunk_ids"] == singles
        assert result.get("joint_cover_chunk_ids", []) == joint
        assert result["passage_id"] == p["passage_id"] and result["text"] == p["text"]
        assert row == original
    with pytest.raises(ValueError, match="coverage gap"):
        remap([row], Corpus([doc], [chunk("a", lo, mid)]))
