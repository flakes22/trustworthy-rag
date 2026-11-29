"""Small ranked lists with independently calculated RRF scores."""

import json

import pytest

from src import hybrid_retriever as hybrid


def hits(*pairs):
    return [{"chunk_id": cid, "rank": rank, "score": score, "text": f"passage {cid}",
             "source_url": f"https://example.invalid/#{cid}"}
            for rank, (cid, score) in enumerate(pairs, 1)]


def test_manual_fusion_and_source_metadata():
    lexical = hits(("a", 90), ("b", 80), ("c", 70))
    dense = hits(("b", 0.75), ("d", 0.5), ("a", -0.1))
    result = hybrid.reciprocal_rank_fusion(lexical, dense, c=2)
    assert [r["chunk_id"] for r in result] == ["b", "a", "d", "c"]
    # b: 1/4 + 1/3; a: 1/3 + 1/5; d: 1/4; c: 1/5.
    assert [r["score"] for r in result] == pytest.approx([7/12, 8/15, 1/4, 1/5])
    assert [r["rank"] for r in result] == [1, 2, 3, 4]
    assert result[0]["components"] == {"bm25": {"rank": 2, "score": 80},
                                       "dense": {"rank": 1, "score": 0.75}}
    assert result[2]["components"]["bm25"] is None and result[3]["components"]["dense"] is None
    assert result[0]["text"] == "passage b" and result[0]["source_url"].endswith("#b")
    assert lexical[1]["score"] == 80 and "components" not in lexical[1]


def test_duplicate_only_contributes_at_first_original_rank():
    lexical = hits(("a", 100), ("a", 80), ("b", 70))
    dense = hits(("b", 0.8), ("a", 0.5), ("a", 0.4))
    a, b = hybrid.reciprocal_rank_fusion(lexical, dense, c=2)
    assert [a["chunk_id"], b["chunk_id"]] == ["a", "b"]
    assert [a["score"], b["score"]] == pytest.approx([7/12, 8/15])
    assert a["components"]["bm25"] == {"rank": 1, "score": 100}
    assert b["components"]["bm25"]["rank"] == 3


def test_symmetric_ties_use_id_even_when_raw_scores_differ():
    result = hybrid.reciprocal_rank_fusion(hits(("z", 100), ("a", 1)), hits(("a", 0.9), ("z", 0.8)))
    assert [r["chunk_id"] for r in result] == ["a", "z"]
    assert result[0]["score"] == result[1]["score"] == pytest.approx(123/3782)


def test_empty_lists_and_one_based_ranks():
    assert hybrid.reciprocal_rank_fusion([], []) == []
    for lexical, dense in [(hits(("a", 42)), []), ([], hits(("a", 0.2)))]:
        assert hybrid.reciprocal_rank_fusion(lexical, dense)[0]["score"] == pytest.approx(1/61)


class FixedRanking:
    def __init__(self, ranking):
        self.ranking = ranking
        self.requests = []

    def search(self, query, top_k):
        self.requests.append((query, top_k))
        return self.ranking[:top_k]


def test_candidate_depth_is_distinct_from_final_k():
    lexical = FixedRanking(hits(("a", 80), ("b", 70), ("c", 60)))
    dense = FixedRanking(hits(("c", 0.9), ("b", 0.8), ("a", 0.7)))
    index = hybrid.HybridRetriever(lexical, dense, candidate_depth=2, c=1)
    winner, = index.search("query", top_k=1)
    assert winner["chunk_id"] == "b" and winner["score"] == pytest.approx(2/3)
    assert lexical.requests == dense.requests == [("query", 2)]
    assert len(index.search("query", top_k=10)) == 3


def test_defaults_and_invalid_options():
    component = FixedRanking(hits(*[(str(i), 10-i) for i in range(10)]))
    index = hybrid.HybridRetriever(component, component)
    assert len(index.search("query")) == 5
    assert component.requests == [("query", 20), ("query", 20)]
    assert index.search("   ") == []
    with pytest.raises(ValueError, match="top_k"):
        index.search("q", 0)
    for invalid in [-1, float("nan"), float("inf"), True]:
        with pytest.raises(ValueError, match="nonnegative"):
            hybrid.reciprocal_rank_fusion([], [], c=invalid)
    with pytest.raises(ValueError, match="candidate_depth"):
        hybrid.HybridRetriever(component, component, candidate_depth=0)


def test_common_interface_selects_only_requested_backends(tmp_path, monkeypatch):
    chunks = hits(("a", 3), ("b", 2), ("c", 1))
    (tmp_path / "chunks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))
    calls = []
    dense = FixedRanking(hits(("c", 0.9)))
    dense.chunks = chunks

    def load_dense(folder, offline):
        calls.append((folder, offline))
        return dense

    monkeypatch.setattr(hybrid, "EmbeddingRetriever", load_dense)
    assert hybrid.load_retriever("bm25", tmp_path).search("b")[0]["chunk_id"] == "b"
    assert not calls
    assert hybrid.load_retriever("dense", tmp_path, offline=True).search("b", 1) == dense.ranking
    result = hybrid.load_retriever("hybrid", tmp_path, offline=True).search("b")
    assert [r["chunk_id"] for r in result] == ["b", "c"]
    assert calls == [(tmp_path, True)] * 2
