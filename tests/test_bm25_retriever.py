import pytest

from src.bm25_retriever import BM25Retriever, query_tokens, tokenize


def chunk(cid, text, **metadata):
    return {"chunk_id": cid, "text": text, **metadata}


def test_python_tokens():
    assert tokenize("(__init__)") == ["__init__", "init"]
    assert tokenize("List.Append()") == ["list.append", "list", "append"]
    assert tokenize("pathlib.Path.read_text") == [
        "pathlib.path.read_text", "pathlib", "path", "read_text", "path.read_text", "read", "text"
    ]
    assert tokenize("x-x / x") == ["x", "x", "x"]
    assert tokenize("... / ()") == []


def test_optional_natural_language_query_expansion():
    assert query_tokens("What is a tuple?", expand=True) == ["tuple", "tuples"]
    assert query_tokens("Which dictionaries?", expand=True) == ["dictionaries", "dictionary"]
    assert query_tokens("list.append", expand=True) == ["list.append", "list", "lists", "append", "appends"]
    assert query_tokens("What is a tuple?") == tokenize("What is a tuple?")


def test_expansion_avoids_question_scaffolding_distraction():
    chunks = [chunk("distractor", "what is a value what is a question"),
              chunk("definition", "Tuples are immutable sequences.")]
    chunks += [chunk(f"noise{i}", f"unrelated{i}") for i in range(8)]
    literal = BM25Retriever(chunks).search("what is a tuple", 1)
    expanded = BM25Retriever(chunks, expand_queries=True).search("what is a tuple", 1)
    assert literal[0]["chunk_id"] == "distractor"
    assert expanded[0]["chunk_id"] == "definition"


def test_exact_match_and_metadata():
    source = chunk("exact", "Inspect the widget.", doc_id="library/widget",
                   section_title="Widgets", section_anchor="widgets",
                   source_url="https://example.invalid/widgets", source_anchors=["widget.__init__"])
    index = BM25Retriever([source, chunk("prefix", "Widgetry"), chunk("b", "tables"),
                           chunk("c", "strings"), chunk("d", "bytes")])
    for query in ["widget", "WIDGET.__init__()", "widgets"]:
        hits = index.search(query, top_k=20)
        assert len(hits) == 1 and hits[0]["rank"] == 1 and hits[0]["score"] > 0
        assert all(hits[0][key] == value for key, value in source.items())


def test_frequency_length_ranking_and_top_k():
    chunks = [chunk("once", "needle x x"), chunk("twice", "needle needle x"),
              chunk("long", "needle " + "filler " * 30)]
    chunks += [chunk(f"noise{i}", f"unrelated{i}") for i in range(6)]
    index = BM25Retriever(chunks)
    hits = index.search("needle")
    assert [h["chunk_id"] for h in hits] == ["twice", "once", "long"]
    assert hits[0]["score"] > hits[1]["score"] > hits[2]["score"] > 0
    assert index.search("needle", 2) == hits[:2]
    assert [h["rank"] for h in hits] == [1, 2, 3]


def test_ties_are_stable_across_input_orders():
    chunks = [chunk("z", "needle"), chunk("a", "needle")] + [
        chunk(str(i), f"filler{i}") for i in range(4)
    ]
    hits = BM25Retriever(chunks).search("needle")
    assert hits == BM25Retriever(reversed(chunks)).search("needle")
    assert hits[0]["score"] == hits[1]["score"]
    assert [h["chunk_id"] for h in hits] == ["a", "z"]


def test_empty_and_zero_scores():
    assert BM25Retriever([]).search("needle") == []
    assert BM25Retriever([chunk("empty", "!?")]).search("needle") == []
    index = BM25Retriever([chunk("a", "needle"), chunk("b", "string")])
    for query in ["", "  ", "!?", "nonexistent", "needle"]:
        # With two chunks, a term in exactly one has Okapi IDF zero.
        assert index.search(query) == []


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5", None])
def test_invalid_top_k_even_on_empty_input(top_k):
    with pytest.raises(ValueError, match="positive integer"):
        BM25Retriever([]).search("", top_k=top_k)


def test_multiple_searches_use_one_index(monkeypatch):
    from src import bm25_retriever as module

    original = module.BM25Okapi
    builds = []

    def counted(corpus):
        builds.append(len(corpus))
        return original(corpus)

    monkeypatch.setattr(module, "BM25Okapi", counted)
    index = BM25Retriever([chunk("a", "apple"), chunk("b", "pear"), chunk("c", "orange")])
    assert index.search("apple")[0]["chunk_id"] == "a"
    assert index.search("pear")[0]["chunk_id"] == "b"
    assert builds == [3]
