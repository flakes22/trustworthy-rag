"""Offline checks for ingestion, using small parser fixtures and the shipped corpus."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import requests

from src import ingest
from src.config import DOCS_VERSION, ROOT


def fixture_page(body):
    # Artificial markup for parser tests only. Corpus builds read release ZIP members.
    return (f"<title>Fixture — Python {DOCS_VERSION} documentation</title>"
            f"<header>Site chrome</header><main>{body}</main><footer>Site footer</footer>").encode()


def test_clean_page_preserves_source_structure():
    html = fixture_page("""
      <section id="one"><h1>API<a class="headerlink">¶</a></h1><nav>Next page</nav>
      <section id="two"><h2>Methods</h2><dl><dt id="A.f">A.<em>f</em>()</dt>
      <dd><p>Use <code>A.f()</code>.</p><pre>if x:\n    f()\n</pre></dd></dl>
      <ul><li>Outer<ul><li><p>Inner</p></li></ul></li></ul>
      <table><tr><th>Input</th><th>Output</th></tr><tr><td>x</td><td>y</td></tr></table>
      <aside class="footnote" id="note" role="doc-footnote"><span class="label">[1]</span>
      <p>Footnote text.</p></aside></section></section>""")
    doc = ingest.clean_page(html, "library/fixture.html")
    assert doc["doc_id"] == "library/fixture"
    assert doc["title"] == "API"
    assert doc["source_url"] == ingest.BASE_URL + "library/fixture.html"
    assert doc["documentation_version"] == DOCS_VERSION
    section = doc["sections"][1]
    assert (section["heading_path"], section["anchor"]) == (["API", "Methods"], "two")
    assert section["blocks"] == [
        {"kind": "signature", "text": "A.f()", "anchor": "A.f"},
        {"kind": "paragraph", "text": "Use A.f().", "anchor": "A.f"},
        {"kind": "code", "text": "if x:\n    f()", "anchor": "A.f"},
        {"kind": "list_item", "text": "Outer"},
        {"kind": "list_item", "text": "Inner"},
        {"kind": "table", "text": "Input | Output\nx | y"},
        {"kind": "paragraph", "text": "Footnote text.", "anchor": "note"},
    ]
    assert doc["sections"][0]["blocks"] == []


def test_rejects_empty_and_wrong_release():
    with pytest.raises(ingest.EmptyDocument):
        ingest.clean_page(fixture_page('<section id="x"><h1>Title</h1></section>'), "library/test.html")
    with pytest.raises(ValueError, match="version"):
        ingest.clean_page(b"<title>Wrong release</title><main>content</main>", "library/test.html")


def test_failed_rebuild_keeps_previous_corpus(tmp_path, monkeypatch):
    # A tiny damaged archive exercises the real control flow without any network.
    selected = [f"library/page{i}.html" for i in range(40)]
    (tmp_path / "corpus_pages.txt").write_text("\n".join(selected))
    raw = tmp_path / "raw"
    raw.mkdir()
    archive_path = raw / (ingest.ARCHIVE_NAME + ".zip")
    with ZipFile(archive_path, "w") as archive:
        archive.writestr(f"{ingest.ARCHIVE_NAME}/{selected[0]}", fixture_page("<h1>Empty</h1>"))
    monkeypatch.setattr(ingest, "ARCHIVE_SHA256", ingest.sha256(archive_path.read_bytes()))
    manifest = tmp_path / "corpus_manifest.json"
    manifest.write_text("previous complete manifest")
    report = ingest.ingest(tmp_path, offline=True)
    assert report["collected"] == 0 and report["failed"] == 40 and report["empty"] == 1
    assert len(report["errors"]) == 40
    assert manifest.read_text() == "previous complete manifest"
    assert (tmp_path / "ingestion_failures.jsonl").is_file()


def test_request_failures_are_recorded(monkeypatch):
    monkeypatch.setattr(ingest.time, "sleep", lambda _: None)
    statuses = iter([503, 200, 404])

    class Session:
        def get(self, url, timeout, allow_redirects):
            assert timeout and not allow_redirects
            response = requests.Response()
            response.status_code = next(statuses)
            response._content = b"test bytes"
            response._content_consumed = True
            return response

    errors = []
    assert ingest.fetch(Session(), "https://example.invalid/", errors) == b"test bytes"
    assert errors[0]["attempt"] == 1 and errors[0]["error"] == "HTTP 503"
    with pytest.raises(requests.HTTPError, match="404"):
        ingest.fetch(Session(), "https://example.invalid/", errors)
    assert len(errors) == 2


def test_published_corpus_and_url_verification():
    data = ROOT / "data"
    selection = ingest.read_selection(data / "corpus_pages.txt")
    manifest = json.loads((data / "corpus_manifest.json").read_text())
    rows = manifest["documents"]
    corpus = (data / "processed/documents.jsonl").read_bytes()
    documents = [json.loads(line) for line in corpus.splitlines()]
    verification = json.loads((data / "url_verification.json").read_text())
    report = json.loads((data / "ingestion_report.json").read_text())
    assert manifest["archive_sha256"] == verification["archive_sha256"] == ingest.ARCHIVE_SHA256
    assert ingest.sha256(corpus) == manifest["documents_sha256"]
    urls = [ingest.BASE_URL + path for path in selection]
    assert [row["source_url"] for row in rows] == urls
    assert [row["source_url"] for row in verification["verified"]] == urls
    assert len(rows) == len(documents) == report["collected"] == 40
    assert report["failed"] == report["empty"] == 0
    assert len({row["content_hash"] for row in rows}) == 40
    for page, row, doc, check in zip(selection, rows, documents, verification["verified"]):
        assert row["documentation_version"] == doc["documentation_version"] == DOCS_VERSION
        assert row["doc_id"] == doc["doc_id"] == Path(page).with_suffix("").as_posix()
        assert row["content_hash"] == check["sha256"] and check["http_status"] == 200
        assert row["title"] == doc["title"] and doc["source_url"] == row["source_url"]
        assert row["retrieval_date"] and doc["sections"]
        assert all(s["heading_path"] and s["anchor"] for s in doc["sections"])
        assert len({s["anchor"] for s in doc["sections"]}) == len(doc["sections"])
        words = sum(len(b["text"].split()) for s in doc["sections"] for b in s["blocks"])
        assert words == row["words"] and words > 0
    assert sum(row["words"] for row in rows) == report["words"]
