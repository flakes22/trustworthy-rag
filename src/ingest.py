"""Build the Python documentation corpus from a hash-pinned official HTML archive."""

import argparse
import hashlib
import json
import logging
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import requests
from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from src.config import DOCS_VERSION, RAW_DIR, configure_logging

BASE_URL = f"https://docs.python.org/release/{DOCS_VERSION}/"
ARCHIVE_NAME = f"python-{DOCS_VERSION}-docs-html"
ARCHIVE_URL = f"https://www.python.org/ftp/python/doc/{DOCS_VERSION}/{ARCHIVE_NAME}.zip"
ARCHIVE_SHA256 = "cdcdd1b87b4f36c31f96553730589d679bcc859381cf651f6896931ee2df5097"
LOG = logging.getLogger(__name__)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_bytes(path: Path, data: bytes) -> None:
    """Publish a complete file, including when a previous copy already exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(data)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    write_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def fetch(session, url, request_errors):
    """Rate-limit GETs and retain the reason for every unsuccessful attempt."""
    for attempt in range(1, 4):
        time.sleep(0.4)
        try:
            with session.get(url, timeout=(8, 35), allow_redirects=False) as response:
                if response.status_code != 200:
                    raise requests.HTTPError(f"HTTP {response.status_code}", response=response)
                return response.content
        except requests.RequestException as exc:
            request_errors.append({"url": url, "attempt": attempt, "error": str(exc)})
            LOG.warning("%s (attempt %d): %s", url, attempt, exc)
            status = exc.response.status_code if exc.response is not None else None
            if attempt == 3 or status not in (None, 408, 429, 500, 502, 503, 504):
                raise
            time.sleep(2 ** attempt)


def get_archive(raw_dir, session, offline, request_errors):
    path = raw_dir / (ARCHIVE_NAME + ".zip")
    if path.exists() and sha256(path.read_bytes()) == ARCHIVE_SHA256:
        return path
    if offline:
        raise ValueError("Offline rebuild requires the intact cached release ZIP")
    data = fetch(session, ARCHIVE_URL, request_errors)
    if sha256(data) != ARCHIVE_SHA256:
        raise ValueError("Downloaded archive differs from the pinned SHA-256")
    write_bytes(path, data)
    return path


class EmptyDocument(ValueError):
    """A page has no usable body content."""


def inline_text(node):
    # Joining inline tags directly preserves punctuation and API spellings.
    return " ".join(node.get_text().split())


def clean_page(html: bytes, path: str) -> dict:
    soup = BeautifulSoup(html.decode("utf-8"), "html.parser")
    if not soup.title or not soup.title.get_text().endswith(f"Python {DOCS_VERSION} documentation"):
        raise ValueError("Missing or unexpected documentation version")
    main = soup.select_one('[role="main"], main')
    if not main or not main.h1:
        raise EmptyDocument("Missing main documentation body or title")
    for item in main.select("nav, header, footer, script, style, form, .sphinxsidebar, "
                            ".headerlink, .toctree-wrapper, .contents, .sidebar, "
                            ".footnote > .label, .footnote > .backrefs"):
        item.decompose()
    for line_break in main.find_all("br"):
        line_break.replace_with("\n")
    title = inline_text(main.h1)
    sections = []

    def add(section, kind, text, anchor):
        if text.strip():
            block = {"kind": kind, "text": text}
            if anchor and anchor != section["anchor"]:
                block["anchor"] = anchor
            section["blocks"].append(block)

    def visit(node, section, anchor):
        if isinstance(node, Comment):
            return
        if isinstance(node, NavigableString):
            add(section, "text", " ".join(node.split()), anchor)
            return
        if node.get("role") == "doc-footnote":
            anchor = node.get("id", anchor)
        if node.name == "section":
            heading = node.find(["h1", "h2", "h3", "h4", "h5", "h6"], recursive=False)
            if heading is not None:
                anchor = node.get("id") or heading.get("id")
                if not anchor:
                    raise ValueError("Section heading lacks a source anchor")
                section = {"anchor": anchor, "heading_path": [*section["heading_path"], inline_text(heading)],
                           "blocks": []}
                sections.append(section)
        if node.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            return
        if node.name == "pre":
            add(section, "code", node.get_text().rstrip("\n"), anchor)
        elif node.name == "table":
            rows = []
            for row in node.find_all("tr"):
                rows.append(" | ".join(inline_text(cell) for cell in row.find_all(["td", "th"], recursive=False)))
            if node.caption:
                rows.insert(0, inline_text(node.caption))
            add(section, "table", "\n".join(rows), anchor)
        elif node.name in ("p", "dt"):
            add(section, "signature" if node.name == "dt" else "paragraph", inline_text(node), anchor)
        elif node.name == "li":
            # Keep block children (especially nested lists and code) in source order.
            pending = []
            for child in node.children:
                if isinstance(child, Tag) and child.name in ("p", "ul", "ol", "dl", "div", "pre", "table"):
                    add(section, "list_item", " ".join("".join(pending).split()), anchor)
                    pending.clear()
                    if child.name == "p":
                        add(section, "list_item", inline_text(child), anchor)
                    else:
                        visit(child, section, anchor)
                elif not isinstance(child, Comment):
                    pending.append(child.get_text() if isinstance(child, Tag) else str(child))
            add(section, "list_item", " ".join("".join(pending).split()), anchor)
        else:
            inherited_anchor = anchor
            for child in node.children:
                # Sphinx places an API's signature in dt and its explanation in the following dd.
                if node.name == "dl" and isinstance(child, Tag) and child.name == "dt":
                    anchor = child.get("id") or inherited_anchor
                visit(child, section, anchor)

    root_section = {"anchor": "", "heading_path": [], "blocks": []}
    visit(main, root_section, "")
    if root_section["blocks"]:
        sections.insert(0, root_section)
    if not title or not any(section["blocks"] for section in sections):
        raise EmptyDocument("Empty title or no substantive documentation blocks")
    return {"doc_id": path.removesuffix(".html"), "title": title,
            "source_url": BASE_URL + path, "documentation_version": DOCS_VERSION, "sections": sections}


def read_selection(path):
    pages = sorted(path.read_text().split())
    if len(set(pages)) != 40 or len(pages) != 40:
        raise ValueError("Selection must contain 40 distinct pages")
    for page in pages:
        if Path(page).parent.as_posix() not in ("library", "reference", "tutorial") or not page.endswith(".html"):
            raise ValueError(f"Unexpected release member: {page}")
    return pages


def ingest(data_dir: Path, *, offline=False, verify_urls=False) -> dict:
    pages = read_selection(data_dir / "corpus_pages.txt")
    raw_dir = data_dir / "raw"
    report = {"selected": len(pages), "collected": 0, "empty": 0, "failed": 0,
              "words": 0, "sections": 0, "errors": [], "request_errors": []}
    documents = []
    entries = []
    checks = []
    with requests.Session() as session:
        session.headers["User-Agent"] = "TrustworthyPythonDocs/1.0 (corpus verification)"
        try:
            archive_path = get_archive(raw_dir, session, offline, report["request_errors"])
            # Cache creation time is retained across reads. A new download gets its own date.
            retrieved = datetime.fromtimestamp(archive_path.stat().st_mtime, timezone.utc).date().isoformat()
            with ZipFile(archive_path) as archive:
                for page in pages:
                    url = BASE_URL + page
                    try:
                        html = archive.read(f"{ARCHIVE_NAME}/{page}")
                        doc = clean_page(html, page)
                        digest = sha256(html)
                        if verify_urls:
                            live = fetch(session, url, report["request_errors"])
                            if sha256(live) != digest:
                                raise ValueError("Live HTML differs from the pinned archive")
                            checks.append({"source_url": url, "http_status": 200, "sha256": digest})
                        write_bytes(raw_dir / DOCS_VERSION / page, html)
                        words = sum(len(b["text"].split()) for s in doc["sections"] for b in s["blocks"])
                        entry = {k: doc[k] for k in ("doc_id", "title", "source_url", "documentation_version")}
                        entries.append(dict(entry, retrieval_date=retrieved, content_hash=digest, words=words))
                        documents.append(doc)
                        report["words"] += words
                        report["sections"] += len(doc["sections"])
                    except (KeyError, ValueError, OSError, BadZipFile) as exc:
                        report["errors"].append({"source_url": url, "error": str(exc)})
                        report["empty"] += isinstance(exc, EmptyDocument)
        except (OSError, ValueError, BadZipFile) as exc:
            report["errors"].append({"source_url": ARCHIVE_URL, "error": str(exc)})
    report["collected"] = len(documents)
    report["failed"] = len(pages) - len(documents)
    if verify_urls:
        write_json(data_dir / "url_verification.json", {
            "checked_at_utc": datetime.now(timezone.utc).isoformat(), "archive_sha256": ARCHIVE_SHA256,
            "verified": checks, "errors": report["errors"], "request_errors": report["request_errors"]})
    if not report["failed"]:
        jsonl = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in documents).encode()
        write_bytes(data_dir / "processed/documents.jsonl", jsonl)
        write_json(data_dir / "corpus_manifest.json", {
            "archive_url": ARCHIVE_URL, "archive_sha256": ARCHIVE_SHA256,
            "documents_sha256": sha256(jsonl), "documents": entries})
    write_json(data_dir / "ingestion_report.json", report)
    if report["errors"] or report["request_errors"]:
        # Keep previous failure evidence even after a successful subsequent run.
        with (data_dir / "ingestion_failures.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps({"at_utc": datetime.now(timezone.utc).isoformat(), **report}) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Require the cached ZIP and use zero HTTP requests")
    mode.add_argument("--verify-urls", action="store_true", help="GET every citation URL and compare its exact HTML")
    args = parser.parse_args()
    configure_logging("INFO")
    report = ingest(RAW_DIR.parent, offline=args.offline, verify_urls=args.verify_urls)
    LOG.info("%d/%d pages, %d failed, %d empty, %d words", report["collected"], report["selected"],
             report["failed"], report["empty"], report["words"])
    return int(bool(report["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
