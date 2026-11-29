"""Validate passage labels and project their source spans onto a chosen chunk file."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from src.config import ROOT

DATA = ROOT / "data"
STATUS = "AI-assisted drafting; human-verified by project author on 2026-11-30"
FROZEN_STATUS = "AI-assisted; pending manual verification"
COUNTS = {
    "eval": dict(direct_factual=15, paraphrased=10, technical_comparison=5, multi_document=10, unanswerable=10),
    "dev": dict(direct_factual=4, paraphrased=3, technical_comparison=2, multi_document=2, unanswerable=4),
}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized(text):
    return " ".join("".join(c.casefold() if c.isalnum() else " " for c in text).split())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Corpus:
    def __init__(self, documents, chunks):
        self.sections = {}
        self.pages = {}
        self.windows = defaultdict(list)
        for doc in documents:
            did = doc["doc_id"]
            require(did not in self.pages, f"Duplicate document {did}")
            searchable = [doc["title"]]
            for sec in doc["sections"]:
                key = did, sec["anchor"]
                require(key not in self.sections, f"Duplicate section {key}")
                body = "\n\n".join(b["text"] for b in sec["blocks"])
                anchors = {b.get("anchor", sec["anchor"]) for b in sec["blocks"]} | {sec["anchor"]}
                ranges = []
                cursor = 0
                for block in sec["blocks"]:
                    end = cursor + len(block["text"])
                    ranges.append((cursor, end, block.get("anchor") or sec["anchor"]))
                    cursor = end + 2
                self.sections[key] = (body, doc["source_url"], ranges)
                searchable.extend([*sec["heading_path"], *sorted(anchors), body])
            self.pages[did] = "\n".join(searchable).casefold()
        ids = set()
        for chunk in chunks:
            cid = chunk["chunk_id"]
            key = chunk["doc_id"], chunk["section_anchor"]
            require(cid not in ids and key in self.sections, f"Invalid chunk ID or section: {cid}")
            ids.add(cid)
            body = self.sections[key][0]
            lo, hi = chunk["char_start"], chunk["char_end"]
            require(0 <= lo < hi <= len(body) and body[lo:hi] == chunk["text"], f"Invalid chunk span: {cid}")
            self.windows[key].append((lo, hi, cid))
        for windows in self.windows.values():
            windows.sort()

    def map_passage(self, p):
        key = p["doc_id"], p["section_anchor"]
        require(key in self.sections, f"Unknown passage section {key}")
        body, url, ranges = self.sections[key]
        lo, hi = p["char_start"], p["char_end"]
        pid = f"{key[0]}#{key[1]}@{lo}-{hi}"
        require(p["passage_id"] == pid, f"Invalid passage ID {pid}")
        require(0 <= lo < hi <= len(body) and body[lo:hi] == p["text"], f"Passage text mismatch: {pid}")
        page, _, anchor = p["source_url"].partition("#")
        anchors = {a for start, end, a in ranges if start < hi and lo < end}
        require(page == url and anchor in anchors | {key[1]}, f"Invalid source URL: {pid}")
        windows = self.windows[key]
        singles = [cid for a, b, cid in windows if a <= lo and hi <= b]
        cover = []
        # Shorter configurations may split even an atomic gold quotation. In that
        # case report one minimal joint cover; no partial chunk earns a full hit.
        cursor = hi if singles else lo
        while cursor < hi:
            candidates = [(b, cid) for a, b, cid in windows if a <= cursor < b]
            require(candidates, f"Chunk coverage gap at {cursor}: {pid}")
            cursor, cid = max(candidates)
            cover.append(cid)
        return singles, cover

    def probe(self, term):
        return sorted(d for d, page in self.pages.items() if term.casefold() in page)


def remap(rows, corpus):
    result = deepcopy(rows)
    for row in result:
        for group in row["required_evidence_groups"]:
            for p in group["passages"]:
                singles, cover = corpus.map_passage(p)
                p["matching_chunk_ids"] = singles
                p.pop("joint_cover_chunk_ids", None)
                if cover:
                    p["joint_cover_chunk_ids"] = cover
    return result


def validate(splits, corpus):
    seen_ids, seen_questions = set(), set()
    used_spans = defaultdict(list)
    used_quotes = {}
    report = {}
    for split, rows in splits.items():
        types = Counter(r["question_type"] for r in rows)
        require(types == COUNTS[split], f"Incorrect question distribution for {split}: {types}")
        kinds = Counter()
        multi_checks, absence_checks = {}, {}
        groups_total = passages_total = overlapping = 0
        support_docs = set()
        for row in rows:
            qid = row["question_id"]
            question = normalized(row["question"])
            require(qid.startswith(split + "-") and qid not in seen_ids, f"Invalid or duplicate ID: {qid}")
            require(question and question not in seen_questions, f"Duplicate or empty question: {qid}")
            seen_ids.add(qid)
            seen_questions.add(question)
            expected_status = STATUS if split == "eval" else FROZEN_STATUS
            require(row["review_status"] == expected_status, f"Missing review status: {qid}")
            groups = row["required_evidence_groups"]
            docs = row["supporting_doc_ids"]
            require(row["answerable"] is (row["question_type"] != "unanswerable"), f"Answerability: {qid}")
            if not row["answerable"]:
                require(not groups and not docs and row["expected_answer"] is None, f"Unexpected gold answer: {qid}")
                require(row["unanswerable_reason"].strip() and row["absence_search_terms"], f"No absence check: {qid}")
                kind = row["unanswerable_kind"]
                require(kind in {"in_domain_missing", "out_of_domain"}, f"Unknown absence category: {qid}")
                kinds[kind] += 1
                absence_checks[qid] = {t: corpus.probe(t) for t in row["absence_search_terms"]}
                continue
            require(row["expected_answer"].strip() and groups, f"Missing answer or groups: {qid}")
            require(len({g["group_id"] for g in groups}) == len(groups), f"Duplicate group: {qid}")
            group_docs = {}
            for g in groups:
                require(g["answer_point"].strip() and g["passages"], f"Missing answer point or passage: {qid}")
                groups_total += 1
                group_docs[g["group_id"]] = {p["doc_id"] for p in g["passages"]}
                for p in g["passages"]:
                    passages_total += 1
                    singles, cover = corpus.map_passage(p)
                    require(p["matching_chunk_ids"] == singles and p.get("joint_cover_chunk_ids", []) == cover,
                            f"Stale chunk mapping: {qid} {p['passage_id']}")
                    overlapping += len(singles) > 1
                    key = (p["doc_id"], p["section_anchor"])
                    lo, hi = p["char_start"], p["char_end"]
                    for other, a, b in used_spans[key]:
                        require(other == split or hi <= a or b <= lo, f"Cross-split evidence overlap: {qid}")
                    used_spans[key].append((split, lo, hi))
                    quote = normalized(p["text"])
                    require(used_quotes.setdefault(quote, split) == split, f"Cross-split duplicate quote: {qid}")
            require(sorted(set.union(*group_docs.values())) == docs, f"Supporting documents differ: {qid}")
            support_docs.update(docs)
            if row["question_type"] == "multi_document":
                require(len(docs) == 2 and not set.intersection(*group_docs.values()),
                        f"A single source could satisfy all groups: {qid}")
                checks = row["necessity_check"]
                require(sorted(c["doc_id"] for c in checks) == docs, f"Missing necessity check: {qid}")
                hits = {}
                for c in checks:
                    did = c["doc_id"]
                    require(group_docs[c["supplies"]] == {did} and c["missing_if_used_alone"].strip(),
                            f"Incomplete necessity annotation: {qid}")
                    term = c["api_probe"]
                    hits[term] = set(corpus.probe(term))
                    require(did in hits[term] and not (set(docs) - {did}) & hits[term],
                            f"Check distinguishing API on both source pages: {qid} {term}")
                multi_checks[qid] = {"api_probes": list(hits), "pages_mentioning_both": sorted(set.intersection(*hits.values()))}
        require(kinds.keys() == {"in_domain_missing", "out_of_domain"}, f"Missing abstention category: {split}")
        report[split] = dict(questions=len(rows), distribution=types, unanswerable_kinds=kinds,
                             answerable=len(rows)-types["unanswerable"], supporting_documents=len(support_docs),
                             required_groups=groups_total, labeled_passages=passages_total,
                             passages_with_multiple_containing_chunks=overlapping,
                             multi_document_checks=multi_checks, absence_checks=absence_checks)
    return report


def export_review(rows, target):
    fields = ["question_id", "question_type", "answerable", "question", "expected_answer", "group",
              "answer_point", "passage_id", "doc_id", "source_url", "exact_passage", "matching_chunk_ids",
              "joint_cover_chunk_ids", "missing_if_used_alone", "unanswerable_kind",
              "unanswerable_reason", "absence_search_terms", "review_status"]
    with target.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            base = {k: row[k] for k in fields if k in row and k != "absence_search_terms"}
            if not row["answerable"]:
                writer.writerow(dict(base, absence_search_terms=" | ".join(row["absence_search_terms"])))
            missing = {c["doc_id"]: c["missing_if_used_alone"] for c in row.get("necessity_check", [])}
            for g in row["required_evidence_groups"]:
                for p in g["passages"]:
                    writer.writerow(dict(base, group=g["group_id"], answer_point=g["answer_point"],
                                         passage_id=p["passage_id"], doc_id=p["doc_id"], source_url=p["source_url"],
                                         exact_passage=p["text"], matching_chunk_ids=" | ".join(p["matching_chunk_ids"]),
                                         joint_cover_chunk_ids=" + ".join(p.get("joint_cover_chunk_ids", [])),
                                         missing_if_used_alone=missing.get(p["doc_id"], "")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=Path, default=DATA/"processed/chunks.jsonl")
    parser.add_argument("--remap", choices=["dev", "eval"], help="Map one split to --chunks")
    parser.add_argument("--output", type=Path, help="Destination JSONL for remapping")
    parser.add_argument("--export", action="store_true", help="Save validation report and final review CSV")
    args = parser.parse_args()
    if bool(args.remap) != bool(args.output) or (args.remap and args.export):
        parser.error("Use --remap with --output, or validate with optional --export")
    documents = DATA / "processed/documents.jsonl"
    corpus = Corpus(read_rows(documents), read_rows(args.chunks))
    if args.remap:
        updated = remap(read_rows(DATA / (args.remap + ".jsonl")), corpus)
        require(args.output.resolve() not in {(DATA / (s + ".jsonl")).resolve() for s in COUNTS},
                "Write an alternative mapping to a separate output file")
        args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in updated), encoding="utf-8")
        return
    rows = {s: read_rows(DATA / (s + ".jsonl")) for s in COUNTS}
    summary = validate(rows, corpus)
    if args.export:
        hashes = {p.name: fingerprint(p) for p in [documents, args.chunks, DATA/"eval.jsonl", DATA/"dev.jsonl"]}
        report = {"review_status": STATUS, "sha256": hashes, "splits": summary}
        (DATA/"dataset_validation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        export_review(rows["eval"], DATA / "eval_review.csv")
    for s, result in summary.items():
        print(f"{s}: {result['questions']} questions, {result['required_groups']} required evidence groups validated")


if __name__ == "__main__":
    main()
