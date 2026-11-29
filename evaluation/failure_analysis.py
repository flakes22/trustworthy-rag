"""Select observed held-out failures and run frozen oracle-context diagnostics."""
import argparse
import csv
import json
from time import perf_counter

from evaluation.dataset import fingerprint, require
from evaluation.final_run import RecordingProvider
from src.config import ROOT, load_settings
from src.generator import generate
from src.ingest import write_json

FINAL = ROOT / "experiments/final/per_question.jsonl"
POLICY = ROOT / "experiments/abstention-dev/frozen_abstention.json"
OUT = ROOT / "results/oracle_diagnostics"
CSV = ROOT / "results/failure_analysis.csv"
DOC = ROOT / "docs/FAILURE_ANALYSIS.md"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def labels(row):
    return [item["label"] for group in row["annotations"]["claims"] for item in group]


def failure_priority(row):
    """Lower tuples are more serious; successful outcomes are excluded."""
    annotation = row.get("annotations")
    if row["status"] == "answered" and annotation and not annotation["correct"]:
        claim_labels = labels(row)
        if "contradicted" in claim_labels:
            return 0, -claim_labels.count("unsupported"), row["question_id"]
        if "unsupported" in claim_labels:
            return 1, -claim_labels.count("unsupported"), row["question_id"]
        return 2, 0, row["question_id"]
    if row["answerable"] and row["status"] == "abstained":
        return 3, 0, row["question_id"]
    if not row["answerable"] and row["status"] == "invalid_response":
        return 4, 0, row["question_id"]
    if row["status"] in ("invalid_response", "provider_error", "execution_error"):
        return 5, 0, row["question_id"]
    return None


def normalize(text):
    return " ".join(text.split())


def group_retrieved(group, sources):
    retrieved_ids = {source["chunk_id"] for source in sources}
    retrieved_texts = [normalize(source["text"]) for source in sources]
    for passage in group["passages"]:
        if any(cid in retrieved_ids for cid in passage["matching_chunk_ids"]):
            return True
        cover = passage.get("joint_cover_chunk_ids", [])
        if cover and all(cid in retrieved_ids for cid in cover):
            return True
        # A nearby overlapping chunk can contain the stable passage even when the
        # evaluation mapping lists a different chunk as its canonical match.
        passage_text = normalize(passage["text"])
        if passage_text and any(passage_text in text for text in retrieved_texts):
            return True
    return False


def classification(row):
    complete = all(group_retrieved(group, row["sources"])
                   for group in row["required_evidence_groups"])
    if complete:
        return "Generation failure", False, "All required evidence groups were present in the top-three context."
    return "Retrieval failure", True, "At least one required evidence group was absent from the top-three context."


def selected():
    rows = read_jsonl(FINAL)
    require(len(rows) == 50 and len({r["question_id"] for r in rows}) == 50,
            "Expected 50 distinct final results")
    candidates = [(failure_priority(row), row) for row in rows if failure_priority(row) is not None]
    return [row for _, row in sorted(candidates, key=lambda item: item[0])[:5]]


def oracle_evidence(row):
    evidence = []
    for group in row["required_evidence_groups"]:
        for passage in group["passages"]:
            evidence.append({
                "chunk_id": "oracle:" + passage["passage_id"],
                "document_title": passage["doc_id"],
                "section_title": passage["section_anchor"],
                "source_url": passage["source_url"],
                "text": passage["text"],
            })
    return evidence


def run_oracle():
    policy = json.loads(POLICY.read_text())
    provider = RecordingProvider(load_settings(), policy["system_instruction"])
    require((provider.name, provider.model, provider.seed) ==
            (policy["provider"], policy["model"], policy["seed"]), "Provider differs from frozen settings")
    for row in selected():
        path = OUT / (row["question_id"] + ".json")
        if path.exists():
            continue
        provider.trace = []
        evidence = oracle_evidence(row)
        start = perf_counter()
        result = generate(row["question"], evidence, provider)
        write_json(path, {
            "diagnostic": "oracle context; excluded from held-out metrics",
            "question_id": row["question_id"],
            "question": row["question"],
            "expected_answer": row["expected_answer"],
            "final_response_sha256": fingerprint(ROOT / "experiments/final/items" /
                                                 (row["question_id"] + ".json")),
            "model": provider.model,
            "seed": provider.seed,
            "temperature": 0,
            "oracle_evidence": evidence,
            "result": result,
            "attempts": provider.trace,
            "latency_seconds": perf_counter() - start,
        })
        print(row["question_id"], result["status"], flush=True)


def json_text(value):
    return json.dumps(value, ensure_ascii=False)


def report():
    reviews = json.loads((OUT / "reviews.json").read_text())
    fields = [
        "priority", "question_id", "question_type", "question", "expected_answer",
        "ground_truth_supporting_passages", "retrieved_chunks", "generated_answer", "citations",
        "faithfulness_annotation", "primary_classification", "mixed_cause", "failure_reason",
        "proposed_improvement", "oracle_status", "oracle_answer", "oracle_improved",
        "oracle_diagnostic",
    ]
    output = []
    for priority, row in enumerate(selected(), 1):
        automatic_primary, _, automatic_evidence = classification(row)
        oracle = json.loads((OUT / (row["question_id"] + ".json")).read_text())
        review = reviews[row["question_id"]]
        primary = review.get("primary_classification", automatic_primary)
        evidence = review.get("evidence_assessment", automatic_evidence)
        support = [{
            "group_id": group["group_id"],
            "answer_point": group["answer_point"],
            "passages": [{
                "passage_id": p["passage_id"], "text": p["text"], "source_url": p["source_url"]
            } for p in group["passages"]],
        } for group in row["required_evidence_groups"]]
        retrieved = [{
            "rank": source["rank"], "score": source["score"], "chunk_id": source["chunk_id"],
            "title": source["document_title"], "section": source["section_title"],
            "source_url": source["source_url"], "text": source["text"],
        } for source in row["sources"]]
        citations = [cid for claim in row["claims"] for cid in claim["citation_ids"]]
        output.append({
            "priority": priority, "question_id": row["question_id"],
            "question_type": row["question_type"], "question": row["question"],
            "expected_answer": row["expected_answer"],
            "ground_truth_supporting_passages": json_text(support),
            "retrieved_chunks": json_text(retrieved),
            "generated_answer": row["answer"], "citations": json_text(citations),
            "faithfulness_annotation": json_text(row["annotations"]),
            "primary_classification": primary,
            "mixed_cause": review["mixed_cause"],
            "failure_reason": review["failure_reason"] + " " + evidence,
            "proposed_improvement": review["proposed_improvement"],
            "oracle_status": oracle["result"]["status"],
            "oracle_answer": oracle["result"].get("answer"),
            "oracle_improved": review["oracle_improved"],
            "oracle_diagnostic": review["oracle_diagnostic"],
        })
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)

    lines = [
        "# Failure analysis",
        "",
        "This analysis uses the saved frozen evaluation outputs. It does not change the final "
        "questions, retriever, prompt, model settings or reported metrics. Ground truth and "
        "faithfulness annotations were AI-assisted and human-verified by the project author on 2026-11-30.",
        "",
        "## Selection method",
        "",
        "All 50 final records were inspected. Genuine failures were ordered by: (1) delivered "
        "answers containing contradicted claims, (2) delivered answers containing unsupported "
        "claims, with more unsupported assertions first, (3) other incorrect delivered answers, "
        "(4) false abstentions, (5) invalid responses on unanswerable questions, and (6) other "
        "execution or validation failures. Ties use question ID. This selects substantive, "
        "reviewable answer failures before lower-information validation failures.",
        "",
        "No unanswerable question received an accepted factual answer: three were correctly "
        "abstained and seven ended as invalid responses. Therefore there was no observed case in "
        "which the model answered an unanswerable question to investigate among the five "
        "delivered-answer failures.",
    ]
    for item in output:
        row = next(r for r in selected() if r["question_id"] == item["question_id"])
        lines += [
            "", f"## {item['priority']}. {item['question_id']} · {item['primary_classification']}",
            "", f"**Question ({item['question_type']}):** {item['question']}",
            "", f"**Expected answer:** {item['expected_answer']}",
            "", "**Ground-truth support:**",
        ]
        for group in row["required_evidence_groups"]:
            for passage in group["passages"]:
                lines.append(f"- {group['group_id']} · [{passage['passage_id']}]"
                             f"({passage['source_url']}): “{passage['text']}”")
        lines += ["", "**Retrieved context:**"]
        for source in row["sources"]:
            lines.append(f"- Rank {source['rank']}, BM25 {source['score']:.6f} · "
                         f"[{source['chunk_id']}]({source['source_url']}): “{source['text']}”")
        lines += [
            "", f"**Generated answer:** {item['generated_answer']}",
            "", f"**Citations:** {item['citations']}",
            "", f"**Faithfulness annotation:** {item['faithfulness_annotation']}",
            "", f"**Observed cause:** {item['failure_reason']}",
            "", f"**Mixed cause:** {item['mixed_cause']}",
            "", f"**Oracle-context diagnostic:** {item['oracle_diagnostic']} "
                f"Status: {item['oracle_status']}. Answer: {item['oracle_answer']}",
            "", f"**Proposed improvement:** {item['proposed_improvement']}",
        ]
    lines += [
        "", "## Recurring weaknesses",
        "",
        "- Closely related chunks can displace the exact passage. This caused the primary "
        "retrieval failure for the set method contracts. Generator-state facts were available "
        "across two retrieved chunks, so that case remains a generation failure.",
        "- When exact evidence was present, the model sometimes reversed a condition, copied "
        "example-specific details as a general rule, or omitted one part of a multi-part question.",
        "- Valid citation IDs did not prevent unsupported or contradicted claims.",
        "- Oracle context improved some cases but did not make generation reliable in every trial. "
        "Retrieval and generation therefore both contribute to observed error.",
        "",
        "Realistic improvements are to retrieve deeper before a small reranking step, favor exact "
        "API sections for method-contract questions, validate that every question part has a cited "
        "claim, and simplify the output schema that caused many invalid responses. These are "
        "post-evaluation recommendations; the frozen held-out results remain unchanged.",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("oracle", "report"))
    if parser.parse_args().action == "oracle":
        run_oracle()
    else:
        report()
