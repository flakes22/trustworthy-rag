"""Collect live development responses once, then replay a pre-generation gate."""
import argparse
import json
from collections import Counter

import numpy as np

from evaluation.dataset import read_rows, fingerprint
from src.config import ROOT, load_settings
from src.embedding_retriever import EmbeddingRetriever
from src.generator import SYSTEM, EXTRACTIVE_SYSTEM, Provider
from src.abstention import gate_decision
from src.hybrid_retriever import load_retriever
from src.ingest import sha256, write_json
from src.rag_pipeline import FROZEN, ask

OUT = ROOT / "experiments/abstention-dev"
DEV = ROOT / "data/dev.jsonl"


def collect(system=SYSTEM):
    config = json.loads(FROZEN.read_text())
    folder = ROOT / config["processed_dir"]
    if fingerprint(folder / "chunks.jsonl") != config["settings"]["chunks_sha256"]:
        raise ValueError("Frozen chunks differ")
    retriever = load_retriever(config["mode"], folder, offline=True)
    dense = EmbeddingRetriever(folder, offline=True)
    provider = Provider(load_settings(), system)
    manifest = dict(dev_sha256=fingerprint(DEV), retrieval_sha256=fingerprint(FROZEN),
                    chunks_sha256=dense.settings["chunks_sha256"], provider=provider.name,
                    model=provider.model, seed=provider.seed, temperature=0,
                    prompt_sha256=sha256(system.encode()), system_instruction=system,
                    embedding_revision=dense.settings["revision"])
    if (OUT / "run.json").exists() and json.loads((OUT / "run.json").read_text()) != manifest:
        raise ValueError("Existing run settings differ")
    write_json(OUT / "run.json", manifest)
    for row in read_rows(DEV):
        q = row["question"]
        path = OUT / "responses" / (row["question_id"] + ".json")
        if path.exists():
            continue
        score = None
        try:
            score = dense.search(q, 1)[0]["score"]
            result = ask(q, retriever, provider, config["top_k"])
        except Exception as error:
            result = dict(status="execution_error", error=type(error).__name__)
        write_json(path, dict(question_id=row["question_id"], max_cosine=score, **result))
        print(row["question_id"], result["status"], flush=True)


def metrics(rows):
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if r["status"] == "answered"]

    def rate(count, total):
        return {"count": count, "total": total, "rate": count / total if total else None}

    return dict(correct_abstention=rate(sum(r["status"] == "abstained" for r in unanswerable), len(unanswerable)),
                false_abstention=rate(sum(r["status"] == "abstained" for r in answerable), len(answerable)),
                coverage=rate(len(answered), len(rows)),
                supported_answer_rate=rate(sum(r["supported"] for r in answered), len(answered)),
                outcomes=dict(Counter(r["status"] for r in rows)))


def compare():
    questions = read_rows(DEV)
    results = [json.loads((OUT / "responses" / (q["question_id"] + ".json")).read_text()) for q in questions]
    reviews = json.loads((OUT / "support_reviews.json").read_text())
    run = json.loads((OUT / "run.json").read_text())
    if fingerprint(DEV) != run["dev_sha256"] or fingerprint(FROZEN) != run["retrieval_sha256"]:
        raise ValueError("Development or retrieval snapshot changed")
    threshold = float(np.quantile([r["max_cosine"] for r in results if r["max_cosine"] is not None], 0.25))
    rows, report = {}, {}
    for policy, cutoff in [("prompt", None), ("prompt_with_gate", threshold)]:
        rows[policy] = []
        for q, baseline in zip(questions, results):
            qid = q["question_id"]
            assert baseline["question_id"] == qid
            score = baseline["max_cosine"]
            decision = gate_decision(score, cutoff) if score is not None else None
            result = decision or baseline
            supported = None
            if result["status"] == "answered":
                review = reviews[qid]
                if review["response_sha256"] != fingerprint(OUT / "responses" / (qid + ".json")):
                    raise ValueError(f"Stale evidence review for {qid}")
                supported = review["supported"]
            rows[policy].append(dict(question_id=qid, answerable=q["answerable"], max_cosine=score,
                status=result["status"], reason=result.get("abstention_reason"), error=result.get("error"),
                origin=result.get("abstention_origin") or ("model" if result.get("generation") and
                    result["status"] == "abstained" else None), supported=supported))
        report[policy] = metrics(rows[policy])
    prompt, gated = report["prompt"], report["prompt_with_gate"]
    use_gate = (gated["correct_abstention"]["count"] > prompt["correct_abstention"]["count"] and
                gated["false_abstention"]["count"] <= prompt["false_abstention"]["count"] and
                gated["supported_answer_rate"]["count"] >= prompt["supported_answer_rate"]["count"])
    write_json(OUT / "comparison.json", dict(candidate_threshold=threshold, metrics=report, per_question=rows))
    write_json(OUT / "candidate_policy.json", dict(policy="prompt_with_gate" if use_gate else "prompt",
        threshold=threshold if use_gate else None, feature="max_dense_cosine", **run))


def freeze():
    candidates = []
    for path in (OUT, OUT / "extractive"):
        config = json.loads((path / "candidate_policy.json").read_text())
        comparison = json.loads((path / "comparison.json").read_text())
        candidates.append((config, comparison["metrics"][config["policy"]]))
    first, alternative = candidates
    # A QA configuration must demonstrate at least one supported answer if available.
    better = (alternative[1]["supported_answer_rate"]["count"] > first[1]["supported_answer_rate"]["count"]
              and (first[1]["supported_answer_rate"]["count"] == 0 or
                   alternative[1]["correct_abstention"]["count"] >= first[1]["correct_abstention"]["count"]))
    config = alternative[0] if better else first[0]
    write_json(OUT / "frozen_abstention.json", {**config, "prompt_variant": "extractive" if better else "initial"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("collect", "compare", "freeze"), default="collect", nargs="?")
    parser.add_argument("--extractive", action="store_true", help="Test the extractive sufficiency prompt")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        raise SystemExit(0)
    if args.extractive:
        OUT = OUT / "extractive"
    if args.action == "collect":
        collect(EXTRACTIVE_SYSTEM if args.extractive else SYSTEM)
    else:
        compare()
