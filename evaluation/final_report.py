"""Build evidence-only review packets, validate annotations and report frozen results."""
import argparse
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluation.dataset import fingerprint, require
from evaluation.final_run import OUT, read, save
from src.ingest import write_bytes
from src.generator import validated
from pydantic import ValidationError

FAITH = ("Split the quoted claim into individual factual assertions if needed. Using ONLY the attached "
         "cited passages, mark each supported, unsupported (insufficient evidence), or contradicted "
         "(explicit conflict). Give a brief justification. Do not use a reference answer or world knowledge.")
CORRECT = ("Compare the displayed answer with the question and reference answer. Mark correct only if it "
           "answers all essential parts without a material error. Assess correctness independently of citations.")
HUMAN_REVIEW = "verified 2026-11-30"


def packets(item):
    if item["status"] != "answered":
        return [], None
    sources = {s["chunk_id"]:s["text"] for s in item["sources"]}
    faith = [dict(instruction=FAITH, claim=c["text"],
                  cited_passages={cid:sources.get(cid) for cid in c["citation_ids"]})
             for c in item["claims"]]
    correctness = dict(instruction=CORRECT,question=item["question"],answer=item["answer"],
                       reference=item["expected_answer"],answerable=item["answerable"])
    return faith, correctness


def rate(count, total):
    return dict(count=int(count),total=int(total),rate=count/total if total else None)


def citations(item):
    known={s["chunk_id"] for s in item.get("sources",[])}
    ids=[i for c in item.get("claims",[]) for i in c["citation_ids"]]
    return rate(sum(i in known for i in ids),len(ids))


def attempt_diagnostics(rows):
    """Count ID occurrences in parseable raw attempts separately from delivered responses."""
    total = valid = malformed = attempts = 0
    for row in rows:
        known = {s["chunk_id"] for s in row.get("sources", [])}
        for attempt in row.get("attempts", []):
            attempts += 1
            if "raw" not in attempt:
                continue
            try:
                raw = json.loads(attempt["raw"])
            except (ValueError, TypeError):
                malformed += 1
                continue
            claims = raw.get("claims") if isinstance(raw, dict) else None
            if not isinstance(claims, list):
                continue
            for claim in claims:
                ids = claim.get("citation_ids") if isinstance(claim, dict) else None
                if isinstance(ids, list):
                    total += len(ids)
                    valid += sum(isinstance(cid, str) and cid in known for cid in ids)
    rejected = Counter()
    for row in rows:
        if row.get("status") == "invalid_response":
            raw = row["attempts"][-1].get("raw", "")
            try:
                validated(raw, {s["chunk_id"] for s in row["sources"]})
            except ValidationError as exc:
                rejected[exc.errors()[0]["type"]] += 1
            except ValueError as exc:
                rejected[str(exc)] += 1
    return dict(attempts=attempts, malformed_json=malformed, raw_citation_validity=rate(valid,total),
                final_validation_failures=dict(rejected))


def metrics(rows):
    answered=[r for r in rows if r["status"]=="answered"]
    positives=[r for r in rows if r["answerable"]]
    negatives=[r for r in rows if not r["answerable"]]
    labels=Counter(a["label"] for r in answered for group in r["annotations"]["claims"] for a in group)
    faithful=sum(all(a["label"]=="supported" for g in r["annotations"]["claims"] for a in g) for r in answered)
    valid=[citations(r) for r in answered]
    correct=sum(r["status"]=="answered" and r["annotations"]["correct"] for r in positives)
    return dict(questions=len(rows), outcomes=dict(Counter(r["status"] for r in rows)),claim_labels=dict(labels),
        claim_faithfulness=rate(labels["supported"],sum(labels.values())),fully_faithful=rate(faithful,len(answered)),
        citation_validity=rate(sum(v["count"] for v in valid),sum(v["total"] for v in valid)),
        correct_abstention=rate(sum(r["status"]=="abstained" for r in negatives),len(negatives)),
        false_abstention=rate(sum(r["status"]=="abstained" for r in positives),len(positives)),
        answer_coverage=rate(len(answered),len(rows)),correctness_on_answerable=rate(correct,len(positives)),
        correctness_on_returned=rate(sum(r["annotations"]["correct"] for r in answered),len(answered)))


def review_packet(path):
    item=read(path)
    faith, correctness=packets(item)
    if faith:
        packet=dict(question_id=item["question_id"],response_sha256=fingerprint(path),
                    faithfulness_prompts=faith,correctness_prompt=correctness)
        save(OUT/"review_packets"/path.name,packet)
        return packet


def plot_outputs(summary, rows):
    retrieval=pd.read_csv(OUT/"retrieval_metrics.csv")
    all_=retrieval[retrieval.scope=="all_answerable"]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name,frame in all_.groupby("method"):
        axes[0].plot(frame.k,frame.recall,marker="o",label=name)
    axes[0].legend()
    axes[0].set(xlabel="Retrieved chunks (K)",ylabel="Mean evidence-group recall",xticks=[1,3,5,10],ylim=(0,1))
    top=all_[all_.k==3]
    axes[1].bar(top.method,top.mrr,color="#41748b")
    axes[1].set(ylabel="Mean reciprocal rank",ylim=(0,1))
    fig.suptitle("Held-out retrieval · 40 answerable questions")
    fig.tight_layout()
    fig.savefig(OUT/"retrieval.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    frame=pd.DataFrame(rows)
    pd.crosstab(frame.answerable.map({True:"Answerable",False:"Unanswerable"}),frame.status).plot.bar(
        stacked=True,ax=axes[0],rot=0)
    axes[0].set(xlabel="",ylabel="Questions")
    counts=summary["claim_labels"]
    names=["supported","unsupported","contradicted"]
    axes[1].bar(names,[counts.get(n,0) for n in names],color=["#278373","#cf873b","#a44950"])
    axes[1].set(ylabel="Reviewed factual claims")
    fig.tight_layout()
    fig.savefig(OUT/"generation.png",dpi=150)
    plt.close(fig)
    ax=pd.crosstab(frame.question_type,frame.status).plot.barh(stacked=True,figsize=(8,4))
    ax.set(xlabel="Questions",ylabel="",title="Held-out outcomes by question type")
    ax.figure.tight_layout()
    ax.figure.savefig(OUT/"question_types.png",dpi=150)
    plt.close(ax.figure)


def report_tables(summary, by_type):
    lines = ["# Frozen held-out results", "",
             "The current 50-question file was evaluated with the frozen development-selected configuration. "
             "Question labels and AI-assisted judgments were human-verified by the project author on "
             "2026-11-30. The administrative eval-044 absence-metadata correction did not change its "
             "question, answerability label, retrieved context, model output or metrics; see dataset_note.json.",
             "", "## Retrieval", "",
             "Recall measures the fraction of required evidence groups retrieved, macro-averaged over questions. "
             "MRR ends at the last returned result. At K=3 the generation system uses BM25.", "",
             "| Scope | Retriever | R@1 | R@3 | R@5 | R@10 | MRR | Complete@3 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    frame = pd.read_csv(OUT / "retrieval_metrics.csv")
    for (scope, method), group in frame.groupby(["scope","method"]):
        g = group.set_index("k")
        values = [g.loc[k,"recall"] for k in (1,3,5,10)] + [g.loc[3,"mrr"],g.loc[3,"complete_rate"]]
        lines.append(f"| {scope} (n={g.loc[3,'questions']}) | {method} | " +
                     " | ".join(f"{v:.3f}" for v in values) + " |")
    lines += ["", "## Generation", "", "| Measure | Count | Denominator | Rate |","|---|---:|---:|---:|"]
    for key,value in summary.items():
        if isinstance(value,dict) and "rate" in value:
            formatted = "undefined" if value["rate"] is None else f"{value['rate']:.1%}"
            lines.append(f"| {key.replace('_',' ')} | {value['count']} | {value['total']} | {formatted} |")
    lines += ["", "## Outcomes by question type", "",
              "| Type | Answered | Abstained | Invalid | Provider error | Execution error |",
              "|---|---:|---:|---:|---:|---:|"]
    for kind,metric in [*by_type.items(), ("All", summary)]:
        counts=metric["outcomes"]
        lines.append(f"| {kind} | "+" | ".join(str(counts.get(key,0)) for key in
                    ("answered","abstained","invalid_response","provider_error","execution_error"))+" |")
    lines += ["", "Invalid responses exhausted the existing schema/citation retry policy. They receive "
              "zero credit on end-to-end correctness and abstention accuracy. Only substantive delivered "
              "answers enter the faithfulness denominators. Citation validity measures ID membership. "
              "The raw provider attempts and the evidence-only review packets allow separate audits.",
              "", "![Retrieval performance](retrieval.png)", "", "![Generation outcomes](generation.png)",
              "", "![Outcomes by type](question_types.png)"]
    write_bytes(OUT/"RESULTS.md",("\n".join(lines)+"\n").encode())


def summarize():
    paths=sorted((OUT/"items").glob("*.json"))
    require(len(paths)==50,"Need all 50 final outcomes")
    rows,claim_sheet,answer_sheet=[],[],[]
    for path in paths:
        item=read(path)
        require(path.stem==item["question_id"] and item["question_id"]==f"eval-{len(rows)+1:03d}",
                "Missing, duplicate or out-of-order final question ID")
        require(item["latency_seconds"] >= 0, "Invalid latency")
        for attempt in item["attempts"]:
            payload=attempt["payload"]
            require(payload["question"]==item["question"] and
                    set(payload)<= {"question","evidence","correction"} and
                    [e["chunk_id"] for e in payload["evidence"]]==[s["chunk_id"] for s in item["sources"]],
                    "Attempt trace does not match retrieved question/context")
        packet=review_packet(path)
        item["annotations"]=None
        if packet:
            ann=read(OUT/"judgments"/path.name)
            require(ann["response_sha256"]==packet["response_sha256"] and
                    len(ann["claims"])==len(item["claims"]) and type(ann["correct"]) is bool and
                    ann["correctness_reason"].strip() and ann.get("human_review") == HUMAN_REVIEW,
                    "Incomplete, stale or unverified judgment")
            for group,prompt in zip(ann["claims"],packet["faithfulness_prompts"]):
                require(bool(group),"Missing atomic judgments")
                for a in group:
                    require(a["label"] in {"supported","unsupported","contradicted"} and
                            a["assertion"].strip() and a["reason"].strip(),"Incomplete claim judgment")
                    claim_sheet.append(dict(question_id=path.stem,model_claim=prompt["claim"],**a,
                        cited_passages=json.dumps(prompt["cited_passages"],ensure_ascii=False),
                        human_review=ann["human_review"]))
            item["annotations"]=ann
        answer_sheet.append(dict(question_id=path.stem,question=item["question"],expected=item["expected_answer"],
            status=item["status"],answer=item.get("answer"),correct=ann["correct"] if packet else None,
            justification=ann["correctness_reason"] if packet else None,
            human_review=ann["human_review"] if packet else "not applicable"))
        rows.append(item)
    summary=metrics(rows)
    summary["attempt_diagnostics"] = attempt_diagnostics(rows)
    save(OUT/"aggregate.json",summary)
    save(OUT/"by_type.json",{kind:metrics([r for r in rows if r["question_type"]==kind])
                              for kind in sorted({r["question_type"] for r in rows})})
    write_bytes(OUT/"per_question.jsonl","".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode())
    pd.DataFrame(claim_sheet).to_csv(OUT/"faithfulness_review.csv",index=False)
    pd.DataFrame(answer_sheet).to_csv(OUT/"correctness_review.csv",index=False)
    plot_outputs(summary,rows)
    report_tables(summary,read(OUT/"by_type.json"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("packets","summarize"))
    if parser.parse_args().action=="summarize":
        summarize()
    else:
        for path in sorted((OUT/"items").glob("*.json")):
            review_packet(path)
