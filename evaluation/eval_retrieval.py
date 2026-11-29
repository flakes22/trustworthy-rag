"""Evaluate retrieval on the development split. Run with python -m evaluation.eval_retrieval."""
import argparse
import gzip
import json
from importlib.metadata import version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluation.dataset import Corpus, fingerprint, read_rows, remap, validate
from evaluation.retrieval_metrics import CUTOFFS, evidence_options, score_question
from src.bm25_retriever import BM25Retriever
from src.chunking import build_chunks
from src.config import DEFAULT_SEED, EXPERIMENTS_DIR, PROCESSED_DIR, ROOT
from src.embedding_retriever import EmbeddingRetriever, load_model
from src.hybrid_retriever import reciprocal_rank_fusion
from src.ingest import write_bytes, write_json

OUTPUT = EXPERIMENTS_DIR / "retrieval-dev"
WINDOWS = ((200, 40), (160, 32))
DEPTHS = (10, 20)
RRF_C = 60
BODY_TOKEN_BUDGET = 1000
KEYS = ["chunk_size", "overlap", "method", "candidate_depth", "k"]


def chunk_snapshot(size, overlap, offline):
    """Reuse a matching primary snapshot, or rebuild a variant in the ignored cache."""
    documents = PROCESSED_DIR / "documents.jsonl"
    stats_path = PROCESSED_DIR / "chunking_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        if (stats["chunk_size"], stats["overlap"], stats["documents_sha256"]) == (
                size, overlap, fingerprint(documents)):
            return PROCESSED_DIR
    folder = ROOT / ".cache" / "retrieval-dev" / f"{size}-{overlap}"
    write_bytes(folder / "documents.jsonl", documents.read_bytes())
    build_chunks(folder, load_model(offline), size, overlap)
    return folder


def macro_averages(items):
    frames = []
    for scope, rows in [("all_answerable", items),
                        ("multi_document", items[items.question_type == "multi_document"])]:
        frame = rows.groupby(KEYS, dropna=False, sort=True).agg(
            questions=("question_id", "size"), recall=("recall", "mean"),
            hit_rate=("hit", "mean"), complete_rate=("complete", "mean"),
            mrr=("reciprocal_rank", "mean"), mrr_at_k=("reciprocal_rank_at_k", "mean"),
            mean_body_tokens=("body_tokens", "mean")).reset_index()
        frames.append(frame.assign(scope=scope))
    return pd.concat(frames, ignore_index=True)


def select_configuration(summary):
    eligible = summary[(summary.scope == "all_answerable") &
                       (summary.chunk_size * summary.k <= BODY_TOKEN_BUDGET)].copy()
    eligible["complexity"] = eligible.method.map({"bm25": 0, "dense": 1, "hybrid": 2})
    # Prefer lower context cost at equal evidence coverage, then the simpler backend.
    return eligible.sort_values(
        ["complete_rate", "recall", "mean_body_tokens", "complexity", "candidate_depth", "chunk_size"],
        ascending=[False, False, True, True, True, True]).iloc[0]


def plot_summary(summary, output):
    all_rows = summary[summary.scope == "all_answerable"]
    fig, axes = plt.subplots(2, len(WINDOWS), figsize=(10, 7), sharex=True, sharey=True)
    for col, (size, overlap) in enumerate(WINDOWS):
        frame = all_rows[(all_rows.chunk_size == size) & (all_rows.overlap == overlap)]
        axes[0, col].set_title(f"{size} tokens / {overlap} overlap")
        for (method, depth), rows in frame.groupby(["method", "candidate_depth"], dropna=False):
            label = {"bm25": "BM25", "dense": "MiniLM", "hybrid": f"RRF (depth {depth:g})"}[method]
            for ax, metric in zip(axes[:, col], ["recall", "complete_rate"]):
                ax.plot(rows.k, rows[metric], marker="o", label=label)
                ax.grid(axis="y", alpha=0.25)
        axes[1, col].set_xlabel("Retrieved chunks (K)")
    axes[0, 0].set_ylabel("Mean evidence-group recall")
    axes[1, 0].set_ylabel("Complete evidence rate")
    axes[0, 0].set(ylim=(-0.03, 1.03), xticks=CUTOFFS)
    fig.suptitle(f"Development retrieval · {int(all_rows.questions.iloc[0])} answerable questions")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(output / "retrieval_performance.png", dpi=160)
    plt.close(fig)

    multi = summary[(summary.scope == "multi_document") & (summary.k == 3)].copy()
    multi["setting"] = [f"{size}/{overlap}  {method}" + (f" {depth:g}" if method == "hybrid" else "")
                        for size, overlap, method, depth in multi[KEYS[:4]].itertuples(index=False, name=None)]
    ax = multi.set_index("setting")[["hit_rate", "complete_rate"]].rename(
        columns={"hit_rate": "Any relevant chunk", "complete_rate": "All evidence groups"}).plot.barh(
        figsize=(8, 5), color=["#447799", "#cc7733"])
    ax.set(xlim=(0, 1.02), xlabel="Fraction of multi-document questions", ylabel="",
           title=f"First hit versus complete evidence at K=3 (n={int(multi.questions.iloc[0])})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.figure.tight_layout()
    ax.figure.savefig(output / "multi_document.png", dpi=160)
    plt.close(ax.figure)


def run(offline, freeze):
    dev_path = ROOT / "data/dev.jsonl"
    questions = read_rows(dev_path)
    documents = read_rows(PROCESSED_DIR / "documents.jsonl")
    snapshots, mappings, item_rows, ranking_rows = {}, {}, [], []
    for size, overlap in WINDOWS:
        folder = chunk_snapshot(size, overlap, offline)
        dense = EmbeddingRetriever(folder, offline=offline)
        bm25 = BM25Retriever(dense.chunks)
        corpus = Corpus(documents, dense.chunks)
        mapped = remap(questions, corpus)
        validate({"dev": mapped}, corpus)
        label = f"{size}-{overlap}"
        snapshots[label] = dict(processed_dir=folder.relative_to(ROOT).as_posix(),
                                settings=dense.settings, max_input_tokens=dense.generation["max_input_tokens"])
        mappings[label] = {}
        for question in mapped:
            if not question["answerable"]:
                continue
            qid = question["question_id"]
            mappings[label][qid] = evidence_options(question)
            # Only the question string crosses the retriever boundary.
            lexical = bm25.search(question["question"], len(dense.chunks))
            semantic = dense.search(question["question"], len(dense.chunks))
            rankings = [("bm25", None, lexical), ("dense", None, semantic)]
            for depth in DEPTHS:
                hybrid = reciprocal_rank_fusion(lexical[:depth], semantic[:depth], c=RRF_C)
                rankings.append(("hybrid", depth, hybrid))
            for method, depth, hits in rankings:
                config = dict(chunk_size=size, overlap=overlap, method=method, candidate_depth=depth)
                ids = [hit["chunk_id"] for hit in hits]
                ranking_rows.append(dict(**config, question_id=qid, chunk_ids=ids))
                for row in score_question(question, ids):
                    body_tokens = sum(hit["token_count"] for hit in hits[:row["k"]])
                    item_rows.append(dict(**config, **row, body_tokens=body_tokens))

    items = pd.DataFrame(item_rows)
    summary = macro_averages(items)
    chosen = select_configuration(summary)
    label = f"{chosen.chunk_size}-{chosen.overlap}"
    bm25_parameters = {k: getattr(bm25.index, k) for k in ("k1", "b", "epsilon")}
    metadata = dict(split="dev", seed=DEFAULT_SEED, dev_sha256=fingerprint(dev_path),
                    requirements_sha256=fingerprint(ROOT / "requirements.txt"),
                    answerable=sum(q["answerable"] for q in questions),
                    excluded_unanswerable=[q["question_id"] for q in questions if not q["answerable"]],
                    chunk_snapshots=snapshots, cutoffs=CUTOFFS, candidate_depths=DEPTHS, rrf_c=RRF_C,
                    rank_bm25_version=version("rank-bm25"), bm25_parameters=bm25_parameters,
                    body_token_budget=BODY_TOKEN_BUDGET)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for frame, filename in [(items, "per_question.csv"), (summary, "retrieval_metrics.csv")]:
        write_bytes(OUTPUT / filename, frame.to_csv(index=False).encode())
    raw = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in ranking_rows)
    write_bytes(OUTPUT / "rankings.jsonl.gz", gzip.compress(raw.encode(), mtime=0))
    write_json(OUTPUT / "evidence_mapping.json", mappings)
    write_json(OUTPUT / "run.json", metadata)
    plot_summary(summary, OUTPUT)
    selected = dict(mode=chosen.method, top_k=int(chosen.k), chunk_size=int(chosen.chunk_size),
                    overlap=int(chosen.overlap), candidate_depth=None if pd.isna(chosen.candidate_depth)
                    else int(chosen.candidate_depth), rrf_c=RRF_C if chosen.method == "hybrid" else None,
                    seed=DEFAULT_SEED, split="dev", dev_sha256=metadata["dev_sha256"],
                    requirements_sha256=metadata["requirements_sha256"], bm25_parameters=bm25_parameters,
                    **snapshots[label])
    if freeze:
        write_json(OUTPUT / "frozen_retrieval.json", selected)
    print(f"Selected {selected['mode']}, {label}, K={selected['top_k']}, depth={selected['candidate_depth']}")
    print(f"Saved results in {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use locally cached model weights")
    parser.add_argument("--freeze", action="store_true", help="Write the development-selected configuration")
    args = parser.parse_args()
    run(args.offline, args.freeze)
