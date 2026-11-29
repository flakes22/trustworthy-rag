"""Preflight, collect and score the frozen held-out run. No tuning parameters."""
import argparse
import gzip
import json
from time import perf_counter

import pandas as pd
import requests

from evaluation.dataset import Corpus, fingerprint, read_rows, remap, require, validate
from evaluation.eval_retrieval import macro_averages
from evaluation.retrieval_metrics import score_question
from src import ingest
from src.config import ROOT, load_settings
from src.embedding_retriever import EmbeddingRetriever
from src.generator import Provider, ProviderFailure, MAX_ATTEMPTS, TIMEOUT_SECONDS
from src.hybrid_retriever import load_retriever, reciprocal_rank_fusion
from src.rag_pipeline import FROZEN, ask

OUT = ROOT / "experiments/final"
DATA = ROOT / "data"
POLICY = ROOT / "experiments/abstention-dev/frozen_abstention.json"
read = lambda path: json.loads(path.read_text())
save = ingest.write_json


def preflight():
    retrieval, policy = read(FROZEN), read(POLICY)
    chunks = ROOT / retrieval["processed_dir"] / "chunks.jsonl"
    manifest = read(DATA / "corpus_manifest.json")
    docs_path = DATA / "processed/documents.jsonl"
    docs = read_rows(docs_path)
    pages = ingest.read_selection(DATA / "corpus_pages.txt")
    require(len(manifest["documents"]) == len(docs) == len(pages) == 40, "Document count")
    for page, m, d in zip(pages, manifest["documents"], docs):
        require(m["source_url"] == d["source_url"] == ingest.BASE_URL + page and
                m["doc_id"] == d["doc_id"] == page[:-5] and m["title"] == d["title"] and
                m["documentation_version"] == d["documentation_version"] == "3.12.8" and
                m["content_hash"] == fingerprint(DATA / "raw/3.12.8" / page), "Manifest mismatch")
    require(fingerprint(DATA / "raw/python-3.12.8-docs-html.zip") == manifest["archive_sha256"]
            == ingest.ARCHIVE_SHA256, "Archive digest")
    require(fingerprint(docs_path) == manifest["documents_sha256"] == retrieval["settings"]["documents_sha256"],
            "Document digest")
    require(fingerprint(chunks) == policy["chunks_sha256"] == retrieval["settings"]["chunks_sha256"] and
            fingerprint(FROZEN) == policy["retrieval_sha256"] and fingerprint(DATA/"dev.jsonl")==policy["dev_sha256"]
            and ingest.sha256(policy["system_instruction"].encode()) == policy["prompt_sha256"]
            and fingerprint(ROOT/"requirements.txt")==retrieval["requirements_sha256"], "Freeze mismatch")
    splits = {s: read_rows(DATA/f"{s}.jsonl") for s in ("dev","eval")}
    validate(splits, Corpus(docs, read_rows(DATA/"processed/chunks.jsonl")))
    corpus = Corpus(docs, read_rows(chunks))
    mapped = {s: remap(rows, corpus) for s,rows in splits.items()}
    counts = validate(mapped, corpus)
    dataset_note = read(OUT / "dataset_note.json")
    require(dataset_note["current_eval_sha256"] == fingerprint(DATA / "eval.jsonl"),
            "Dataset provenance note does not match eval.jsonl")
    config = dict(retrieval=retrieval, generation=policy, raw_manifest_sha256=fingerprint(DATA/"corpus_manifest.json"),
                  final_sha256=fingerprint(DATA/"eval.jsonl"),
                  historical_final_sha256=dataset_note["historical_eval_sha256"],
                  validation=counts, human_verified=False, comparison_rrf_c=60, comparison_depth=20,
                  max_attempts=MAX_ATTEMPTS, timeout_seconds=TIMEOUT_SECONDS)
    path = OUT/"preflight.json"
    if path.exists():
        require(read(path)==config,"Existing held-out run has a different configuration")
    save(path, config)
    return config, mapped["eval"]


class RecordingProvider(Provider):
    def request(self, payload):
        attempt = dict(payload=json.loads(payload))
        self.trace.append(attempt)
        try:
            raw, model = super().request(payload)
        except ProviderFailure as exc:
            attempt["error"] = str(exc)
            raise
        attempt.update(raw=raw, returned_model=model)
        return raw, model


def collect(config, rows):
    ret, policy = config["retrieval"], config["generation"]
    settings = load_settings()
    provider = RecordingProvider(settings, policy["system_instruction"])
    require((provider.name, provider.model, provider.seed)==(policy["provider"],policy["model"],policy["seed"]),
            "Set provider/model/seed to frozen values")
    tags = requests.get(provider.url+"/api/tags",timeout=10)
    tags.raise_for_status()
    model = next(m for m in tags.json()["models"] if m["name"]==provider.model)
    path = OUT/"model.json"
    if path.exists():
        require(read(path)["digest"]==model["digest"],"Ollama digest changed during run")
    save(path, model)
    folder = ROOT/ret["processed_dir"]
    index = load_retriever(ret["mode"],folder,offline=True)
    dense = EmbeddingRetriever(folder,offline=True) if policy["threshold"] is not None else None
    for q in rows:
        path = OUT/"items"/(q["question_id"]+".json")
        if path.exists():
            continue
        provider.trace = []
        start = perf_counter()
        try:
            result = ask(q["question"], index, provider, ret["top_k"], threshold=policy["threshold"],dense=dense)
        except Exception as exc:
            result = dict(status="execution_error",error=type(exc).__name__)
        result.update(latency_seconds=perf_counter()-start, attempts=provider.trace)
        result["cited_chunk_ids"] = sorted({cid for c in result.get("claims",[]) for cid in c["citation_ids"]})
        result["citation_validation"] = {"answered":"passed","invalid_response":"schema_or_citation_rejected"}.get(
            result["status"],"not_applicable")
        save(path, {**q, **result})
        print(q["question_id"],result["status"],flush=True)


def retrieval_run(config, questions):
    ret=config["retrieval"]
    folder=ROOT/ret["processed_dir"]
    lexical=load_retriever("bm25",folder)
    dense=EmbeddingRetriever(folder,offline=True)
    items, rankings=[],[]
    for q in questions:
        if not q["answerable"]:
            continue
        a,b=[idx.search(q["question"],len(dense.chunks)) for idx in (lexical,dense)]
        depth=config["comparison_depth"]
        fused=reciprocal_rank_fusion(a[:depth],b[:depth],c=config["comparison_rrf_c"])
        for method,hits in [("bm25",a),("dense",b),("hybrid",fused)]:
            ids=[h["chunk_id"] for h in hits]
            rankings.append(dict(question_id=q["question_id"],method=method,chunk_ids=ids))
            for row in score_question(q,ids):
                items.append(dict(**row,method=method,chunk_size=ret["chunk_size"],overlap=ret["overlap"],
                    candidate_depth=depth if method=="hybrid" else None,
                    body_tokens=sum(h["token_count"] for h in hits[:row["k"]])))
    frame=pd.DataFrame(items)
    frame.to_csv(OUT/"retrieval_items.csv",index=False)
    macro_averages(frame).to_csv(OUT/"retrieval_metrics.csv",index=False)
    ingest.write_bytes(OUT/"rankings.jsonl.gz",gzip.compress(
        "".join(json.dumps(r,separators=(",",":"))+"\n" for r in rankings).encode(),mtime=0))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("preflight","collect","retrieval"))
    action=parser.parse_args().action
    config, questions=preflight()
    if action=="collect":
        collect(config,questions)
    elif action=="retrieval":
        retrieval_run(config,questions)
