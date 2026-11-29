"""Ask one question using frozen development-selected retrieval and cite the sources."""
import argparse
import json

from src.abstention import abstain, gate_decision
from src.embedding_retriever import EmbeddingRetriever
from src.config import ROOT, load_settings
from src.generator import Provider, generate
from src.hybrid_retriever import load_retriever
from src.ingest import sha256

FROZEN = ROOT / "experiments/retrieval-dev/frozen_retrieval.json"


def ask(question, retriever, provider, top_k, *, threshold=None, dense=None):
    if not question.strip():
        raise ValueError("Provide a nonempty question")
    hits = retriever.search(question, top_k)
    evidence = [{k: h[k] for k in ("chunk_id", "document_title", "section_title", "source_url", "text")}
                for h in hits]
    for item, hit in zip(evidence, hits):
        if hit.get("section_anchor"):
            item["source_url"] += "#" + hit["section_anchor"]
    score = None
    if not evidence:
        response = abstain("Retrieval returned no passages.", "empty_retrieval")
    else:
        if threshold is not None:
            score = dense.search(question, 1)[0]["score"]
        response = gate_decision(score, threshold) or generate(question, evidence, provider)
        if response["status"] == "abstained":
            response.setdefault("abstention_origin", "model")
    return dict(question=question, **response, gate_threshold=threshold, gate_score=score, sources=[dict(**e, rank=h["rank"], score=h["score"],
                components=h.get("components")) for e, h in zip(evidence, hits)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--offline", action="store_true", help="Use cached embedding weights")
    args = parser.parse_args()
    config = json.loads(FROZEN.read_text())
    folder = ROOT / config["processed_dir"]
    try:
        frozen = json.loads((ROOT / "experiments/abstention-dev/frozen_abstention.json").read_text())
        provider = Provider(load_settings(), frozen["system_instruction"])
        if sha256((folder / "chunks.jsonl").read_bytes()) != config["settings"]["chunks_sha256"]:
            raise ValueError("Frozen snapshot mismatch. Rebuild with evaluation.eval_retrieval")
        retriever = load_retriever(config["mode"], folder, offline=args.offline,
                                   candidate_depth=config["candidate_depth"] or 20, c=config["rrf_c"] or 60)
        if (sha256(frozen["system_instruction"].encode()) != frozen["prompt_sha256"] or
                sha256(FROZEN.read_bytes()) != frozen["retrieval_sha256"]):
            raise ValueError("Abstention policy and active prompt or retrieval configuration differ")
        threshold = frozen["threshold"]
        dense = EmbeddingRetriever(folder, offline=args.offline) if threshold is not None else None
        response = ask(args.question, retriever, provider, config["top_k"], threshold=threshold, dense=dense)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, str(error) + "\n")
    response["retrieval"] = {k: config[k] for k in ("mode", "chunk_size", "overlap", "candidate_depth", "rrf_c", "top_k")}
    print(json.dumps(response, indent=2, ensure_ascii=False))
    if response["status"] in ("invalid_response", "provider_error"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
