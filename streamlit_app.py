"""Optional Streamlit front end for the existing RAG pipeline."""
import json

import streamlit as st

from src.bm25_retriever import BM25Retriever
from src.config import ROOT, load_settings
from src.embedding_retriever import EmbeddingRetriever
from src.generator import Provider
from src.hybrid_retriever import HybridRetriever
from src.ingest import sha256
from src.rag_pipeline import ask

FROZEN_RETRIEVAL = ROOT / "experiments/retrieval-dev/frozen_retrieval.json"
FROZEN_ABSTENTION = ROOT / "experiments/abstention-dev/frozen_abstention.json"


def safe_status_message(status):
    """Return a user-facing message without provider payloads or credentials."""
    return {
        "provider_error": "The configured model provider could not complete the request.",
        "invalid_response": "The model response did not pass schema and citation validation.",
        "execution_error": "The question could not be processed.",
    }.get(status, "The question could not be processed.")


def inline_claim(claim, source_by_id):
    """Render one validated claim followed by links to its supplied evidence."""
    links = []
    for citation_id in claim["citation_ids"]:
        source = source_by_id.get(citation_id)
        if source:
            links.append(f"[{len(links) + 1}]({source['source_url']})")
    suffix = " " + " ".join(links) if links else ""
    return claim["text"] + suffix


@st.cache_resource(show_spinner="Loading the frozen corpus and retrieval indexes…")
def load_demo():
    retrieval = json.loads(FROZEN_RETRIEVAL.read_text())
    abstention = json.loads(FROZEN_ABSTENTION.read_text())
    folder = ROOT / retrieval["processed_dir"]
    chunks_path = folder / "chunks.jsonl"
    if sha256(chunks_path.read_bytes()) != retrieval["settings"]["chunks_sha256"]:
        raise ValueError("The frozen chunk snapshot does not match its configuration.")
    if (sha256(FROZEN_RETRIEVAL.read_bytes()) != abstention["retrieval_sha256"] or
            sha256(abstention["system_instruction"].encode()) != abstention["prompt_sha256"]):
        raise ValueError("The frozen prompt or retrieval configuration has changed.")

    dense = EmbeddingRetriever(folder, offline=True)
    bm25 = BM25Retriever(dense.chunks)
    expanded_bm25 = BM25Retriever(dense.chunks, expand_queries=True)
    hybrid = HybridRetriever(bm25, dense, candidate_depth=20, c=60)
    provider = Provider(load_settings(), abstention["system_instruction"])
    return {
        "retrievers": {
            "BM25 (frozen)": bm25,
            "BM25 (expanded demo)": expanded_bm25,
            "Embeddings": dense,
            "Hybrid RRF": hybrid,
        },
        "provider": provider,
        "retrieval": retrieval,
        "abstention": abstention,
    }


def debug_rows(retrievers, question, top_k):
    """Use public retriever interfaces to expose each method's native score."""
    rows = []
    for method, retriever in retrievers.items():
        for hit in retriever.search(question, top_k):
            row = {
                "method": method,
                "rank": hit["rank"],
                "chunk_id": hit["chunk_id"],
                "score": hit["score"],
                "BM25 score": None,
                "cosine similarity": None,
                "hybrid score": None,
                "BM25 rank": None,
                "dense rank": None,
            }
            if method.startswith("BM25"):
                row["BM25 score"] = hit["score"]
            elif method == "Embeddings":
                row["cosine similarity"] = hit["score"]
            else:
                row["hybrid score"] = hit["score"]
                components = hit.get("components") or {}
                if components.get("bm25"):
                    row["BM25 score"] = components["bm25"]["score"]
                    row["BM25 rank"] = components["bm25"]["rank"]
                if components.get("dense"):
                    row["cosine similarity"] = components["dense"]["score"]
                    row["dense rank"] = components["dense"]["rank"]
            rows.append(row)
    return rows


st.set_page_config(page_title="Trustworthy Python Docs QA", page_icon="🐍", layout="wide")
st.title("Trustworthy Python Documentation Assistant")
st.caption("Answers are grounded in 40 official Python 3.12.8 documentation pages.")

try:
    demo = load_demo()
except (FileNotFoundError, ValueError, OSError) as exc:
    st.error(f"The demo could not initialize: {exc}")
    st.info("Build the frozen retrieval snapshot and configure a provider in .env, then reload.")
    st.stop()

method = st.sidebar.selectbox("Retrieval method", list(demo["retrievers"]), index=0)
st.sidebar.caption(
    "BM25 (frozen) is the development-selected method. Expanded BM25 removes question "
    "scaffolding and adds singular/plural variants as an exploratory demo; it is not part of "
    "the held-out result. Embeddings and Hybrid RRF use the same chunk snapshot."
)
with st.form("question_form"):
    question = st.text_input("Ask a Python documentation question")
    submitted = st.form_submit_button("Ask")

if submitted:
    if not question.strip():
        st.warning("Enter a nonempty question.")
        st.stop()
    with st.spinner("Retrieving evidence and generating a cited answer…"):
        result = ask(
            question,
            demo["retrievers"][method],
            demo["provider"],
            demo["retrieval"]["top_k"],
            threshold=demo["abstention"]["threshold"],
            dense=demo["retrievers"]["Embeddings"],
        )

    if result["status"] == "answered":
        st.success("Answered from the retrieved documentation")
        source_by_id = {source["chunk_id"]: source for source in result["sources"]}
        for claim in result["claims"]:
            st.markdown(inline_claim(claim, source_by_id))
    elif result["status"] == "abstained":
        st.warning(result["answer"])
        if result.get("abstention_reason"):
            st.caption("Reason: " + result["abstention_reason"])
    else:
        st.error(safe_status_message(result["status"]))

    if result.get("sources"):
        st.subheader("Sources")
        cited_ids = {cid for claim in result.get("claims", []) for cid in claim["citation_ids"]}
        displayed = [s for s in result["sources"] if not cited_ids or s["chunk_id"] in cited_ids]
        for source in displayed:
            label = f"{source['document_title']} — {source['section_title']}"
            with st.expander(label):
                st.markdown(f"[Open the cited documentation section]({source['source_url']})")
                st.code(source["chunk_id"], language=None)
                st.write(source["text"])

    with st.expander("Retrieval debugging"):
        st.caption("Scores are method-specific: BM25, cosine and RRF values are not probabilities.")
        st.dataframe(
            debug_rows(demo["retrievers"], question, demo["retrieval"]["top_k"]),
            hide_index=True,
            width="stretch",
        )
