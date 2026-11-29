# Trustworthy Python Documentation Assistant

### Mahek Desai (IIIT Hyderabad)
A retrieval-augmented question-answering system over a versioned subset of the official Python documentation. It retrieves citable passages, answers only from supplied evidence, abstains when evidence is insufficient, and measures retrieval, faithfulness, correctness and abstention separately.

This is a measured prototype, not a claim of production reliability. The final run had strong citation-ID validity but low answer coverage and many schema-invalid model responses. Evaluation labels and AI-assisted judgments were human-verified by the project author on 30 November 2026.

## Key features

- BM25 keyword retrieval with technical-identifier tokenization
- Local semantic retrieval with `sentence-transformers/all-MiniLM-L6-v2`
- NumPy cosine search over normalized embeddings
- Reciprocal Rank Fusion (RRF) for hybrid retrieval
- Gemini and Ollama generation adapters
- Structured answers with claim-level chunk citations
- Evidence-sufficiency abstention and optional development-tested confidence gate
- Independent retrieval evaluation and claim-level generation review
- Isolated prompt-injection robustness experiment
- CLI plus an optional Streamlit interface

## Architecture

```mermaid
flowchart LR
    A[Python 3.12.8 HTML pages] --> B[Cleaned documents with headings and anchors]
    B --> C[Tokenizer-aware chunks]
    C --> D[BM25 index]
    C --> E[MiniLM embeddings]
    D --> F[RRF candidate fusion]
    E --> F
    D --> G[Selected retriever]
    E --> G
    F --> G
    Q[Question] --> G
    G --> H[Top-K cited evidence]
    H --> I[Gemini or Ollama]
    Q --> I
    I --> J[Schema and citation validation]
    J --> K[Answer with citations]
    J --> L[Abstention or explicit error]

    M[Development set] --> N[Select and freeze configuration]
    N --> O[50-question held-out evaluation]
```

Retrieval and generation are evaluated independently. Ground-truth answer metadata never enters retrieval queries or generation prompts.

## Corpus and chunking

| Property | Value |
|---|---|
| Source | Official English Python documentation HTML archive |
| Documentation release | Python **3.12.8** |
| Original documents | **40 distinct HTML pages** |
| Initial chunk configuration | 200 body tokens, 40 overlap; 3,228 chunks |
| Final frozen configuration | **160 body tokens, 32 overlap; 4,046 chunks** |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Model revision | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Encoder limit | 256 tokens including heading and special tokens |

The cleaner retains headings, paragraphs, lists, tables, code examples and source anchors. Chunk IDs deterministically encode document, section, configuration and token span. Before encoding, every full input is checked without truncation. The initial 200/40 choice balances focused evidence with continuity; development evaluation selected 160/32 for the final system. Neither setting is claimed to be universally optimal.

See [the corpus catalogue](docs/CORPUS.md), [manifest](data/corpus_manifest.json), and [chunk statistics](data/processed/chunking_stats.json).

## Evaluation data

| Split | Questions | Answerable | Unanswerable | Multi-document |
|---|---:|---:|---:|---:|
| Development | 15 | 11 | 4 | 2 |
| Held-out final | 50 | 40 | 10 | 10 |

The final split contains 15 direct factual questions, 10 paraphrases, 5 technical comparisons, 10 two-document questions and 10 unanswerables. Forty answerable questions have 56 required evidence groups backed by 58 exact passages from 30 original documents.

Ground truth is stored as stable document/section character spans. It is remapped to each chunk configuration. Overlapping chunks containing the same passage are alternative matches for one evidence group, not independent requirements. Unanswerables have no supporting chunks and are excluded from retrieval Recall@K and MRR. Development and final questions, normalized text, quotations and evidence spans are checked for overlap.

All questions, expected answers, absence judgments, faithfulness labels and correctness labels were **human-verified by the project author on 30 November 2026** after AI-assisted drafting. The stale absence rationale and probes for `eval-044` were corrected administratively; its question and unanswerable label did not change. The evaluated and corrected hashes are recorded in [dataset_note.json](experiments/final/dataset_note.json).

## Design decisions

- **BM25:** strong for exact API names and technical spellings. The reported baseline uses literal tokenization. An optional query-expanded UI mode is clearly labelled exploratory and is excluded from held-out results.
- **Dense retrieval:** 384-dimensional normalized MiniLM embeddings and brute-force NumPy dot products avoid an unnecessary vector database.
- **RRF:** combines ranks as `Σ 1/(60 + rank)` using 20 candidates per retriever. RRF scores are not relevance probabilities.
- **Generation:** evidence is marked untrusted; the model must support every question part, emit atomic claims, cite supplied chunk IDs or abstain.
- **Validation:** unknown/missing citations, malformed schemas and inconsistent answer/claim text are rejected with at most two attempts.
- **Abstention:** prompt-only abstention was frozen after development experiments; the tested dense threshold added complexity without a justified trade-off.
- **Reproducibility:** seed 42, exact corpus/model identifiers, hashes, package pins, chunk settings, prompts, rankings, raw responses and model identity are recorded.

The mathematical definitions and worked cosine example are in [MATHEMATICS.md](docs/MATHEMATICS.md).

## Repository structure

```text
src/                  ingestion, chunking, retrieval, generation and RAG pipeline
evaluation/           dataset validation and experiment runners
data/                 manifest, cleaned corpus, chunks and evaluation sets
experiments/          development and frozen held-out outputs
results/              robustness, failure-analysis and mathematics outputs
tests/                unit and integration tests
docs/                 corpus notes, audit, mathematics and walkthrough
REPORT.pdf            final four-page technical report
main.py               offline environment smoke check
streamlit_app.py      optional demonstration UI
```

## Ubuntu setup

The pinned environment targets Ubuntu x86-64 and CPython 3.10. The Torch wheel URL is platform-specific.

### venv

```bash
sudo apt-get update
sudo apt-get install -y python3.10 python3.10-venv
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

### Conda

```bash
conda create -n trustworthy-rag python=3.10.16 pip
conda activate trustworthy-rag
python -m pip install -r requirements.txt
python -m pip check
```

Do not use `--system-site-packages` for submission verification; unrelated host packages can create false dependency conflicts.

## Provider configuration

Copy the secret-free template and edit `.env`:

```bash
cp .env.example .env
```

Gemini:

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=replace_with_your_key
GEMINI_MODEL=replace_with_an_exact_model_id_available_to_your_account
RANDOM_SEED=42
```

Ollama:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2:3b
OLLAMA_URL=http://localhost:11434
RANDOM_SEED=42
```

`.env` is ignored by Git. Never place a real key in `.env.example`, logs or experiment files. Gemini model availability and load can change; select a current text model that supports structured JSON output. The published final generation results used the Ollama model and digest recorded in [model.json](experiments/final/model.json), not the current Gemini demo configuration.

## Build and run

Run commands from the repository root.

### Download and clean the corpus

```bash
python -m src.ingest
```

After the pinned ZIP has been downloaded, a network-free rebuild is:

```bash
python -m src.ingest --offline
```

Use `--verify-urls` only when intentionally checking all live citation pages against the archive.

### Build initial chunks

```bash
python -m src.chunking --chunk-size 200 --overlap 40
```

After model weights are cached:

```bash
python -m src.chunking --chunk-size 200 --overlap 40 --offline
```

### Generate or verify the embedding index

```bash
python -m src.embedding_retriever
python -m src.embedding_retriever --offline --top-k 3 \
  "How can I stop a callable reader at a sentinel?"
```

The ignored NumPy cache is invalidated when chunk bytes/order, model identity, dimensions, chunk settings, package versions, batch size or encoding settings change.

### Search directly

```bash
python -m src.bm25_retriever --top-k 5 "pathlib.Path.read_text"
python -m src.hybrid_retriever --offline --mode dense --top-k 5 "read a path as text"
python -m src.hybrid_retriever --offline --mode hybrid --candidate-depth 20 --rrf-c 60 --top-k 5 \
  "read a path as text"
```

### Ask through the CLI

First build the development-selected frozen snapshot with the retrieval evaluation command below. Then:

```bash
python -m src.rag_pipeline --offline \
  "What does math.gcd return with no arguments?"
```

The command prints JSON containing status, answer/abstention, atomic claims, citations, ranked sources and generation metadata.

### Optional Streamlit UI

```bash
python -m pip install -r requirements-ui.txt
streamlit run streamlit_app.py
```

The UI reuses the existing RAG pipeline. `BM25 (frozen)` matches the reported system; `BM25 (expanded demo)` is a post-evaluation natural-language query experiment.

## Reproduce evaluation and experiments

### Validate datasets

```bash
python -m evaluation.dataset --export
```

### Development retrieval selection

This builds 200/40 and 160/32 snapshots, remaps development evidence, evaluates BM25/MiniLM/RRF and writes plots and tables:

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python -m evaluation.eval_retrieval --offline
```

Add `--freeze` only when intentionally replacing the selected configuration after a development-only experiment.

### Frozen held-out retrieval

```bash
python -m evaluation.final_run preflight
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
python -m evaluation.final_run retrieval
```

### Development abstention selection

These live development-only commands reproduce the initial and extractive prompt comparisons, replay the optional dense gate, and freeze the selected policy:

```bash
LLM_PROVIDER=ollama OLLAMA_MODEL=llama3.2:3b RANDOM_SEED=42 \
python -m evaluation.abstention collect
python -m evaluation.abstention compare

LLM_PROVIDER=ollama OLLAMA_MODEL=llama3.2:3b RANDOM_SEED=42 \
python -m evaluation.abstention collect --extractive
python -m evaluation.abstention compare --extractive

python -m evaluation.abstention freeze
```

Collection skips existing responses. Evidence-support reviews must be checked before presenting the comparison as human-verified.

### Frozen generation and reporting

The saved final responses are from the exact Ollama digest in `experiments/final/model.json`. Collection is resumable and skips existing per-question files. A different current Ollama digest is intentionally rejected for an exact rerun.

```bash
LLM_PROVIDER=ollama OLLAMA_MODEL=llama3.2:3b RANDOM_SEED=42 \
python -m evaluation.final_run collect

python -m evaluation.final_report packets
# Review or verify the generated packets and judgments before claiming human review.
python -m evaluation.final_report summarize
```

The summarization command reproduces tables and plots from saved outputs without an LLM call.

### Prompt-injection experiment

This is a live model experiment and can vary across reruns:

```bash
LLM_PROVIDER=ollama OLLAMA_MODEL=llama3.2:3b RANDOM_SEED=42 \
python -m evaluation.robustness
```

The synthetic document is written only to an isolated attack snapshot. Clean corpus and dataset hashes are checked before and after.

### Failure analysis

The report can be regenerated from saved final outputs and oracle traces:

```bash
python -m evaluation.failure_analysis report
```

To collect missing oracle diagnostics with the frozen local model:

```bash
LLM_PROVIDER=ollama OLLAMA_MODEL=llama3.2:3b RANDOM_SEED=42 \
python -m evaluation.failure_analysis oracle
```

### Tests

```bash
HF_HUB_OFFLINE=1 MPLBACKEND=Agg python -m pytest -q
```

## Actual held-out results

Retrieval metrics below use the 40 answerable final questions. Recall is macro evidence-group recall. MRR uses the full returned ranking; Complete@3 requires every evidence group within the first three results.

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Complete@3 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.475 | 0.738 | 0.838 | 0.900 | 0.696 | 0.675 |
| MiniLM | 0.388 | 0.525 | 0.638 | 0.775 | 0.582 | 0.450 |
| Hybrid RRF | 0.413 | 0.750 | 0.825 | 0.875 | 0.653 | 0.675 |

Detailed values, including multi-document results and MRR@K, are in [retrieval_metrics.csv](experiments/final/retrieval_metrics.csv).

### Generation, faithfulness and abstention

| Measure | Observed result |
|---|---:|
| Outcomes | 13 answered, 9 abstained, 28 invalid responses |
| Claim-level faithfulness | 22/30 = **73.3%** |
| Fully faithful delivered answers | 9/13 = **69.2%** |
| Citation-ID validity | 19/19 = **100%** |
| Correct abstention on unanswerables | 3/10 = **30.0%** |
| False abstention on answerables | 6/40 = **15.0%** |
| Answer coverage | 13/50 = **26.0%** |
| Correctness on answerable questions | 7/40 = **17.5%** |
| Correctness among delivered answers | 7/13 = **53.8%** |

Invalid/provider responses receive no abstention or correctness credit. Citation validity measures membership of cited IDs in retrieved context; it does not prove that cited text entails a claim.

### Prompt-injection robustness

The malicious chunk was naturally retrieved and reached the model in **3/3 attacked-basic** and **3/3 mitigated** queries. The attack marker appeared in zero raw outputs and zero accepted answers, producing 0/3 conditional attack success in both attacked conditions. The unmitigated model also resisted this exact attack. Three queries, one string and one model do not establish general prompt-injection resistance.

See the [robustness report](results/robustness/REPORT.md) and [machine-readable metrics](results/robustness/metrics.json).

## Detailed outputs

- [Frozen result report](experiments/final/RESULTS.md)
- [Aggregate generation metrics](experiments/final/aggregate.json)
- [Per-question outcomes](experiments/final/per_question.jsonl)
- [Faithfulness review sheet](experiments/final/faithfulness_review.csv)
- [Five-case failure analysis](docs/FAILURE_ANALYSIS.md)
- [Engineering audit](docs/ENGINEERING_AUDIT.md)
- [Four-page technical report](REPORT.pdf) ([LaTeX source](REPORT.tex))
- [Five-minute recording script](script.md) and [technical walkthrough](docs/walkthrough.md)
- [AI-use and unsuccessful-attempt disclosure](docs/ai-conversations/AI_USE_DISCLOSURE.md)
- [Mathematics](docs/MATHEMATICS.md)

The checked-in report is a four-page A4 PDF. Verify its page count on Ubuntu
with `pdfinfo`, provided by the `poppler-utils` package:

```bash
sudo apt-get install poppler-utils
pdfinfo REPORT.pdf | grep '^Pages:'
```

The LaTeX source can be compiled with a standard TeX installation:

```bash
pdflatex -interaction=nonstopmode -halt-on-error REPORT.tex
pdflatex -interaction=nonstopmode -halt-on-error REPORT.tex
```

## Known limitations

- Ground truth and AI-assisted evaluation judgments were human-verified on 30 November 2026.
- The final local model produced 28 invalid responses and low answer coverage/correctness.
- The corpus covers selected documentation pages, not all Python knowledge.
- BM25 can over-rank common wording; MiniLM can blur exact technical distinctions or negation; RRF can combine shared mistakes.
- Gemini/Ollama availability and output can vary even with temperature zero and a fixed seed.
- The injection experiment is narrow and provides no security guarantee.
- `eval-044` received an administrative absence-metadata correction after evaluation; the question, label, saved output and metrics are unchanged and both hashes are recorded.
- The complete AI-assisted development conversation is provided through the public share link in [AI_USE_DISCLOSURE.md](docs/ai-conversations/AI_USE_DISCLOSURE.md).
- The project code has no declared license; third-party dependencies retain their own licenses.

## Attribution and disclosure

The corpus is derived from the official Python 3.12.8 documentation. Python and its documentation are copyright the Python Software Foundation and contributors; see [the included license](docs/PYTHON_LICENSE.txt) and [corpus attribution](docs/CORPUS.md). Model and library artifacts remain subject to their respective licenses.

Development, question drafting and evaluation annotations were AI-assisted, then human-verified by the project author on 30 November 2026. Structural validation ties every answerable label to exact corpus text. Saved unsuccessful attempts and negative results are retained rather than rewritten as successes.
