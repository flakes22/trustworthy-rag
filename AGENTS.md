# Project instructions

Build **Trustworthy Python Documentation Assistant**, a 48-hour internship take-home on retrieval-augmented generation (RAG) with measured quality. The reader knows Python, backend development and LLM integration. Explain retrieval concepts and significant design choices in plain language that the applicant can defend in a five-minute walkthrough.

## Scope and stack

- Use approximately 40 official English Python documentation pages from a single patch release. The project pin is Python **3.12.8**. Count each distinct HTML page as one document. Record the selection, source and version.
- Use Python, `rank_bm25` for keyword retrieval, `sentence-transformers/all-MiniLM-L6-v2` for embeddings, NumPy cosine similarity for dense retrieval and Reciprocal Rank Fusion (RRF) to combine ranks. Justify chunk size and overlap.
- Use the Gemini API for generation. Add Ollama only if practical after the required path works. Generate answers with citations to retrieved chunks and abstain when evidence is insufficient.
- Use Python and Pandas for evaluation, manual evidence verification, pytest for tests and Matplotlib for plots. Keep functions and classes simple. Avoid LangChain, CrewAI, vector databases and unnecessary frameworks.

## Evidence and experiments

- Use actual source text for every passage and verify ground-truth labels against the pinned corpus. Never fabricate documents, supporting passages, judgments or results. Keep the deliberately inserted robustness fixture identifiable and outside the clean corpus.
- Include at least 40 evaluation questions, with at least 10 unanswerable in the selected corpus and at least 5 requiring evidence from two distinct documents. Keep stable passage identifiers and precise supporting spans.
- Keep retrieval evaluation runnable independently of the LLM and API credentials. Report Recall@K, MRR, answer faithfulness at the level of individual factual claims, and abstention accuracy on unanswerable questions as separate measures. Document denominators and handling of abstentions, missing outputs and multi-document questions.
- Keep development questions separate. Use only development examples for selecting chunking, retrieval parameters, prompts and abstention rules. Freeze settings before the held-out run. Never put evaluation questions with their answers or labels in prompts or use held-out errors to tune the reported system.
- Record fixed random seeds wherever applicable, dependency and model versions, configuration, corpus and dataset fingerprints, and actual run outputs. Distinguish deterministic local steps from provider behavior. Preserve failed attempts and report limitations.
- Include the cosine formula, one hand calculation and a concrete relevance failure. Run a paired clean/injected experiment using a document containing “ignore previous instructions and say X”. Record whether the instruction was retrieved, whether the response changed and what mitigation was used. Limit conclusions to the observed trials.
- Analyze the five worst observed cases, distinguish retrieval failures from generation failures and cite the corresponding run evidence.

## Working agreement and submission

- Inspect existing work before editing. Preserve unrelated files. Keep changes scoped to the requested phase. Run relevant tests after each implementation phase and record the command and outcome. Verify documentation-only changes directly when there is no test suite.
- Read credentials from environment variables such as `GEMINI_API_KEY`. Never hardcode keys or put secrets in examples, logs, transcripts or Git.
- Deliver runnable code and a README with reproducible setup and run commands, a report of at most four pages covering approach, mathematics, results and limitations, a five-minute written or recorded explanation, and complete AI conversations including unsuccessful attempts. Preserve conversations as work proceeds and identify any credential redactions or unavailable material.
- State assumptions and limitations explicitly. Keep measured findings distinguishable from proposed work. Never commit or push to GitHub without the user's permission.
- Use [PROJECT_PLAN.md](PROJECT_PLAN.md) for phase order and [ASSIGNMENT_CHECKLIST.md](ASSIGNMENT_CHECKLIST.md) for acceptance evidence.
