# AI use disclosure

This project was developed with extensive AI assistance through ChatGPT/Codex.
The project author reviewed the final evaluation ground truth and AI-assisted
judgments on 30 November 2026. AI assistance did not replace the saved
experiment outputs: reported metrics are calculated from the committed corpus,
datasets, rankings, model responses and review annotations.

## Work completed with AI assistance

- repository planning, scaffolding and documentation;
- corpus ingestion, cleaning and tokenizer-aware chunking;
- BM25, MiniLM and Reciprocal Rank Fusion implementation;
- evaluation-dataset drafting and passage-to-chunk mapping;
- retrieval, generation, abstention and faithfulness evaluation code;
- prompt-injection experiment design;
- failure-analysis tooling and oracle-context diagnostics;
- tests, engineering audit, README, technical report and recording script.

## Important unsuccessful or negative attempts retained in the repository

- Early dependency installation in an isolated environment timed out while
  downloading packages. Resolution succeeded, but the audit does not claim a
  completed clean installation.
- An early Gemini demo configuration produced provider errors. Provider and
  model settings were moved to `.env`, and the example no longer hardcodes an
  account-dependent model ID.
- BM25 failed on some natural-language questions even when dense or hybrid
  retrieval found the relevant chunk. The frozen BM25 results were preserved;
  an expanded-query UI option is explicitly labelled exploratory.
- The local final model returned 28 schema-invalid responses. These were not
  converted into abstentions or hidden from the reported results.
- A stale dataset fingerprint and the mismatched `eval-044` absence rationale
  were found during audit. The evaluated hash is preserved, the rationale was
  corrected after human review, and the administrative correction is recorded
  separately from the held-out metrics.
- The prompt-injection marker was not emitted even in the basic attacked
  condition. The report therefore does not claim that mitigation caused the
  observed resistance or that the system is generally secure.

## Complete AI conversation

The complete project conversation, including unsuccessful attempts and
corrections, is available through this public
[ChatGPT share link](https://chatgpt.com/s/cx_6b0c59fed1b88191a7a84a2e2126c1cc).

The link returned HTTP 200 during the final submission check on 30 November
2026. No API keys or `.env` contents are included in this repository file.
