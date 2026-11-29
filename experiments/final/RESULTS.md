# Frozen held-out results

The current 50-question file was evaluated with the frozen development-selected configuration. Question labels and AI-assisted judgments were human-verified by the project author on 2026-11-30. The administrative eval-044 absence-metadata correction did not change its question, answerability label, retrieved context, model output or metrics; see dataset_note.json.

## Retrieval

Recall measures the fraction of required evidence groups retrieved, macro-averaged over questions. MRR ends at the last returned result. At K=3 the generation system uses BM25.

| Scope | Retriever | R@1 | R@3 | R@5 | R@10 | MRR | Complete@3 |
|---|---|---:|---:|---:|---:|---:|---:|
| all_answerable (n=40) | bm25 | 0.475 | 0.738 | 0.838 | 0.900 | 0.696 | 0.675 |
| all_answerable (n=40) | dense | 0.388 | 0.525 | 0.637 | 0.775 | 0.582 | 0.450 |
| all_answerable (n=40) | hybrid | 0.412 | 0.750 | 0.825 | 0.875 | 0.653 | 0.675 |
| multi_document (n=10) | bm25 | 0.250 | 0.650 | 0.850 | 0.950 | 0.708 | 0.400 |
| multi_document (n=10) | dense | 0.250 | 0.450 | 0.600 | 0.700 | 0.634 | 0.200 |
| multi_document (n=10) | hybrid | 0.300 | 0.650 | 0.800 | 0.900 | 0.746 | 0.400 |

## Generation

| Measure | Count | Denominator | Rate |
|---|---:|---:|---:|
| claim faithfulness | 22 | 30 | 73.3% |
| fully faithful | 9 | 13 | 69.2% |
| citation validity | 19 | 19 | 100.0% |
| correct abstention | 3 | 10 | 30.0% |
| false abstention | 6 | 40 | 15.0% |
| answer coverage | 13 | 50 | 26.0% |
| correctness on answerable | 7 | 40 | 17.5% |
| correctness on returned | 7 | 13 | 53.8% |

## Outcomes by question type

| Type | Answered | Abstained | Invalid | Provider error | Execution error |
|---|---:|---:|---:|---:|---:|
| direct_factual | 8 | 1 | 6 | 0 | 0 |
| multi_document | 2 | 3 | 5 | 0 | 0 |
| paraphrased | 2 | 2 | 6 | 0 | 0 |
| technical_comparison | 1 | 0 | 4 | 0 | 0 |
| unanswerable | 0 | 3 | 7 | 0 | 0 |
| All | 13 | 9 | 28 | 0 | 0 |

Invalid responses exhausted the existing schema/citation retry policy. They receive zero credit on end-to-end correctness and abstention accuracy. Only substantive delivered answers enter the faithfulness denominators. Citation validity measures ID membership. The raw provider attempts and the evidence-only review packets allow separate audits.

![Retrieval performance](retrieval.png)

![Generation outcomes](generation.png)

![Outcomes by type](question_types.png)
