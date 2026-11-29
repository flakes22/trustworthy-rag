import csv
import json

from evaluation.failure_analysis import CSV, OUT, classification, selected


def test_observed_worst_case_selection_is_stable():
    rows = selected()
    assert [row["question_id"] for row in rows] == [
        "eval-019", "eval-031", "eval-026", "eval-008", "eval-001"
    ]
    assert all(row["status"] == "answered" for row in rows)
    assert all(not row["annotations"]["correct"] for row in rows)


def test_evidence_classification_and_reviewed_override():
    rows = {row["question_id"]: row for row in selected()}
    assert classification(rows["eval-031"])[0] == "Generation failure"
    assert classification(rows["eval-026"])[0] == "Retrieval failure"
    # eval-008 is covered by an overlapping retrieved chunk even though the
    # canonical matching chunk ID differs.
    assert classification(rows["eval-008"])[0] == "Generation failure"
    reviews = json.loads((OUT / "reviews.json").read_text())
    assert reviews["eval-019"]["primary_classification"] == "Generation failure"


def test_failure_csv_contains_five_real_final_records():
    records = list(csv.DictReader(CSV.open()))
    assert len(records) == 5
    assert {record["question_id"] for record in records} == {
        "eval-001", "eval-008", "eval-019", "eval-026", "eval-031"
    }
    assert {record["primary_classification"] for record in records} == {
        "Retrieval failure", "Generation failure"
    }
    assert all(record["retrieved_chunks"] and record["faithfulness_annotation"] for record in records)
