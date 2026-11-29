import pytest
from evaluation.retrieval_metrics import score_question

Q = {"question_id":"dev-example", "question_type":"multi_document", "answerable":True,
     "required_evidence_groups":[{"group_id":"a","passages":[{"matching_chunk_ids":["a","alt"]}]},
                                 {"group_id":"b","passages":[{"matching_chunk_ids":["b"]}]}]}


@pytest.mark.parametrize("ranking,k,recall,rr,complete", [
    (["alt","b"], 3, 1, 1, 1), (["a","alt"], 3, .5, 1, 0),
    (["x","y","b"], 3, .5, 1/3, 0), (["x","y","b"], 1, 0, 1/3, 0),
    ([], 10, 0, 0, 0)])
def test_scores(ranking,k,recall,rr,complete):
    row, = score_question(Q, ranking, [k])
    assert (row["recall"],row["reciprocal_rank"],row["complete"]) == (recall,rr,complete)
    assert row["hit"] == bool(recall)


def test_joint_cover():
    q = {**Q,"required_evidence_groups":[{"group_id":"a","passages":[
        {"matching_chunk_ids":[],"joint_cover_chunk_ids":["x","y"]}]}]}
    first, third = score_question(q, ["y","z","x"], [1,3])
    assert first["hit"] and first["recall"] == 0
    assert third["complete"]


def test_unanswerable_excluded():
    assert score_question({"answerable":False}, ["x"]) == []
