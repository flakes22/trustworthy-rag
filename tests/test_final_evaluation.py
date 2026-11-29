import json

from evaluation.dataset import fingerprint
from evaluation.final_report import metrics, packets
from evaluation.retrieval_metrics import score_question
from evaluation.eval_retrieval import macro_averages
from src.config import ROOT
import pandas as pd
import pytest


def test_final_dataset_provenance_note_matches_current_file():
    note = json.loads((ROOT / "experiments/final/dataset_note.json").read_text())
    assert note["current_eval_sha256"] == fingerprint(ROOT / "data/eval.jsonl")
    assert note["historical_eval_sha256"] != note["current_eval_sha256"]


def fact(answerable, labels, correct, refs):
    return dict(answerable=answerable,status="answered",sources=[{"chunk_id":"a","text":"A."}],
                claims=[{"text":"A.","citation_ids":refs}],annotations={"correct":correct,
                "claims":[[{"label":label} for label in labels]]})


def test_balanced_metrics_separate_claims_answers_errors_and_correctness():
    rows=[fact(True,["supported","contradicted"],True,["a","bad"]),
          fact(True,["supported"],False,["a"]),dict(answerable=True,status="abstained"),
          dict(answerable=True,status="invalid_response"),dict(answerable=False,status="abstained"),
          dict(answerable=False,status="provider_error"),fact(False,["unsupported"],False,["a"])]
    m=metrics(rows)
    for key,want in {"claim_faithfulness":(2,4),"fully_faithful":(1,3),"citation_validity":(3,4),
        "correct_abstention":(1,3),"false_abstention":(1,4),"answer_coverage":(3,7),
        "correctness_on_answerable":(1,4),"correctness_on_returned":(1,3)}.items():
        assert m[key]==dict(count=want[0],total=want[1],rate=want[0]/want[1])
    assert m["claim_labels"]=={"supported":2,"contradicted":1,"unsupported":1}


def test_empty_denominators_are_undefined():
    m=metrics([dict(status="abstained",answerable=False)])
    assert m["fully_faithful"]["rate"] is None and m["claim_faithfulness"]["total"]==0
    assert m["correct_abstention"]["rate"]==1 and m["answer_coverage"]["rate"]==0


def test_review_packets_hide_gold_and_uncited_chunks_from_faithfulness():
    r=fact(True,["supported"],True,["a"])
    r.update(question="Q?",answer="A.",expected_answer="reference")
    r["sources"].append({"chunk_id":"b","text":"uncited"})
    faith,corr=packets(r)
    assert set(faith[0])=={"instruction","claim","cited_passages"}
    assert faith[0]["cited_passages"]=={"a":"A."} and corr["reference"]=="reference"


def test_retrieval_macro_and_multi_denominators():
    q=dict(answerable=True,question_type="multi_document",question_id="m",required_evidence_groups=[
        {"group_id":"one","passages":[{"matching_chunk_ids":["a","alt"]}]},
        {"group_id":"two","passages":[{"matching_chunk_ids":["b"]}]}])
    rows=score_question(q,["x","x2","alt","a","b"])
    rows+=score_question({**q,"question_type":"direct_factual","question_id":"s"},[])
    frame=pd.DataFrame(rows).assign(chunk_size=160,overlap=32,method="bm25",candidate_depth=None,body_tokens=0)
    out=macro_averages(frame)
    multi=out[out.scope=="multi_document"].set_index("k")
    assert list(multi.recall)==[0,.5,1,1] and list(multi.complete_rate)==[0,0,1,1]
    all_=out[(out.scope=="all_answerable") & (out.k==3)].iloc[0]
    assert all_.questions==2 and all_.mrr==pytest.approx(1/6) and all_.recall==.25
    assert all_.hit_rate==.5 and all_.complete_rate==0


def test_raw_citations_include_rejected_attempts():
    from evaluation.final_report import attempt_diagnostics
    row=dict(sources=[{"chunk_id":"a"}],attempts=[{"raw":"bad"},{"error":"timeout"},
             {"raw":'{"claims":[{"citation_ids":["a","unknown",4]}]}'}])
    counts=attempt_diagnostics([row])
    assert counts["attempts"]==3 and counts["malformed_json"]==1
    assert counts["raw_citation_validity"]=={"count":1,"total":3,"rate":1/3}
