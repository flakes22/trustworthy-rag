import json

import pytest

from evaluation.abstention import metrics
from src.abstention import gate_decision
from src.generator import ABSTENTION, SYSTEM
from src.rag_pipeline import ask


class Index:
    def __init__(self, text=None):
        self.text = text

    def search(self, q, k):
        return [] if not self.text else [dict(chunk_id="x", document_title="Doc", section_title="A",
            source_url="url", text=self.text, rank=1, score=0.3)]


class Model:
    name, model, seed = "stub", "fixture", 42

    def request(self, payload):
        return json.dumps(dict(status="abstained", answer="Unknown", claims=[],
                               abstention_reason="The evidence omits the requested timing.")), self.model


@pytest.mark.parametrize("question", ["How long does deletion take?", "Who deletes it and how long does it take?"])
def test_missing_essential_evidence(question):
    result = ask(question, Index("The caller deletes it."), Model(), 3)
    assert "even one part" in SYSTEM
    assert result["answer"] == ABSTENTION and result["abstention_origin"] == "model"
    assert not result["claims"] and result["abstention_reason"]


def test_gate_and_empty_retrieval_skip_model():
    assert ask("q", Index(), None, 3)["abstention_origin"] == "empty_retrieval"
    assert ask("q", Index("A"), None, 3, dense=Index("A"), threshold=.4)["abstention_origin"] == "retrieval_gate"
    assert gate_decision(.4, .4) is None


def test_unknown_citation_is_invalid_response():
    class Invalid(Model):
        def request(self, payload):
            return json.dumps(dict(status="answered", answer="Fact.", claims=[
                dict(text="Fact.", citation_ids=["unknown"])])), self.model
    assert ask("q", Index("Fact."), Invalid(), 3)["status"] == "invalid_response"


def test_metrics_include_failures_in_denominators():
    rows = [dict(answerable=False, status=s, supported=None) for s in ("abstained","invalid_response")]
    rows += [dict(answerable=True, status=s, supported=False) for s in ("provider_error","answered","abstained")]
    m = metrics(rows)
    assert m["correct_abstention"]["rate"] == .5 and m["false_abstention"]["rate"] == 1/3
    assert m["coverage"]["rate"] == .2 and m["supported_answer_rate"]["rate"] == 0


def test_paired_replay_and_freeze(tmp_path, monkeypatch):
    from evaluation import abstention as experiment
    from src.ingest import write_json
    from evaluation.dataset import fingerprint
    dev = tmp_path / "dev.jsonl"
    questions = [dict(question_id=f"dev-{i}",answerable=i > 0) for i in range(4)]
    dev.write_text("".join(json.dumps(q)+"\n" for q in questions))
    monkeypatch.setattr(experiment, "DEV", dev)
    monkeypatch.setattr(experiment, "FROZEN", dev)
    for output in (tmp_path, tmp_path / "extractive"):
        monkeypatch.setattr(experiment, "OUT", output)
        write_json(output/"run.json",dict(dev_sha256=fingerprint(dev), retrieval_sha256=fingerprint(dev)))
        write_json(output/"support_reviews.json",{})
        for i, q in enumerate(questions):
            write_json(output/"responses"/(q["question_id"]+".json"),dict(
                question_id=q["question_id"],max_cosine=i/5,status="invalid_response",error="invalid"))
        experiment.compare()
        config=json.loads((output/"candidate_policy.json").read_text())
        assert config["policy"] == "prompt_with_gate" and config["threshold"] == pytest.approx(.15)
        comparison=json.loads((output/"comparison.json").read_text())
        assert comparison["metrics"]["prompt_with_gate"]["outcomes"] == {"invalid_response":3,"abstained":1}
    monkeypatch.setattr(experiment,"OUT",tmp_path)
    experiment.freeze()
    assert json.loads((tmp_path/"frozen_abstention.json").read_text())["prompt_variant"]=="initial"
