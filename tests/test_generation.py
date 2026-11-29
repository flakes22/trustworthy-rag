import json
import pytest
from src.generator import generate, ProviderFailure
from src.rag_pipeline import ask

GOOD = dict(status="answered", answer="A.", claims=[dict(text="A.", citation_ids=["x"])])
ABSTAIN = dict(status="abstained", answer="Insufficient evidence.", claims=[], abstention_reason="Missing fact.")
EVIDENCE = [dict(chunk_id="x", document_title="Doc", section_title="Section", source_url="url", text="A.")]


class Stub:
    name, model, seed = "stub", "fixture", 42

    def __init__(self, *responses):
        self.responses = iter(responses)

    def request(self, payload):
        assert json.loads(payload)["evidence"] == EVIDENCE
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return value, "fixture"


@pytest.mark.parametrize("response", [GOOD, ABSTAIN])
def test_valid(response):
    out = generate("q", EVIDENCE, Stub(json.dumps(response)))
    assert out["status"] == response["status"] and out["generation"]["attempts"] == 1


@pytest.mark.parametrize("raw", ["bad", json.dumps({**GOOD,"claims":[]}),
    json.dumps({**GOOD,"claims":[dict(text="A.", citation_ids=["other"])]}),
    json.dumps({**GOOD,"answer":"A. Extra fact."})])
def test_invalid(raw):
    out = generate("q", EVIDENCE, Stub(raw,raw))
    assert out["status"] == "invalid_response" and out["generation"]["attempts"] == 2


def test_recovery_and_provider_error():
    assert generate("q", EVIDENCE, Stub("bad",json.dumps(GOOD)))["status"] == "answered"
    assert generate("q", EVIDENCE, Stub(ProviderFailure("HTTP 403")))["status"] == "provider_error"


def test_pipeline():
    class Retriever:
        def search(self, q, k):
            return [dict(**EVIDENCE[0],rank=1,score=2)]
    result = ask("question",Retriever(),Stub(json.dumps(GOOD)),1)
    assert result["sources"][0]["chunk_id"] == result["claims"][0]["citation_ids"][0]


def test_gemini_adapter_with_stub_transport(monkeypatch):
    from types import SimpleNamespace
    from src import generator
    from src.config import Settings

    def create_client(api_key, http_options):
        assert http_options.timeout == 60000 and http_options.retry_options.attempts == 1

        def generate_content(model, contents, config):
            assert model == "configured-model"
            assert json.loads(contents)["evidence"] == EVIDENCE
            assert config.system_instruction == generator.SYSTEM
            assert config.response_json_schema["$defs"]["Claim"]["properties"]["citation_ids"]["items"]["enum"] == ["x"]
            return SimpleNamespace(text=json.dumps(GOOD), model_version="stub-version")

        return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))

    monkeypatch.setattr(generator.genai, "Client", create_client)
    provider = generator.Provider(Settings(42,"INFO","gemini","configured-model","test-placeholder"))
    result = generate("q", EVIDENCE, provider)
    assert result["generation"]["returned_model"] == "stub-version"


def test_answer_can_quote_a_whole_sentence_of_a_longer_cited_claim():
    response = {**GOOD, "claims":[dict(text="Context. A.", citation_ids=["x"])]}
    assert generate("q", EVIDENCE, Stub(json.dumps(response)))["status"] == "answered"
