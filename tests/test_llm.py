import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from br_tax_rag import llm as module
from br_tax_rag.llm import (
    CAP_USD,
    LUNA,
    MAX_OUTPUT_TOKENS,
    Budget,
    BudgetExceeded,
    CachedLlm,
    FakeLlm,
    LlmError,
    OpenAILlm,
    Reply,
    Request,
    Usage,
    cost_usd,
    load_api_key,
    worst_case_usd,
)

SCHEMA = {"type": "object"}
REQUEST = Request(instructions="Responda.", input="Pergunta?", schema=SCHEMA)


def reply(cost: float = 0.001) -> Reply:
    return Reply(text="{}", status="ok", usage=Usage(), cost_usd=cost, latency_ms=1)


class Counting:
    model = "counting"
    price = LUNA

    def __init__(self, answer: Reply | Exception) -> None:
        self.calls, self.answer = 0, answer

    def complete(self, request: Request) -> Reply:
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def test_the_price_of_each_kind_of_token() -> None:
    million = 1_000_000
    assert cost_usd(Usage(input_tokens=million)) == pytest.approx(0.10)
    assert cost_usd(Usage(input_tokens=million, cached_tokens=million)) == pytest.approx(0.01)
    assert cost_usd(Usage(input_tokens=million, cache_write_tokens=million)) == pytest.approx(0.125)
    # Reasoning is part of the output, never charged twice.
    used = Usage(output_tokens=million, reasoning_tokens=million)
    assert cost_usd(used) == pytest.approx(0.50)


def test_the_worst_case_counts_every_output_token_allowed() -> None:
    assert CAP_USD == 5.0
    assert worst_case_usd(REQUEST) > MAX_OUTPUT_TOKENS * 0.50 / 1_000_000


def test_a_repeated_request_is_neither_called_nor_charged_again(tmp_path: Path) -> None:
    model = Counting(reply(0.002))
    for _ in range(2):
        budget = Budget(tmp_path / "spend.json")
        first = CachedLlm(model, tmp_path / "cache", budget).ask(REQUEST)
        budget.close()
    assert model.calls == 1
    assert first == (reply(0.002), True)
    assert json.loads((tmp_path / "spend.json").read_text())["spent_usd"] == pytest.approx(0.002)


def test_a_different_request_is_a_different_cache_entry(tmp_path: Path) -> None:
    model = Counting(reply())
    cached = CachedLlm(model, tmp_path / "cache", Budget(tmp_path / "spend.json"))
    cached.ask(REQUEST)
    cached.ask(Request(instructions="Responda.", input="Outra?", schema=SCHEMA))
    assert model.calls == 2


def test_it_stops_before_the_call_that_could_pass_the_cap(tmp_path: Path) -> None:
    (tmp_path / "spend.json").write_text(json.dumps({"spent_usd": CAP_USD - 0.0001}))
    model = Counting(reply())
    cached = CachedLlm(model, tmp_path / "cache", Budget(tmp_path / "spend.json"))
    with pytest.raises(BudgetExceeded, match="cap"):
        cached.ask(REQUEST)
    assert model.calls == 0


def test_a_call_that_fails_stays_charged_at_its_worst_case(tmp_path: Path) -> None:
    budget = Budget(tmp_path / "spend.json")
    cached = CachedLlm(Counting(LlmError("boom")), tmp_path / "cache", budget)
    with pytest.raises(LlmError):
        cached.ask(REQUEST)
    budget.close()
    assert Budget(tmp_path / "spend.json").spent == pytest.approx(worst_case_usd(REQUEST))


@pytest.mark.parametrize("content", ["", "{}", '{"spent_usd": -1}', "nonsense"])
def test_a_broken_ledger_is_never_read_as_zero(tmp_path: Path, content: str) -> None:
    (tmp_path / "spend.json").write_text(content)
    with pytest.raises(LlmError, match="ledger"):
        Budget(tmp_path / "spend.json")


def test_two_runs_cannot_spend_from_the_same_ledger_at_once(tmp_path: Path) -> None:
    first = Budget(tmp_path / "spend.json")
    with pytest.raises(LlmError, match="another run"):
        Budget(tmp_path / "spend.json")
    first.close()


@pytest.mark.parametrize(
    "line",
    ["OPENAI_API_KEY=sk-test", "export OPENAI_API_KEY=sk-test", 'OPENAI_API_KEY="sk-test"'],
)
def test_the_key_comes_from_the_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / ".env").write_text(f"OTHER=1\n{line}\n")
    assert load_api_key(tmp_path / ".env") == "sk-test"


def test_no_key_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LlmError, match="OPENAI_API_KEY"):
        load_api_key(tmp_path / ".env")


def test_the_fake_is_deterministic_and_priced() -> None:
    a, b = (FakeLlm().complete(REQUEST) for _ in range(2))
    assert (a.text, a.usage, a.status) == (b.text, b.usage, b.status)
    assert a.usage.input_tokens > 0 and a.cost_usd > 0


class FakeSdk:
    """Stands in for the openai package: records the request, returns a canned response."""

    def __init__(self, **response: Any) -> None:
        self.seen: dict[str, Any] = {}
        self.options: dict[str, Any] = {}
        usage = SimpleNamespace(
            input_tokens=100,
            input_tokens_details=SimpleNamespace(cached_tokens=10, cache_write_tokens=0),
            output_tokens=50,
            output_tokens_details=SimpleNamespace(reasoning_tokens=20),
        )
        base = {
            "status": "completed",
            "output": [],
            "output_text": '{"a": 1}',
            "usage": usage,
            "incomplete_details": None,
        }
        self.response = SimpleNamespace(**(base | response))
        self.APIError = type("APIError", (Exception,), {})
        self.RateLimitError = type("RateLimitError", (self.APIError,), {})

    def OpenAI(self, **options: Any) -> Any:
        self.options = options

        def create(**request: Any) -> Any:
            self.seen = request
            return self.response

        return SimpleNamespace(responses=SimpleNamespace(create=create))


def real_client(monkeypatch: pytest.MonkeyPatch, sdk: Any) -> OpenAILlm:
    monkeypatch.setitem(sys.modules, "openai", sdk)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    return OpenAILlm()


def test_the_request_is_bounded_structured_and_not_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = FakeSdk()
    answer = real_client(monkeypatch, sdk).complete(REQUEST)
    assert sdk.seen["model"] == "gpt-6-luna"
    assert sdk.seen["max_output_tokens"] == MAX_OUTPUT_TOKENS
    assert sdk.seen["reasoning"] == {"effort": "low"}
    assert sdk.seen["store"] is False
    assert sdk.seen["prompt_cache_options"] == {"mode": "explicit"}  # no paid cache writes
    assert sdk.seen["text"]["format"] == {
        "type": "json_schema",
        "name": "answer",
        "schema": SCHEMA,
        "strict": True,
    }
    assert (sdk.seen["instructions"], sdk.seen["input"]) == ("Responda.", "Pergunta?")
    assert sdk.options["max_retries"] == 0  # a hidden retry could be billed twice
    assert (answer.status, answer.text) == ("ok", '{"a": 1}')
    assert answer.usage == Usage(
        input_tokens=100, cached_tokens=10, output_tokens=50, reasoning_tokens=20
    )
    assert answer.cost_usd == pytest.approx((90 * 0.10 + 10 * 0.01 + 50 * 0.50) / 1e6)


@pytest.mark.parametrize(
    ("response", "status"),
    [
        ({"status": "incomplete"}, "incomplete"),
        (
            {
                "output": [
                    SimpleNamespace(type="message", content=[SimpleNamespace(type="refusal")])
                ]
            },
            "refusal",
        ),
    ],
)
def test_a_cut_or_refused_answer_is_still_charged(
    monkeypatch: pytest.MonkeyPatch, response: dict[str, Any], status: str
) -> None:
    answer = real_client(monkeypatch, FakeSdk(**response)).complete(REQUEST)
    assert answer.status == status and answer.cost_usd > 0


def test_an_api_error_never_shows_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = FakeSdk()
    client = real_client(monkeypatch, sdk)

    def fail(**request: Any) -> Any:
        raise sdk.APIError("Incorrect API key provided: sk-test")

    sdk.OpenAI = lambda **options: SimpleNamespace(responses=SimpleNamespace(create=fail))
    with pytest.raises(LlmError) as error:
        client.complete(REQUEST)
    assert "sk-test" not in str(error.value)
    assert error.value.__cause__ is None and error.value.__suppress_context__


def test_a_rate_limit_is_waited_out(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = FakeSdk()
    waits: list[float] = []
    monkeypatch.setattr(module.time, "sleep", waits.append)
    attempts = []

    def create(**request: Any) -> Any:
        attempts.append(1)
        if len(attempts) < 3:
            raise sdk.RateLimitError("slow down")
        return sdk.response

    sdk.OpenAI = lambda **options: SimpleNamespace(responses=SimpleNamespace(create=create))
    assert real_client(monkeypatch, sdk).complete(REQUEST).status == "ok"
    assert len(waits) == 2


def test_without_the_extra_the_message_says_how_to_get_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "openai", None)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    with pytest.raises(LlmError, match="uv sync --extra api"):
        OpenAILlm().complete(REQUEST)


def test_the_real_sdk_sends_and_reads_what_is_expected(monkeypatch: pytest.MonkeyPatch) -> None:
    """The installed library against an in-memory transport: nothing leaves the machine."""
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip(openai.DefaultHttpxClient.__mro__[1].__module__.split(".")[0])
    sent: list[dict[str, Any]] = []

    def handle(request: Any) -> Any:
        sent.append(json.loads(request.content))
        message = {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": '{"a": 1}', "annotations": []}],
        }
        usage = {
            "input_tokens": 100,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens": 50,
            "output_tokens_details": {"reasoning_tokens": 20},
            "total_tokens": 150,
        }
        body = {"id": "resp_1", "object": "response", "status": "completed", "model": "gpt-6-luna"}
        return httpx.Response(200, json=body | {"output": [message], "usage": usage})

    real = openai.OpenAI
    client = openai.DefaultHttpxClient(transport=httpx.MockTransport(handle))
    monkeypatch.setattr(openai, "OpenAI", lambda **options: real(http_client=client, **options))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    answer = OpenAILlm().complete(REQUEST)
    assert (answer.status, answer.text) == ("ok", '{"a": 1}')
    assert answer.usage.reasoning_tokens == 20
    assert sent[0]["max_output_tokens"] == MAX_OUTPUT_TOKENS
    assert sent[0]["text"]["format"]["strict"] is True
    assert sent[0]["prompt_cache_options"] == {"mode": "explicit"}
