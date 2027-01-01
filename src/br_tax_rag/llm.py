"""The language model behind one interface, with its price, its cache and its spending cap."""

import fcntl
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, ValidationError

logger = logging.getLogger("br_tax_rag")

MODEL = "gpt-6-luna"
EFFORT = "low"
MAX_OUTPUT_TOKENS = 4000  # reasoning included: one call cannot run away
# US$ per million tokens, https://developers.openai.com/api/docs/models/gpt-6-luna (2026-12-31)


class Price(NamedTuple):
    """US$ per million tokens."""

    input: float
    cached: float
    cache_write: float
    output: float


LUNA = Price(0.10, 0.01, 0.125, 0.50)
# Reads the wrong answers. https://developers.openai.com/api/docs/pricing (2026-12-31)
READER_MODEL = "gpt-5.4-mini"
MINI = Price(0.75, 0.075, 0.75, 4.50)  # no cache write price listed: the input one
CAP_USD = 5.0  # for all runs together
_OVERHEAD_TOKENS = 1000  # what the API adds around our text
_RATE_LIMIT_WAITS = (2, 5, 15, 30, 60)


class LlmError(RuntimeError):
    pass


class BudgetExceeded(LlmError):
    pass


class Request(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    instructions: str
    input: str
    schema_: dict[str, Any] = Field(alias="schema")


class Usage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0  # includes the cached and the written ones
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0  # includes the reasoning ones
    reasoning_tokens: int = 0


class Reply(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    status: Literal["ok", "refusal", "incomplete"]
    usage: Usage
    cost_usd: NonNegativeFloat
    latency_ms: NonNegativeFloat


class Llm(Protocol):
    model: str
    price: Price

    def complete(self, request: Request) -> Reply: ...


def cost_usd(usage: Usage, price: Price = LUNA) -> float:
    plain = usage.input_tokens - usage.cached_tokens - usage.cache_write_tokens
    return (
        plain * price.input
        + usage.cached_tokens * price.cached
        + usage.cache_write_tokens * price.cache_write
        + usage.output_tokens * price.output
    ) / 1_000_000


def worst_case_usd(request: Request, price: Price = LUNA) -> float:
    """No call can cost more: a token is at least one byte, and the output is capped."""
    text = request.instructions + request.input + json.dumps(request.schema_)
    tokens = len(text.encode()) + _OVERHEAD_TOKENS
    dearest = max(price.input, price.cache_write)
    return (tokens * dearest + MAX_OUTPUT_TOKENS * price.output) / 1_000_000


class _Ledger(BaseModel):
    spent_usd: NonNegativeFloat


class Budget:
    """What was spent, kept in a file. One run at a time holds it."""

    def __init__(self, path: Path, cap: float = CAP_USD) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path, self.cap = path, cap
        self._lock = path.with_suffix(".lock").open("w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise LlmError(f"another run is using {path}") from None
        self.spent = read_spent(path)

    def reserve(self, worst: float) -> None:
        """Charge the worst case before the call, so that a crash never loses a charge."""
        if self.spent + worst > self.cap:
            raise BudgetExceeded(
                f"spent US$ {self.spent:.4f}; the next call could pass the cap of US$ {self.cap:g}"
            )
        self._save(self.spent + worst)

    def settle(self, worst: float, actual: float) -> None:
        self._save(self.spent - worst + actual)

    def close(self) -> None:
        self._lock.close()

    def _save(self, spent: float) -> None:
        self.spent = spent
        partial = self._path.with_suffix(".part")
        partial.write_text(_Ledger(spent_usd=spent).model_dump_json())
        partial.replace(self._path)


def read_spent(path: Path) -> float:
    if not path.exists():
        return 0.0
    try:
        return _Ledger.model_validate_json(path.read_bytes()).spent_usd
    except ValidationError:
        raise LlmError(f"the spending ledger {path} is broken: fix it by hand") from None


class CachedLlm:
    """Every reply that was paid for is kept, under a hash of all that shaped it."""

    def __init__(self, llm: Llm, directory: Path, budget: Budget | None) -> None:
        self._llm, self._directory, self._budget = llm, directory, budget

    def _path(self, request: Request) -> Path:
        key = [self._llm.model, EFFORT, MAX_OUTPUT_TOKENS, request.model_dump(by_alias=True)]
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        return self._directory / f"{digest}.json"

    def peek(self, request: Request) -> Reply | None:
        path = self._path(request)
        return Reply.model_validate_json(path.read_bytes()) if path.exists() else None

    def ask(self, request: Request) -> tuple[Reply, bool]:
        """(reply, whether it came from the cache)."""
        if found := self.peek(request):
            return found, True
        if self._budget is None:
            raise LlmError("no budget: this cache is only for reading")
        worst = worst_case_usd(request, self._llm.price)
        self._budget.reserve(worst)
        reply = self._llm.complete(request)  # if it raises, the worst case stays charged
        self._budget.settle(worst, reply.cost_usd)
        self._directory.mkdir(parents=True, exist_ok=True)
        partial = self._path(request).with_suffix(".part")
        partial.write_text(reply.model_dump_json(), encoding="utf-8")
        partial.replace(self._path(request))
        return reply, False


def load_api_key(env_file: Path = Path(".env")) -> str:
    """From the environment or the .env file. It is never logged."""
    key = os.environ.get("OPENAI_API_KEY", "")
    if not key and env_file.exists():
        found = re.search(
            r"^\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*[\"']?([^\"'\s]+)",
            env_file.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        key = found[1] if found else ""
    if not key:
        raise LlmError("OPENAI_API_KEY is not set, neither in the environment nor in .env")
    return key


class OpenAILlm:
    """The Responses API. Needs the optional `api` library; the client is made on first use."""

    def __init__(self, model: str = MODEL, price: Price = LUNA) -> None:
        self.model, self.price = model, price

    def complete(self, request: Request) -> Reply:
        try:
            import openai
        except ImportError:
            raise LlmError("openai is not installed: uv sync --extra api") from None
        client = openai.OpenAI(api_key=load_api_key(), max_retries=0, timeout=120)
        started = time.perf_counter()
        for wait in (*_RATE_LIMIT_WAITS, None):
            # Only the newer model takes the switch that turns cache writes off.
            extra: dict[str, Any] = (
                {"prompt_cache_options": {"mode": "explicit"}} if self.model == MODEL else {}
            )
            try:
                response = client.responses.create(
                    model=self.model,
                    instructions=request.instructions,
                    input=request.input,
                    reasoning={"effort": EFFORT},
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                    store=False,
                    **extra,
                    text={
                        "format": {
                            "type": "json_schema",
                            "name": "answer",
                            "schema": request.schema_,
                            "strict": True,
                        }
                    },
                )
                break
            except openai.RateLimitError as error:  # refused, so not billed
                if wait is None:
                    raise _safe(error) from None
                logger.warning("rate limit: waiting %d s", wait)
                time.sleep(wait)
            except openai.APIError as error:
                raise _safe(error) from None
        used = response.usage
        usage = Usage(
            input_tokens=used.input_tokens,
            cached_tokens=used.input_tokens_details.cached_tokens,
            cache_write_tokens=used.input_tokens_details.cache_write_tokens,
            output_tokens=used.output_tokens,
            reasoning_tokens=used.output_tokens_details.reasoning_tokens,
        )
        refused = any(
            part.type == "refusal"
            for item in response.output
            if item.type == "message"
            for part in item.content
        )
        status: Literal["ok", "refusal", "incomplete"] = "ok"
        if refused:
            status = "refusal"
        elif response.status != "completed":
            status = "incomplete"
        return Reply(
            text=response.output_text,
            status=status,
            usage=usage,
            cost_usd=cost_usd(usage, self.price),
            latency_ms=(time.perf_counter() - started) * 1000,
        )


def _safe(error: Exception) -> LlmError:
    """The message of an API error may quote the key: only its kind and code are kept."""
    code = getattr(error, "status_code", None)
    return LlmError(f"the API call failed: {type(error).__name__} {code or ''}".strip())


class FakeLlm:
    """For tests and the demo: it cites the first excerpt it is given. No network.

    A question with MALFORMADA, RECUSADA or CORTADA gets that kind of failure.
    """

    model = "fake"
    price = LUNA

    def complete(self, request: Request) -> Reply:
        found = re.search(r"^\[1\] (.+?) \(artigos: ([^,)]*)", request.input, re.MULTILINE)
        citations = []
        if found:
            article = found[2] if found[2] != "nenhum" else None
            citations = [{"law": found[1], "article": article}]
        text = json.dumps(
            {"answer": "Resposta inventada.", "citations": citations, "insufficient": False}
        )
        status: Literal["ok", "refusal", "incomplete"] = "ok"
        if "MALFORMADA" in request.input:
            text = "not json"
        elif "RECUSADA" in request.input:
            text, status = "", "refusal"
        elif "CORTADA" in request.input:
            text, status = '{"answer": "Resp', "incomplete"
        usage = Usage(
            input_tokens=len(request.instructions + request.input) // 4,
            output_tokens=60,
            reasoning_tokens=20,
        )
        return Reply(text=text, status=status, usage=usage, cost_usd=cost_usd(usage), latency_ms=1)
