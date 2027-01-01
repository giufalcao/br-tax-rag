"""The contract between any system and the evaluation: one JSON line per question."""

from pathlib import Path

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    ValidationError,
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Retrieved(_Strict):
    """One retrieved chunk."""

    doc_id: str
    articles: list[str] = []  # a chunk may cover several; empty means no label
    score: float
    in_context: bool
    # Of the chunk, header included. Written only when the index has it, which v1's has not.
    tokens: NonNegativeInt | None = Field(default=None, exclude_if=lambda v: v is None)


class Citation(_Strict):
    doc_id: str
    article: str | None = None


class Prediction(_Strict):
    question_id: str
    retrieved: list[Retrieved]  # in rank order
    answer: str
    citations: list[Citation]
    insufficient: bool = False  # the system said it could not answer
    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    reasoning_tokens: NonNegativeInt = 0  # part of the output tokens
    cost_usd: NonNegativeFloat = 0
    latency_ms: NonNegativeFloat = 0


class InvalidPredictions(ValueError):
    pass


def load_predictions(path: Path, known_ids: set[str]) -> dict[str, Prediction]:
    rows: dict[str, Prediction] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise InvalidPredictions(f"not UTF-8: {error}") from error
    # Only "\n" ends a row: U+2028 and the like are legal inside a JSON string.
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = Prediction.model_validate_json(line)
        except ValidationError as error:
            raise InvalidPredictions(f"line {number}: {error}") from error
        if row.question_id in rows:
            raise InvalidPredictions(f"line {number}: duplicate question {row.question_id}")
        if row.question_id not in known_ids:
            raise InvalidPredictions(f"line {number}: unknown question {row.question_id}")
        rows[row.question_id] = row
    return rows
