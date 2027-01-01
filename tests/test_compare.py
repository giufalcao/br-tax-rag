import pytest

from br_tax_rag.compare import compare


def report(values: list[float]) -> dict[str, object]:
    rows = [{"id": f"{n:03}", "metrics": {"m": v}} for n, v in enumerate(values)]
    return {"split": "dev", "per_question": rows}


def test_a_gain_on_every_question_has_an_interval_above_zero() -> None:
    result = compare(report([0.0] * 30), report([0.5] * 30))["m"]

    assert (result.before, result.after, result.low, result.high) == (0.0, 0.5, 0.5, 0.5)
    assert (result.better, result.worse, result.n) == (30, 0, 30)


def test_noise_has_an_interval_around_zero_and_the_same_answer_twice() -> None:
    before, after = report([0.0, 1.0] * 20), report([1.0, 0.0] * 20)

    result = compare(before, after)["m"]

    assert result.low < 0 < result.high
    assert compare(before, after)["m"] == result


def test_different_questions_or_splits_are_not_compared() -> None:
    with pytest.raises(ValueError):
        compare(report([1.0]), report([1.0, 1.0]))
    with pytest.raises(ValueError):
        compare(report([1.0]), report([1.0]) | {"split": "test"})
