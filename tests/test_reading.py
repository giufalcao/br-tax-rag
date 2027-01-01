import json

from br_tax_rag.data import Question
from br_tax_rag.llm import LUNA, MINI, Reply, Usage, cost_usd
from br_tax_rag.reading import Case, ab_sheet, label_request, parse_label, pick, pick_pairs, sheet

QUESTION = Question(
    id="001",
    text="Posso deduzir?",
    answer="Sim, até R$ 10,00.",
    gold_docs={"Lei nº 1"},
    gold_articles={("Lei nº 1", "8")},
    links=(),
)
CASE = Case(
    question=QUESTION,
    shown="Trechos: <b>texto</b>\n\nPergunta: Posso deduzir?",
    answer="Não.",
    citations=["Lei nº 2"],
)


def reply(text: str) -> Reply:
    return Reply(text=text, status="ok", usage=Usage(), cost_usd=0, latency_ms=1)


def test_the_sample_is_the_same_every_time_and_holds_only_wrong_answers() -> None:
    rows = [{"id": f"{n:03}", "errors": [] if n % 2 else ["citation.wrong"]} for n in range(40)]

    fifty, twenty = pick(rows, size=10, blind=4)

    assert (fifty, twenty) == pick(list(reversed(rows)), size=10, blind=4)
    assert len(fifty) == 10 and len(twenty) == 4 and set(twenty) <= set(fifty)
    assert all(int(i) % 2 == 0 for i in fifty)


def test_the_reader_and_the_model_see_the_same_case_and_no_rule_labels() -> None:
    request = label_request(CASE)
    page = sheet([CASE])

    for text in ("Posso deduzir?", "Sim, até R$ 10,00.", "Não.", "Lei nº 2"):
        assert text in request.input and text in page
    assert "citation.wrong" not in request.input + page
    assert "<b>texto</b>" not in page


def test_a_reply_outside_the_categories_is_a_failure() -> None:
    good = json.dumps({"category": "leu_errado", "reason": "inverteu"})
    bad = json.dumps({"category": "inventada", "reason": "x"})

    assert parse_label(reply(good)) == ("leu_errado", "inverteu")
    assert parse_label(reply(bad)) is None


def test_each_model_has_its_own_price() -> None:
    million = Usage(input_tokens=1_000_000, output_tokens=1_000_000)

    assert cost_usd(million, LUNA) == 0.60
    assert cost_usd(million, MINI) == 5.25


def test_the_two_readers_are_compared_mostly_where_they_differ() -> None:
    first = {f"{n:03}": ("omitiu", "a") for n in range(40)}
    second = {i: ("omitiu" if int(i) < 10 else "leu_errado", "b") for i in first}

    chosen = pick_pairs(first, second, differ=15, agree=5)

    assert chosen == pick_pairs(first, second, differ=15, agree=5)
    assert len(chosen) == 20 and sum(int(i) < 10 for i in chosen) == 5


def test_the_page_hides_which_reader_is_a_and_keeps_the_key_apart() -> None:
    labels = {"001": ("omitiu", "faltou o limite")}, {"001": ("leu_errado", "<inverteu>")}

    page, key = ab_sheet([CASE], {"gpt": labels[0], "opus": labels[1]})

    assert sorted(key["001"].values()) == ["gpt", "opus"]
    assert "faltou o limite" in page and "&lt;inverteu&gt;" in page
    assert "gpt" not in page.lower() and "opus" not in page.lower()
