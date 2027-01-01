import json
from pathlib import Path

import pytest

from br_tax_rag.copied import label_answers, load_review, quoting_documents, shares
from br_tax_rag.data import DataFormatError, Dataset, Question


def words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{n}" for n in range(count))


def test_only_runs_of_thirteen_words_count_as_copied() -> None:
    documents = {"Solução de Consulta 1": words("a", 13), "Solução de Consulta 2": words("b", 12)}
    answers = {"001": f"{words('A', 13)}! {words('b', 12)} x", "002": "curta", "003": ""}

    found = shares(answers, documents)

    assert found["001"] == (13 / 26, 0.0)
    assert found["002"] == found["003"] == (0.0, 0.0)


def test_the_share_of_laws_and_normative_instructions_is_counted_apart() -> None:
    documents = {
        "Lei nº 1": words("a", 13),
        "Instrução Normativa 2": words("b", 13),
        "Solução de Consulta 3": words("c", 14),
    }
    answer = f"{words('a', 13)} {words('b', 13)} {words('c', 14)}"

    assert shares({"001": answer}, documents)["001"] == (1.0, 26 / 40)


def test_a_document_quotes_the_manual_by_its_own_text() -> None:
    documents = {
        "A": "conforme o Perguntão da Receita",
        "B": "a pergunta nº 12 do Perguntas e Respostas",
        "C": "Perguntas e Respostas do IRPF 2024",
        "D": "o contribuinte fez perguntas e recebeu respostas",
    }

    assert quoting_documents(documents) == {"A", "B", "C"}


def dataset(answers: dict[str, str], documents: dict[str, str]) -> Dataset:
    questions = [
        Question(id=i, text="?", answer=a, gold_docs=set(), gold_articles=set(), links=())
        for i, a in answers.items()
    ]
    return Dataset(questions=questions, documents=documents, aliases={})


def test_each_question_gets_one_label() -> None:
    documents = {"Lei nº 1": words("l", 20), "Solução de Consulta 2": words("s", 20)}
    copied, law = words("s", 20), words("l", 20)
    answers = {"001": "nada copiado", "002": law, "003": copied, "004": copied}
    answers |= {"005": copied, "006": copied}
    # A verdict never changes what is not a doubtful copy.
    review = {"001": "leak", "002": "leak", "003": "source", "004": "leak", "005": "unsure"}

    assert label_answers(dataset(answers, documents), review) == {
        "001": "clean",
        "002": "law",
        "003": "source",
        "004": "leak",
        "005": "leak",
        "006": "unreviewed",
    }


def test_a_lower_threshold_leaves_what_nobody_read_unreviewed() -> None:
    documents = {"Lei nº 1": words("l", 13), "Solução de Consulta 2": words("s", 13)}
    # 13 of 40 words copied: 32%.
    ruling, law = f"{words('s', 13)} {words('x', 27)}", f"{words('l', 13)} {words('x', 27)}"
    asked = dataset({"001": ruling, "002": law, "003": ruling}, documents)
    review = {"003": "source"}

    assert set(label_answers(asked, review).values()) == {"clean"}
    assert label_answers(asked, review, threshold=0.25) == {
        "001": "unreviewed",
        "002": "law",
        "003": "source",
    }


def test_the_review_file_must_be_for_the_same_run_length(tmp_path: Path) -> None:
    path = tmp_path / "review.json"
    path.write_text(json.dumps({"overlap_words": 13, "questions": {"001": {"verdict": "leak"}}}))
    assert load_review(path) == {"001": "leak"}
    path.write_text(json.dumps({"overlap_words": 12, "questions": {}}))
    with pytest.raises(DataFormatError, match="overlap_words"):
        load_review(path)
