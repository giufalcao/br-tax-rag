import json
from pathlib import Path

import pytest

from br_tax_rag import cli
from br_tax_rag.chunking import Chunk
from br_tax_rag.data import DataFormatError
from br_tax_rag.embed import FakeEmbedder
from br_tax_rag.index import Index
from br_tax_rag.paraphrase import find_paraphrases


def index_of(*texts: str) -> Index:
    chunks = [Chunk(doc_id=f"Lei nº {n}", text=t, articles=[]) for n, t in enumerate(texts)]
    return Index.build(chunks, FakeEmbedder())


def test_clean_answers_as_close_as_the_median_known_copy_are_listed() -> None:
    index = index_of("laudemio foro enfiteuse", "renda aluguel")
    answers = {
        "001": "laudemio foro enfiteuse",  # known copies: similarity 1 and lower
        "002": "renda aluguel",
        "003": "renda aluguel dividendo",
        "004": "enfiteuse foro laudemio",
        "005": "",
    }
    labels = {"001": "leak", "002": "source", "003": "clean", "004": "clean", "005": "clean"}

    found = find_paraphrases(answers, labels, index, FakeEmbedder())

    assert found["threshold"] == pytest.approx(1.0)
    assert found["known_copies"] == 2
    [row] = found["candidates"]
    assert (row["id"], row["doc_id"], row["chunk"]) == ("004", "Lei nº 0", 0)
    assert row["text"] == "laudemio foro enfiteuse"
    assert row["answer"] == "enfiteuse foro laudemio"
    assert row["similarity"] == pytest.approx(1.0)


def test_a_long_answer_is_compared_window_by_window() -> None:
    # The first window is other words; only a later one matches the chunk.
    answer = "outro " * 400 + "laudemio " * 300
    labels = {"001": "leak", "002": "clean"}
    answers = {"001": "laudemio renda", "002": answer}

    found = find_paraphrases(answers, labels, index_of("laudemio"), FakeEmbedder())

    assert [row["id"] for row in found["candidates"]] == ["002"]


def test_without_a_known_copy_there_is_no_threshold() -> None:
    with pytest.raises(DataFormatError, match="no threshold"):
        find_paraphrases({"001": "a"}, {"001": "clean"}, index_of("a"), FakeEmbedder())


def test_the_command_writes_the_candidates_and_changes_no_label(
    v2_dir: Path, tmp_path: Path
) -> None:
    copied = [f"w{n}" for n in range(20)]
    (v2_dir / "lexml" / "mp_2158-35.xml").write_text(
        f"<LexML><p>{' '.join(copied)}</p></LexML>", encoding="utf-8"
    )
    rows = v2_dir / "dataset" / "questions.jsonl"
    asked = [json.loads(line) for line in rows.read_text(encoding="utf-8").splitlines()]
    asked[0]["answer_cleaned"] = " ".join(copied)
    asked[1]["answer_cleaned"] = " ".join(reversed(copied))  # same words, no run of 13
    rows.write_text("".join(json.dumps(row) + "\n" for row in asked), encoding="utf-8")
    where = ["--dataset", "v2", "--data", str(v2_dir), "--index", str(tmp_path / "index")]
    cli.main(["index", *where, "--embedder", "fake"])
    out = tmp_path / "candidates.json"

    cli.main(["paraphrase", *where, "--out", str(out)])

    found = json.loads(out.read_text(encoding="utf-8"))
    assert found["embedder"] == "fake"
    assert [row["id"] for row in found["candidates"]] == ["002"]
    assert found["candidates"][0]["doc_id"] == "Medida Provisória nº 2.158"
