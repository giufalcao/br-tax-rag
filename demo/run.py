"""The whole flow through the real command, on invented data.

Every law, question and answer here is made up. It works in a temporary directory: it publishes
the files as file:// URLs, then downloads, splits and evaluates them.
Then it runs the base system with fake components. No network, no model.
"""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

QUESTIONS = "questions_QA_2024_v1.1.json"
DOCUMENTS = "referred_legal_documents_QA_2024_v1.1.json"
LAW, DECREE, OTHER = "Lei nº 90.001", "Decreto nº 90.002", "Lei nº 90.003"
NUMBERED = [f"{n:03}" for n in range(1, 17)]  # the last two have no legal reference


def reference(doc_id: str, article: str) -> dict[str, Any]:
    return {"título": doc_id, "file": f"{doc_id}.txt", "artigos": [{"artigo": article}]}


def limit(number: str) -> str:
    return f"R$ {int(number) * 100},00"


def answer(number: str) -> str:
    return f"O limite inventado é de {limit(number)}, com alíquota de 15%."


def dataset_files() -> dict[str, str]:
    questions = []
    for number in NUMBERED:
        refs = [reference(LAW, "8º")]
        if int(number) % 2:
            refs.append(reference(DECREE, "5"))
        questions.append(
            {
                "question_number": number,
                "question_summary": "TEMA INVENTADO",
                "question_text": f"Pergunta inventada {number}?",
                "answer_cleaned": [answer(number)],
                "all_formatted_references": {"refs": refs} if number <= "014" else {},
                "linked_questions": [],
            }
        )
    documents = [
        {"filename": f"{doc_id}.txt", "filedata": f"Art. 1º Texto inventado de {doc_id}."}
        for doc_id in (LAW, DECREE, OTHER)
    ]
    return {QUESTIONS: json.dumps(questions), DOCUMENTS: json.dumps(documents)}


def chunk(doc_id: str, articles: list[str], in_context: bool = True) -> dict[str, Any]:
    return {"doc_id": doc_id, "articles": articles, "score": 1.0, "in_context": in_context}


def perfect(question: dict[str, Any]) -> dict[str, Any]:
    refs = question["all_formatted_references"].get("refs", [])
    found = [(r["título"], r["artigos"][0]["artigo"]) for r in refs]
    return {
        "question_id": question["question_number"],
        "retrieved": [chunk(doc_id, [article]) for doc_id, article in found]
        or [chunk(OTHER, ["1"])],
        "answer": question["answer_cleaned"][0],
        "citations": [{"doc_id": doc_id, "article": article} for doc_id, article in found],
        "input_tokens": 900,
        "output_tokens": 60,
        "cost_usd": 0.001,
        "latency_ms": 800,
    }


Fault = Callable[[dict[str, Any]], None]


def nothing_wrong(row: dict[str, Any]) -> None:
    pass


def wrong_search(row: dict[str, Any]) -> None:
    row["retrieved"] = [chunk(OTHER, ["1"])]


def chunks_without_articles(row: dict[str, Any]) -> None:
    for item in row["retrieved"]:
        item["articles"] = []


def left_out_of_the_context(row: dict[str, Any]) -> None:
    for item in row["retrieved"]:
        item["in_context"] = False


def wrong_value(row: dict[str, Any]) -> None:
    row["answer"] = "O limite inventado é de R$ 9,99, com alíquota de 15%."


def refusal(row: dict[str, Any]) -> None:
    row["answer"], row["citations"] = "", []


def cites_what_it_did_not_retrieve(row: dict[str, Any]) -> None:
    row["citations"].append({"doc_id": OTHER, "article": "1"})


def noise_before_the_right_chunk(row: dict[str, Any]) -> None:
    row["retrieved"] = [chunk(OTHER, ["1"]), chunk(OTHER, ["2"]), *row["retrieved"]]


FAULTS: list[Fault] = [
    nothing_wrong,
    wrong_search,
    chunks_without_articles,
    left_out_of_the_context,
    wrong_value,
    refusal,
    cites_what_it_did_not_retrieve,
    noise_before_the_right_chunk,
]


def run(command: str, workdir: Path, *args: str) -> None:
    print(f"\n$ br-tax-rag {' '.join(args)}", flush=True)
    result = subprocess.run([command, *args], cwd=workdir)
    if result.returncode:
        sys.exit(result.returncode)


def main() -> None:
    beside = Path(sys.executable).with_name("br-tax-rag")
    command = str(beside) if beside.exists() else shutil.which("br-tax-rag")
    if not command:
        sys.exit("br-tax-rag is not installed")
    with tempfile.TemporaryDirectory() as temporary:
        workdir = Path(temporary)
        remote, configs = workdir / "remote", workdir / "configs"
        remote.mkdir()
        configs.mkdir()
        files = dataset_files()
        for name, content in files.items():
            (remote / name).write_bytes(content.encode())
        hashes = {n: hashlib.sha256(c.encode()).hexdigest() for n, c in files.items()}
        manifest = {"base_url": remote.as_uri(), "files": hashes}
        (configs / "data.json").write_text(json.dumps(manifest))
        print("INVENTED data: the laws, questions and answers below do not exist.")

        run(command, workdir, "download")
        run(command, workdir, "split")

        # Stands in for a RAG system: each development question gets the next fault in turn.
        split = json.loads((configs / "split.json").read_text())
        questions = {q["question_number"]: q for q in json.loads(files[QUESTIONS])}
        rows = []
        print("\nWhat the stand-in system does wrong, per question:")
        with_reference = [i for i in split["dev"] if questions[i]["all_formatted_references"]]
        for number in split["dev"]:
            row = perfect(questions[number])
            turn = with_reference.index(number) if number in with_reference else 0
            fault = FAULTS[turn % len(FAULTS)]
            fault(row)
            print(f"  {number}: {fault.__name__.replace('_', ' ')}")
            rows.append(json.dumps(row, ensure_ascii=False))
        (workdir / "predictions.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

        run(command, workdir, "evaluate", "predictions.jsonl", "--split", "dev")

        print("\nThe base system, with a fake embedder and a fake model: no network, no key.")
        run(command, workdir, "index", "--embedder", "fake")
        run(command, workdir, "estimate", "--model", "fake")
        run(command, workdir, "answer", "--mode", "rag", "--model", "fake")
        run(command, workdir, "evaluate", "data/predictions-rag-dev.jsonl", "--split", "dev")


if __name__ == "__main__":
    main()
