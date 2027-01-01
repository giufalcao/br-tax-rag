import json
from pathlib import Path
from typing import Any

import pytest


def question(
    number: str,
    refs: dict[str, list[dict[str, Any]]] | None = None,
    links: list[str] | None = None,
    answer: str = "Texto.",
) -> dict[str, Any]:
    return {
        "question_number": number,
        "question_summary": "TEMA",
        "question_text": f"Pergunta {number}?",
        "answer": [answer],
        "answer_cleaned": [answer],
        "all_formatted_references": refs or {},
        "linked_questions": links or [],
    }


def ref(file: str, *articles: str) -> dict[str, Any]:
    return {
        "título": file,
        "file": f"{file}.txt",
        "artigos": [{"artigo": a, "incisos": [], "parágrafos": []} for a in articles],
    }


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    questions = [
        question("001", {"Lei nº 9.250": [ref("Lei nº 9.250", "8º", "10 a 11")]}, ["002"]),
        question("002"),
    ]
    documents = [
        {"filename": "Lei nº 9.250.txt", "filedata": "Art. 8º Texto."},
        {"filename": "Lei nº 9.250, de 1995.txt", "filedata": "Art. 8º Texto."},
    ]
    (tmp_path / "questions_QA_2024_v1.1.json").write_text(json.dumps(questions))
    (tmp_path / "referred_legal_documents_QA_2024_v1.1.json").write_text(json.dumps(documents))
    return tmp_path


LAW = """<LexML xmlns="http://www.lexml.gov.br/1.0">
  <Metadado><campo>metadado não é texto</campo></Metadado>
  <Norma><Epigrafe>LEI Nº 9.250</Epigrafe>
    <Articulacao><Capitulo id="cap1">
      <Rotulo>CAPÍTULO I</Rotulo><NomeAgrupador>DAS   REGRAS</NomeAgrupador>
      <Artigo id="art1"><Rotulo>Art. 1º</Rotulo>
        <Caput><p>O <span>imposto</span> incide:</p>
          <Inciso><Rotulo>I -</Rotulo><p>sobre a renda;</p></Inciso>
        </Caput>
        <Paragrafo><Rotulo>§ 1º</Rotulo><p>Salvo exceção.</p></Paragrafo>
      </Artigo>
      <Artigo id="art1-1"><Rotulo>Art. 1º-A</Rotulo><Caput><p>Altera outra lei:</p>
        <Alteracao><Artigo id="art99"><Rotulo>Art. 99</Rotulo><p>Texto alheio.</p></Artigo>
        </Alteracao></Caput></Artigo>
    </Capitulo></Articulacao>
    <ParteFinal><p>Brasília.</p></ParteFinal>
  </Norma>
</LexML>"""
ANNEX = """<LexML xmlns="http://www.lexml.gov.br/1.0"><Anexo><p>ANEXO</p>
  <Artigo id="art1u"><Rotulo>Artigo único.</Rotulo><Caput><p>Do anexo.</p></Caput></Artigo>
</Anexo></LexML>"""


def doc(name: str, number: str | None, v1: list[str], **more: Any) -> dict[str, Any]:
    return {
        "document_id": name,
        "number": number,
        "title": None,
        "lexml_file": f"lexml/{name}.xml",
        "lexml_annex_files": [],
        "v1_files": v1,
        **more,
    }


def cites(question: str, document: str | None, title: str, *articles: str) -> dict[str, Any]:
    return {
        "question_number": question,
        "document_id": document,
        "cited_title": title,
        "article_ids": list(articles),
    }


def write_v2(
    directory: Path, documents: list[dict[str, Any]], references: list[dict[str, Any]]
) -> Path:
    asked = [
        {
            "question_number": number,
            "question_text": f"Pergunta {number}?",
            "answer_cleaned": "Resposta.",
            "linked_questions": links,
        }
        for number, links in (("001", ["2 (itens 3 e 4)"]), ("002", []))
    ]
    (directory / "dataset").mkdir()
    (directory / "lexml").mkdir()
    for name, rows in (("documents", documents), ("questions", asked), ("references", references)):
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        (directory / "dataset" / f"{name}.jsonl").write_text(content, encoding="utf-8")
    for row in documents:
        (directory / row["lexml_file"]).write_text(LAW, encoding="utf-8")
    return directory


@pytest.fixture
def v2_dir(tmp_path: Path) -> Path:
    law = doc(
        "lei_9250",
        "9250",
        # Two names of v1 with the number, and one that points to the wrong document.
        ["Lei nº 9.250, de 1995.txt", "Lei nº 9.250.txt", "Circular nº 3.432.txt"],
        lexml_annex_files=["lexml/lei_9250.anexo1.xml"],
    )
    # v1 names without the measure's reissue number; a name that does not match is not used.
    measure = doc("mp_2158-35", "2158-35", ["Medida Provisória nº 2.158.txt"])
    treaty = doc("decreto_92", "92", ["Acordo com a Alemanha.txt"])
    references = [
        cites("001", "lei_9250", "Lei nº 9.250, de 26 de dezembro de 1995", "art1-1", "art1"),
        cites("001", "decreto_92", "Acordo Brasil-Alemanha"),
        cites("001", None, "Algo fora do acervo", "art3"),
        cites("002", "mp_2158-35", "Medida Provisória nº 2.158-35, de 2001", "art2"),
    ]
    directory = write_v2(tmp_path, [law, measure, treaty], references)
    (directory / "lexml" / "lei_9250.anexo1.xml").write_text(ANNEX, encoding="utf-8")
    return directory
