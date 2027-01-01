"""Reading wrong answers: a model suggests the cause and a person checks a part of it blind.

Only the development split is read. The person's sheet never shows what the model said.
"""

import html
import random
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, ValidationError

from br_tax_rag.data import Question
from br_tax_rag.llm import Reply, Request

Category = Literal[
    "busca_nao_trouxe",
    "desistiu_com_a_informacao",
    "omitiu",
    "leu_errado",
    "sem_apoio",
    "so_a_citacao",
    "resposta_correta",
    "gabarito",
    "outro",
]
MEANING: dict[str, str] = {
    "busca_nao_trouxe": "Os trechos não têm o que era preciso para responder",
    "desistiu_com_a_informacao": "Os trechos tinham a informação e a resposta disse que não",
    "omitiu": "Omitiu uma condição, exceção ou valor que estava nos trechos",
    "leu_errado": "Concluiu errado ou contrariou o que o trecho diz",
    "sem_apoio": "Afirmou algo que nenhum trecho diz",
    "so_a_citacao": "A resposta está certa, só a citação está errada ou incompleta",
    "resposta_correta": "Resposta e citação estão certas: quem errou foi a regra",
    "gabarito": "O gabarito é ambíguo, errado ou desatualizado",
    "outro": "Nenhuma das anteriores",
}
assert set(MEANING) == set(get_args(Category))


class Case(BaseModel):
    model_config = ConfigDict(frozen=True)

    question: Question
    shown: str  # the excerpts and the question, as the system received them
    answer: str
    citations: list[str]


class _Label(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Category
    reason: str


def pick(
    rows: list[dict[str, Any]], size: int = 50, blind: int = 20
) -> tuple[list[str], list[str]]:
    """(the ids to label, the ids the person labels too), from the answers with an error."""
    wrong = sorted(row["id"] for row in rows if row["errors"])
    chosen = random.Random(0).sample(wrong, min(size, len(wrong)))
    return chosen, random.Random(1).sample(chosen, min(blind, len(chosen)))


def _references(question: Question) -> str:
    pairs = sorted(f"{doc}, art. {article}" for doc, article in question.gold_articles)
    return "; ".join(pairs or sorted(question.gold_docs)) or "nenhuma"


def label_request(case: Case) -> Request:
    categories = "\n".join(f"- {name}: {meaning}" for name, meaning in MEANING.items())
    return Request(
        instructions=(
            "Você revisa respostas de um sistema sobre Imposto de Renda. Compare a resposta com "
            "o gabarito e com os trechos e escolha uma categoria, a da primeira etapa que "
            f"falhou. Em reason, uma frase citando o que no texto mostra isso.\n{categories}"
        ),
        input=(
            f"{case.shown}\n\nGabarito: {case.question.answer}\n"
            f"Referências do gabarito: {_references(case.question)}\n\n"
            f"Resposta do sistema: {case.answer}\n"
            f"Citações do sistema: {'; '.join(case.citations) or 'nenhuma'}"
        ),
        schema=_Label.model_json_schema(),
    )


def parse_label(reply: Reply) -> tuple[str, str] | None:
    if reply.status != "ok":
        return None
    try:
        label = _Label.model_validate_json(reply.text)
    except ValidationError:
        return None
    return label.category, label.reason


_PAGE = """<!doctype html><html lang="pt-BR"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Leitura de erros</title><style>
body{{background:#FDF8F4;color:#26252A;font:300 16px/1.55 Inter,sans-serif;max-width:760px;
margin:0 auto;padding:24px 16px 80px}}
h1,h2{{color:#192939;font-weight:300}} article{{border-top:1px solid #D9C4BF;padding:20px 0}}
h3{{font:400 12px Inter;letter-spacing:1.4px;text-transform:uppercase;color:#663040;
margin:16px 0 4px}}
pre{{white-space:pre-wrap;font:300 13px/1.5 Inter;background:#fff;border:1px solid #DED0C3;
padding:12px;max-height:360px;overflow:auto}}
select,textarea,button{{font:300 15px Inter;width:100%;padding:10px;border:1px solid #986D77;
border-radius:8px;background:#fff;color:#26252A;box-sizing:border-box}}
button{{background:#663040;color:#FDF8F4;margin:8px 0}} summary{{cursor:pointer;color:#A47353}}
</style><h1>Leitura de erros</h1>
<p>Em cada caso, vale a primeira etapa que falhou. No fim, copie o resultado e cole no chat.</p>
{cases}
<h2>Resultado</h2><button onclick="copy()">Copiar</button><textarea id="out" rows="6"></textarea>
<script>
const all=[...document.querySelectorAll('select')],out=document.getElementById('out');
function show(){{out.value=all.filter(s=>s.value).map(s=>s.dataset.id+'='+s.value).join(' ')}}
all.forEach(s=>{{try{{s.value=localStorage.getItem(location.pathname+s.dataset.id)||''}}catch(e){{}}
s.onchange=()=>{{try{{localStorage.setItem(location.pathname+s.dataset.id,s.value)}}catch(e){{}}show()}}}});show();
function copy(){{out.select();document.execCommand('copy')}}
</script></html>"""


def _case_html(number: int, total: int, case: Case) -> str:
    question = case.question
    excerpts, _, asked = case.shown.rpartition("Pergunta: ")
    return (
        f"<article><h2>{number} de {total}</h2>"
        f"<p>{html.escape(asked or question.text)}</p>"
        f"<h3>Gabarito</h3><p>{html.escape(question.answer)}</p>"
        f"<p><small>{html.escape(_references(question))}</small></p>"
        f"<h3>Resposta do sistema</h3><p>{html.escape(case.answer)}</p>"
        f"<p><small>{html.escape('; '.join(case.citations) or 'sem citação')}</small></p>"
        f"<details><summary>Trechos que o sistema recebeu</summary>"
        f"<pre>{html.escape(excerpts)}</pre></details>"
    )


def _select(question_id: str, title: str, choices: dict[str, str]) -> str:
    options = "".join(
        f'<option value="{html.escape(value)}">{html.escape(text)}</option>'
        for value, text in choices.items()
    )
    return (
        f'<h3>{title}</h3><select data-id="{html.escape(question_id)}">'
        f'<option value="">escolha</option>{options}</select></article>'
    )


Labels = dict[str, tuple[str, str]]  # question id -> (category, reason)


def pick_pairs(first: Labels, second: Labels, differ: int = 15, agree: int = 5) -> list[str]:
    """Mostly cases where the readers differ, and a few where they agree."""
    both = sorted(first.keys() & second.keys())
    draw = random.Random(2)
    chosen: list[str] = []
    for same, size in ((False, differ), (True, agree)):
        group = [i for i in both if (first[i][0] == second[i][0]) is same]
        chosen += draw.sample(group, min(size, len(group)))
    draw.shuffle(chosen)
    return chosen


def ab_sheet(
    cases: list[Case], readers: dict[str, Labels]
) -> tuple[str, dict[str, dict[str, str]]]:
    """(the page, which reader was A and B in each case). The key is not in the page."""
    draw = random.Random(3)
    blocks, key = [], {}
    for number, case in enumerate(cases, start=1):
        question_id = case.question.id
        order = draw.sample(sorted(readers), 2)
        key[question_id] = dict(zip(("A", "B"), order, strict=True))
        suggestions = "".join(
            f"<h3>Sugestão {letter}</h3>"
            f"<p><strong>{html.escape(MEANING[readers[name][question_id][0]])}</strong></p>"
            f"<p>{html.escape(readers[name][question_id][1])}</p>"
            for letter, name in key[question_id].items()
        )
        choices = {"A": "A está certa", "B": "B está certa", "ambas": "As duas servem"}
        choices |= {name: f"Nenhuma. É: {meaning}" for name, meaning in MEANING.items()}
        blocks.append(
            _case_html(number, len(cases), case)
            + suggestions
            + _select(question_id, "Sua escolha", choices)
        )
    return _PAGE.format(cases="\n".join(blocks)), key


def sheet(cases: list[Case]) -> str:
    blocks = [
        _case_html(number, len(cases), case) + _select(case.question.id, "Sua categoria", MEANING)
        for number, case in enumerate(cases, start=1)
    ]
    return _PAGE.format(cases="\n".join(blocks))
