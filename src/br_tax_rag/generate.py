"""What the model is asked, with or without excerpts, and what becomes of its reply."""

from pydantic import BaseModel, ConfigDict, ValidationError

from br_tax_rag.chunking import Chunk
from br_tax_rag.data import Question
from br_tax_rag.llm import Reply, Request
from br_tax_rag.predictions import Citation, Prediction, Retrieved

_TASK = (
    "Você responde perguntas sobre o Imposto de Renda da Pessoa Física no Brasil. "
    "As perguntas são sobre o exercício de 2024, ano-calendário de 2023. "
    "Responda em português, de forma direta, com os valores, prazos e percentuais que a "
    "pergunta pedir. Em citations, liste cada norma e artigo em que a resposta se apoia: "
    "law é o nome da norma com o número e o ano, quando souber o ano com segurança "
    '(por exemplo "Lei nº 9.250, de 1995"), e article é só o número do artigo, ou null se '
    "não houver. Se não tiver informação suficiente para responder, diga isso na resposta e "
    "marque insufficient como true."
)
_CLOSED_BOOK = " Use o seu próprio conhecimento."
_WITH_EXCERPTS = " Use os trechos de legislação fornecidos."


class _Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    law: str
    article: str | None


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    citations: list[_Citation]
    insufficient: bool


def build_request(question: Question, context: list[Chunk] | None) -> Request:
    """context is None for the closed-book variant."""
    asked = f"Pergunta: {question.text}"
    if context is not None:
        excerpts = "\n\n".join(
            f"[{n}] {chunk.doc_id} (artigos: {', '.join(chunk.articles) or 'nenhum'})\n{chunk.text}"
            for n, chunk in enumerate(context, start=1)
        )
        asked = f"Trechos:\n\n{excerpts}\n\n{asked}"
    return Request(
        instructions=_TASK + (_CLOSED_BOOK if context is None else _WITH_EXCERPTS),
        input=asked,
        schema=_Answer.model_json_schema(),
    )


def predict(
    question: Question, retrieved: list[Retrieved], reply: Reply
) -> tuple[Prediction, str | None]:
    """(the row, what failed). A reply that cannot be used is an empty answer, and still costs."""
    failure: str | None = None if reply.status == "ok" else reply.status
    answer = _Answer(answer="", citations=[], insufficient=False)
    if failure is None:
        try:
            answer = _Answer.model_validate_json(reply.text)
        except ValidationError:
            failure = "malformed"
    return (
        Prediction(
            question_id=question.id,
            retrieved=retrieved,
            answer=answer.answer,
            insufficient=answer.insufficient,
            citations=[Citation(doc_id=c.law, article=c.article) for c in answer.citations],
            input_tokens=reply.usage.input_tokens,
            output_tokens=reply.usage.output_tokens,
            reasoning_tokens=reply.usage.reasoning_tokens,
            cost_usd=reply.cost_usd,
            latency_ms=reply.latency_ms,
        ),
        failure,
    )
