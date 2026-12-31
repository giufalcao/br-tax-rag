from br_tax_rag.data import Question
from br_tax_rag.split import is_linked_to, make_split


def q(number: int, docs: bool = True, links: tuple[str, ...] = ()) -> Question:
    return Question(
        id=f"{number:03}",
        theme="T",
        text="?",
        answer="a",
        gold_docs={"Lei"} if docs else set(),
        gold_articles=set(),
        links=links,
    )


QUESTIONS = [q(n, docs=n <= 70) for n in range(1, 101)]


def test_split_is_seeded_stratified_and_complete() -> None:
    split = make_split(QUESTIONS, seed=7)
    assert split == make_split(list(reversed(QUESTIONS)), seed=7)
    assert split != make_split(QUESTIONS, seed=8)
    assert (len(split["dev"]), len(split["test"])) == (70, 30)
    assert set(split["dev"]) | set(split["test"]) == {x.id for x in QUESTIONS}
    assert sum(i <= "070" for i in split["test"]) == 21


def test_links_count_in_both_directions() -> None:
    questions = [q(1, links=("002",)), q(2), q(3)]
    assert is_linked_to(questions, ids=["002", "003"], others=["001"]) == {"002"}
