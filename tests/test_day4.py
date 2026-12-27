"""실패를 재현한 뒤 수정하고, 전체 테스트와 평가를 다시 실행한다.

질문, 원인, 변경 내용과 남은 한계를 README에 기록한다.
"""

import unicodedata

import pytest

from qa.cli import DATA, _dependencies
from qa.clients import FakeModel
from qa.config import K
from qa.graph import build_graph
from qa.types import ABSTAIN_TEXT, Chunk, Hit, initial_state


@pytest.fixture(scope="module")
def graph():
    return build_graph(_dependencies(DATA / "docs", K, False))


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("종이책 대출 기간은 며칠인가요?", "종이책 대출 기간은 14일입니다."),
        ("도서관 반납함은 어디에 있나요?", "반납함은 도서관 동문 오른쪽에 있습니다."),
    ],
    ids=["paper-loan-period", "return-box-location"],
)
def test_graph_answers_from_the_first_search(graph, question, expected):
    state = graph.invoke(initial_state(question))

    assert state["answer"] == expected
    assert state["searches"] == 1
    assert state["rewrites"] == 0
    assert state["question"] == state["query"] == question
    (citation,) = state["citations"]
    assert citation.quote == expected
    chunk = next(hit.chunk for hit in state["hits"] if hit.chunk.id == citation.chunk_id)
    assert (chunk.source, chunk.page) == ("loans.txt", 1)


@pytest.mark.parametrize(
    "question",
    [
        "도서관 반납함은 무슨 색깔인가?",
        "도서관 반납함은 무슨 색인가요?",
        "종이책 대출 연장 기간은 며칠인가요?",
        "전자책 대출 연장 기간은 얼마인가요?",
    ],
    ids=["color-casual", "color-polite", "paper-renewal", "ebook-renewal"],
)
def test_graph_still_abstains_when_evidence_is_missing(graph, question):
    state = graph.invoke(initial_state(question))

    assert state["answer"] == ABSTAIN_TEXT
    assert state["citations"] == []


@pytest.mark.parametrize("ending", ["?", "?!？！．"], ids=["ascii", "mixed-fullwidth"])
def test_assess_accepts_decomposed_korean_question_with_whitespace(ending):
    question = unicodedata.normalize("NFD", f"  도서관\t반납함은  어디에\n있나요{ending}  ")
    hits = [Hit(Chunk("box", "guide.txt", 1, "반납함은 도서관 동문 오른쪽에 있습니다."), 1.0)]

    assert FakeModel().assess(question, hits).sufficient


def test_assess_keeps_question_word_attached_to_a_noun():
    question = "도서관 반납함은가격얼마인가요?"
    hits = [Hit(Chunk("box", "guide.txt", 1, "도서관 반납함은가격"), 1.0)]

    assert not FakeModel().assess(question, hits).sufficient
