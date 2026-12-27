"""3일차의 평가 지표와 CLI 비교를 채점한다."""

import json
from pathlib import Path

import pytest

from qa.metrics import answer_accuracy, hit_at_k
from qa.types import ABSTAIN_TEXT, Chunk, EvalCase, EvalResult, Evidence, Hit


ROOT = Path(__file__).resolve().parents[1]
GOLD = Evidence("guide.pdf", 2, "접수 방법")
CORRECT = Hit(Chunk("generated-id", "guide.pdf", 2, "\u110c\u1165\u11b8수\n 방법은 안내를 참고하세요."), 0.5)
WRONG_PAGE = Hit(Chunk("bad-page", "guide.pdf", 1, CORRECT.chunk.text), 0.9)
WRONG_FILE = Hit(Chunk("bad-file", "other.pdf", 2, CORRECT.chunk.text), 0.8)
WRONG_QUOTE = Hit(Chunk("bad-quote", "guide.pdf", 2, "일정 안내"), 0.8)
ANSWERABLE = EvalCase("접수는 어떻게 하나요?", ["접수 방법", "접수 안내"], GOLD)
UNANSWERABLE = EvalCase("정원은 몇 명인가요?", [ABSTAIN_TEXT], None)


def result(case, hits, answer=""):
    return EvalResult(case=case, hits=hits, answer=answer, citations=[], retrieval_count=1)


@pytest.mark.stub("hit_at_k")
def test_hit_at_k_excludes_unanswerable_and_checks_all_evidence_fields():
    rows = [
        result(ANSWERABLE, [WRONG_PAGE, CORRECT]),
        result(ANSWERABLE, [WRONG_FILE, WRONG_QUOTE]),
        result(ANSWERABLE, [CORRECT]),
        result(UNANSWERABLE, [CORRECT], ABSTAIN_TEXT),
    ]

    assert hit_at_k(rows, k=1) == pytest.approx(1 / 3)
    assert hit_at_k(rows, k=2) == pytest.approx(2 / 3)


@pytest.mark.stub("hit_at_k")
def test_hit_at_k_is_zero_without_answerable_cases():
    assert hit_at_k([], k=3) == 0.0
    assert hit_at_k([result(UNANSWERABLE, [])], k=3) == 0.0


@pytest.mark.stub("answer_accuracy")
def test_answer_accuracy_normalizes_all_allowed_answers_and_counts_abstentions():
    rows = [
        result(ANSWERABLE, [], "  \u110c\u1165\u11b8수  \n안내 "),
        result(ANSWERABLE, [], "접수 안내 외 내용"),
        result(ANSWERABLE, [], ABSTAIN_TEXT),
        result(UNANSWERABLE, [], ABSTAIN_TEXT),
        result(UNANSWERABLE, [], "없는 정원"),
    ]
    assert answer_accuracy(rows) == pytest.approx(2 / 5)


@pytest.mark.stub("answer_accuracy")
def test_answer_accuracy_on_empty_input():
    assert answer_accuracy([]) == 0.0


@pytest.mark.stub("split_document")
def test_cli_compares_both_methods_on_same_cases_and_k(capsys):
    from qa.cli import main
    from qa.eval_io import load_cases

    cases = load_cases(ROOT / "data" / "eval.jsonl")
    main(["eval", "--k", "2"])
    report = json.loads(capsys.readouterr().out)

    baseline = report["baseline"]
    graph = report["graph"]
    for method in (baseline, graph):
        assert method["k"] == 2
        assert method["count"] == len(cases)
        assert 0 <= method["hit_at_k"] <= 1
        assert 0 <= method["answer_accuracy"] <= 1
    assert baseline["searches"] == len(cases)
    assert len(cases) <= graph["searches"] <= 3 * len(cases)
