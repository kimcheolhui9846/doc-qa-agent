"""두 방식에 동일한 검색 및 답변 평가 지표를 적용한다."""

from qa.eval_io import normalize_answer, normalize_quote
from qa.types import EvalResult


def hit_at_k(results: list[EvalResult], k: int) -> float:
    """근거가 있는 문항 중 마지막 상위 k건에서 근거를 찾은 비율을 반환한다."""
    if k <= 0:
        return 0.0

    answerable = 0
    found = 0
    for result in results:
        evidence = result.case.evidence
        if evidence is None:
            continue
        answerable += 1
        quote = normalize_quote(evidence.quote)
        if any(
            hit.chunk.source == evidence.source
            and hit.chunk.page == evidence.page
            and quote in normalize_quote(hit.chunk.text)
            for hit in result.hits[:k]
        ):
            found += 1
    return found / answerable if answerable else 0.0


def answer_accuracy(results: list[EvalResult]) -> float:
    """전체 문항 중 정규화한 답변이 허용 답과 일치한 비율을 반환한다."""
    if not results:
        return 0.0

    correct = 0
    for result in results:
        answer = normalize_answer(result.answer)
        if any(answer == normalize_answer(allowed) for allowed in result.case.answers):
            correct += 1
    return correct / len(results)
