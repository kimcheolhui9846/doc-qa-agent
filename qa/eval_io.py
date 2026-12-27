"""평가 문항과 정규화 규칙. 모델에는 EvalCase가 전달되지 않는다."""

import json
import unicodedata
from pathlib import Path

from qa.types import ABSTAIN_TEXT, EvalCase, Evidence


def normalize_quote(text: str) -> str:
    """조합형과 분해형 한글을 통일하고 연속 공백과 줄바꿈을 한 칸으로 줄인다."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def normalize_answer(text: str) -> str:
    """문장 부호는 보존하고, 영문 대소문자는 구분하지 않는다."""
    return normalize_quote(text).casefold()


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("비어 있지 않은 문자열이 필요합니다.")
    return value


def _case(row: dict) -> EvalCase:
    question = _text(row["question"])
    answers = row["answers"]
    if not isinstance(answers, list) or not answers:
        raise ValueError("허용 답을 한 개 이상 지정하세요.")
    answers = [_text(answer) for answer in answers]
    item = row["evidence"]
    if item is None:
        if answers != [ABSTAIN_TEXT]:
            raise ValueError("근거가 없는 문항의 허용 답을 확인하세요.")
        return EvalCase(question, answers, None)

    page = item["page"]
    if type(page) is not int or page < 1:
        raise ValueError("페이지 번호는 1부터 시작하는 정수입니다.")
    evidence = Evidence(_text(item["source"]), page, _text(item["quote"]))
    return EvalCase(question, answers, evidence)


def load_cases(path: Path) -> list[EvalCase]:
    """UTF-8 JSONL을 읽는다. 잘못된 문항은 파일명과 줄 번호로 알린다."""
    cases = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                cases.append(_case(json.loads(line)))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path.name} {line_no}행의 평가 문항이 잘못됐습니다.") from exc
    if not cases:
        raise ValueError(f"{path.name}에 평가 문항이 없습니다.")
    return cases
