"""모델, 노드, 채점기가 공유하는 계약. 학습 중에는 이 파일을 참고하세요."""

from dataclasses import dataclass
from typing import Protocol, TypedDict

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ConfigDict

PLAN_SEARCH = "plan_search"
RETRIEVE = "retrieve"
ASSESS = "assess"
REWRITE = "rewrite"
ANSWER = "answer"
VERIFY = "verify"
ABSTAIN = "abstain"

MAX_REWRITES = 2
ABSTAIN_TEXT = "근거 없음"


@dataclass(frozen=True)
class Document:
    """한 페이지. source는 경로를 제외한 파일명이고 page는 1부터 시작한다."""

    source: str
    page: int
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Citation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    chunk_id: str
    quote: str


class Assessment(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    sufficient: bool


class Draft(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    answer: str
    citations: list[Citation]


class BoundModel(Protocol):
    def invoke(self, query: str) -> AIMessage: ...


class Model(Protocol):
    def bind_tools(self, tools: list[BaseTool]) -> BoundModel: ...
    def assess(self, question: str, hits: list[Hit]) -> Assessment: ...
    def rewrite(self, question: str, query: str) -> str: ...
    def answer(self, question: str, hits: list[Hit]) -> Draft: ...


@dataclass(frozen=True)
class Deps:
    tool: BaseTool
    llm: Model


class QAState(TypedDict):
    """그래프가 유지하는 전체 상태. hits는 마지막 검색 결과만 보관한다."""

    question: str
    query: str
    rewrites: int
    hits: list[Hit]
    sufficient: bool
    answer: str
    citations: list[Citation]
    tool_request: AIMessage | None
    searches: int


class StateUpdate(TypedDict, total=False):
    """노드에서 바뀐 필드만 반환하기 위한 부분 상태."""

    question: str
    query: str
    rewrites: int
    hits: list[Hit]
    sufficient: bool
    answer: str
    citations: list[Citation]
    tool_request: AIMessage | None
    searches: int


def initial_state(question: str) -> QAState:
    return QAState(
        question=question,
        query=question,
        rewrites=0,
        hits=[],
        sufficient=False,
        answer="",
        citations=[],
        tool_request=None,
        searches=0,
    )


@dataclass(frozen=True)
class Evidence:
    source: str
    page: int
    quote: str


@dataclass(frozen=True)
class EvalCase:
    question: str
    answers: list[str]
    evidence: Evidence | None


@dataclass(frozen=True)
class EvalResult:
    case: EvalCase
    hits: list[Hit]
    answer: str
    citations: list[Citation]
    retrieval_count: int
