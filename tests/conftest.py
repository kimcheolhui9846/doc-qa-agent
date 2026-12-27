"""실제 모델 호출 없이 그래프의 입력과 출력을 제어하는 테스트 도구."""

from collections import deque

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from qa.types import Assessment, Deps, Draft, Hit


def pytest_configure(config):
    config.addinivalue_line("markers", "stub(name): 빈칸 배포본에서 처음 도달하는 함수")


def search_request(query: str, call_id: str = "call-1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "search", "args": {"query": query}, "id": call_id}])


class ScriptedModel:
    """미리 준비한 도구 요청, 근거 판단, 재작성, 초안을 차례로 반환한다."""

    def __init__(self, plans=(), assessments=(), rewrites=(), drafts=()):
        self.plans = deque(plans)
        self.assessments = deque(assessments)
        self.rewrites = deque(rewrites)
        self.drafts = deque(drafts)
        self.bound_tools = []
        self.plan_queries = []
        self.assess_calls = []
        self.rewrite_calls = []
        self.answer_calls = []

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, query: str) -> AIMessage:
        self.plan_queries.append(query)
        return self.plans.popleft()

    def assess(self, question: str, hits: list[Hit]) -> Assessment:
        self.assess_calls.append((question, list(hits)))
        return self.assessments.popleft()

    def rewrite(self, question: str, query: str) -> str:
        self.rewrite_calls.append((question, query))
        return self.rewrites.popleft()

    def answer(self, question: str, hits: list[Hit]) -> Draft:
        self.answer_calls.append((question, list(hits)))
        return self.drafts.popleft()


@pytest.fixture
def make_deps():
    def factory(model, search_results):
        queries = []

        def search(query: str) -> list[Hit]:
            queries.append(query)
            return search_results[query]

        tool = StructuredTool.from_function(
            func=search, name="search", description="테스트 검색 결과를 반환한다."
        )
        return Deps(tool=tool, llm=model), queries

    return factory
