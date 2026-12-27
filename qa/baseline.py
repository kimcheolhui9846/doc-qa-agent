"""비교 기준: 한 번 검색하고 바로 답을 작성한다.

답의 근거를 확인하거나 다시 검색하지 않는다. 그래프 실행 결과와 비교할 때 사용한다.
"""

from qa.types import Deps, QAState, initial_state


def run_baseline(question: str, deps: Deps) -> QAState:
    state = initial_state(question)
    hits = deps.tool.invoke({"query": question})
    draft = deps.llm.answer(question, hits)
    state.update(hits=hits, answer=draft.answer, citations=draft.citations, searches=1)
    return state
