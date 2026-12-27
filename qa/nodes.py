"""QA 그래프의 각 단계를 담당하는 노드."""

from qa.eval_io import normalize_quote
from qa.types import ABSTAIN_TEXT, Deps, QAState, StateUpdate


def plan_search(state: QAState, deps: Deps) -> StateUpdate:
    """검색 도구 호출을 요청합니다."""
    model = deps.llm.bind_tools([deps.tool])
    return {"tool_request": model.invoke(state["query"])}


def retrieve(state: QAState, deps: Deps) -> StateUpdate:
    """유효한 요청일 때만 검색합니다."""
    message = state["tool_request"]
    calls = message.tool_calls if message else []
    invalid_calls = message.invalid_tool_calls if message else []
    raw_calls = message.additional_kwargs.get("tool_calls") if message else None
    query = None

    if not calls and not invalid_calls and not raw_calls:
        query = state["query"]
    elif len(calls) == 1 and not invalid_calls and calls[0]["name"] == "search":
        args = calls[0]["args"]
        if set(args) == {"query"}:
            query = args["query"]

    hits = []
    if isinstance(query, str) and query.strip():
        hits = deps.tool.invoke({"query": query})

    return {"hits": hits, "searches": state["searches"] + 1}


def assess(state: QAState, deps: Deps) -> StateUpdate:
    """검색 결과가 충분한지 평가합니다."""
    result = deps.llm.assess(state["question"], state["hits"])
    return {"sufficient": result.sufficient}


def rewrite(state: QAState, deps: Deps) -> StateUpdate:
    """검색어를 다시 작성합니다."""
    query = deps.llm.rewrite(state["question"], state["query"])
    return {"query": query, "rewrites": state["rewrites"] + 1}


def answer(state: QAState, deps: Deps) -> StateUpdate:
    """답변 초안과 인용을 만듭니다."""
    draft = deps.llm.answer(state["question"], state["hits"])
    return {"answer": draft.answer, "citations": draft.citations}


def verify(state: QAState, deps: Deps) -> StateUpdate:
    """모든 인용이 검색 결과에 있는지 확인합니다."""
    if not state["citations"]:
        return abstain(state, deps)

    texts = {hit.chunk.id: normalize_quote(hit.chunk.text) for hit in state["hits"]}
    for citation in state["citations"]:
        quote = normalize_quote(citation.quote)
        if not quote or quote not in texts.get(citation.chunk_id, ""):
            return abstain(state, deps)

    return {}


def abstain(state: QAState, deps: Deps) -> StateUpdate:
    """답변을 보류합니다."""
    return {"answer": ABSTAIN_TEXT, "citations": []}
