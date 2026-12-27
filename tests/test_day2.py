"""2일차의 검색 도구 호출, 노드와 그래프를 채점한다."""

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph.state import CompiledStateGraph

from conftest import ScriptedModel, search_request
from qa import nodes
from qa.graph import build_graph, route_after_assess
from qa.types import ABSTAIN_TEXT, Assessment, Chunk, Citation, Draft, Hit, initial_state


QUESTION = "신청 절차는 무엇인가요?"
QUERY = "새 검색어"
HIT = Hit(Chunk("current", "guide.txt", 1, "신청서를 제출하세요. 다음날 확인합니다."), 0.9)
OLD_HIT = Hit(Chunk("old", "guide.txt", 1, "옛날 안내입니다."), 0.3)
VALID = Citation(chunk_id="current", quote="신청서를 제출하세요.")
DRAFT = Draft(answer="신청서를 제출합니다.", citations=[VALID])


@pytest.mark.stub("plan_search")
def test_plan_search_passes_current_query_without_running_tool(make_deps):
    request = search_request("도구 검색어")
    model = ScriptedModel(plans=[request])
    deps, queries = make_deps(model, {})
    state = initial_state(QUESTION)
    state["query"] = QUERY

    result = nodes.plan_search(state, deps)

    assert result["tool_request"] == request
    assert deps.tool in model.bound_tools
    assert model.plan_queries == [QUERY]
    assert queries == []


@pytest.mark.stub("retrieve")
@pytest.mark.parametrize(("request_kind", "query"), [("tool", "도구 검색어"), ("none", QUERY)])
def test_retrieve_uses_requested_query_or_current_query(make_deps, request_kind, query):
    deps, queries = make_deps(ScriptedModel(), {query: [HIT]})
    state = initial_state(QUESTION)
    state.update(query=QUERY, hits=[OLD_HIT], searches=1)
    state["tool_request"] = (
        search_request(query) if request_kind == "tool" else AIMessage(content="도구 호출 없음")
    )

    result = nodes.retrieve(state, deps)

    assert queries == [query]
    assert result["searches"] == 2
    assert result["hits"] == [HIT]


def invalid_requests():
    cases = [
        ("wrong-name", [{"name": "lookup", "args": {"query": QUERY}, "id": "bad"}]),
        ("missing-query", [{"name": "search", "args": {}, "id": "bad"}]),
        ("extra-key", [{"name": "search", "args": {"query": QUERY, "k": 2}, "id": "bad"}]),
        ("blank-query", [{"name": "search", "args": {"query": " \t"}, "id": "bad"}]),
        ("nonstring-query", [{"name": "search", "args": {"query": 5}, "id": "bad"}]),
        ("multiple-calls", [*search_request(QUERY).tool_calls, *search_request(QUERY, "second").tool_calls]),
    ]
    for case, calls in cases:
        yield pytest.param(AIMessage(content="", tool_calls=calls), id=case)
    yield pytest.param(
        AIMessage(
            content="",
            invalid_tool_calls=[{"name": "search", "args": "{", "id": "bad", "error": "JSON"}],
        ),
        id="unparsed-json",
    )
    yield pytest.param(
        AIMessage(
            content="",
            tool_calls=search_request(QUERY).tool_calls,
            invalid_tool_calls=[{"name": "search", "args": "{", "id": "bad", "error": "JSON"}],
        ),
        id="valid-plus-unparsed",
    )


@pytest.mark.stub("retrieve")
@pytest.mark.parametrize("tool_message", list(invalid_requests()))
def test_invalid_requests_count_once_without_reusing_hits(make_deps, tool_message):
    deps, queries = make_deps(ScriptedModel(), {QUERY: [HIT]})
    state = initial_state(QUESTION)
    state.update(query=QUERY, hits=[OLD_HIT], searches=1, tool_request=tool_message)

    result = nodes.retrieve(state, deps)

    assert result["searches"] == 2
    assert result["hits"] == []
    assert queries == []


@pytest.mark.stub("assess")
@pytest.mark.parametrize("sufficient", [False, True])
def test_assess_uses_first_question_and_latest_hits(make_deps, sufficient):
    model = ScriptedModel(assessments=[Assessment(sufficient=sufficient)])
    deps, _ = make_deps(model, {})
    state = initial_state(QUESTION)
    state.update(query=QUERY, hits=[HIT])

    result = nodes.assess(state, deps)

    assert result["sufficient"] is sufficient
    assert model.assess_calls == [(QUESTION, [HIT])]


@pytest.mark.stub("rewrite")
def test_rewrite_advances_only_search_query_and_count(make_deps):
    model = ScriptedModel(rewrites=["세 번째 검색어"])
    deps, _ = make_deps(model, {})
    state = initial_state(QUESTION)
    state.update(query=QUERY, rewrites=1)

    result = {**state, **nodes.rewrite(state, deps)}

    assert result["query"] == "세 번째 검색어"
    assert result["rewrites"] == 2
    assert result["question"] == QUESTION
    assert model.rewrite_calls == [(QUESTION, QUERY)]


@pytest.mark.stub("answer")
@pytest.mark.parametrize("draft", [DRAFT, Draft(answer="", citations=[])])
def test_answer_turns_structured_draft_into_state_update(make_deps, draft):
    model = ScriptedModel(drafts=[draft])
    deps, _ = make_deps(model, {})
    state = initial_state(QUESTION)
    state.update(query=QUERY, hits=[HIT])

    result = nodes.answer(state, deps)

    assert result["answer"] == draft.answer
    assert result["citations"] == draft.citations
    assert model.answer_calls == [(QUESTION, [HIT])]


@pytest.mark.stub("verify")
def test_verify_keeps_quote_after_nfc_and_whitespace_normalization(make_deps):
    state = initial_state(QUESTION)
    hit = Hit(Chunk("unicode", "guide.txt", 1, "접수  방법은\n신청서입니다."), 1.0)
    quote = "\u110c\u1165\u11b8수 방법은 신청서입니다."
    citation = Citation(chunk_id="unicode", quote=quote)
    state.update(hits=[hit], answer="신청서를 사용합니다.", citations=[citation])
    deps, _ = make_deps(ScriptedModel(), {})

    result = {**state, **nodes.verify(state, deps)}

    assert result["answer"] == state["answer"]
    assert result["citations"] == [citation]


@pytest.mark.stub("verify")
@pytest.mark.parametrize(
    "citations",
    [
        pytest.param([], id="missing"),
        pytest.param([Citation(chunk_id="current", quote="  ")], id="blank"),
        pytest.param([Citation(chunk_id="old", quote="옛날 안내입니다.")], id="old-id"),
        pytest.param([Citation(chunk_id="current", quote="없는 인용")], id="invented-quote"),
        pytest.param([VALID, Citation(chunk_id="current", quote="없는 인용")], id="mixed"),
    ],
)
def test_verify_discards_draft_if_any_citation_is_invalid(make_deps, citations):
    deps, _ = make_deps(ScriptedModel(), {})
    state = initial_state(QUESTION)
    state.update(hits=[HIT], answer="초안", citations=citations)

    result = {**state, **nodes.verify(state, deps)}

    assert result["answer"] == ABSTAIN_TEXT
    assert result["citations"] == []


@pytest.mark.stub("abstain")
def test_abstain_clears_any_previous_draft(make_deps):
    deps, _ = make_deps(ScriptedModel(), {})
    state = initial_state(QUESTION)
    state.update(answer=DRAFT.answer, citations=[VALID])

    result = {**state, **nodes.abstain(state, deps)}

    assert result["answer"] == ABSTAIN_TEXT
    assert result["citations"] == []


@pytest.mark.stub("route_after_assess")
@pytest.mark.parametrize(
    ("sufficient", "rewrites", "expected"),
    [(True, 0, "answer"), (True, 2, "answer"), (False, 0, "rewrite"),
     (False, 1, "rewrite"), (False, 2, "abstain")],
)
def test_route_after_assessment(sufficient, rewrites, expected):
    state = initial_state(QUESTION)
    state.update(sufficient=sufficient, rewrites=rewrites, searches=rewrites + 1)
    assert route_after_assess(state) == expected


@pytest.mark.stub("build_graph")
def test_compiled_graph_contains_required_nodes_and_edges(make_deps):
    deps, _ = make_deps(ScriptedModel(), {})
    compiled = build_graph(deps)

    assert isinstance(compiled, CompiledStateGraph)
    graph = compiled.get_graph()
    assert {"plan_search", "retrieve", "assess", "rewrite", "answer", "verify", "abstain"} <= graph.nodes.keys()
    assert {
        ("__start__", "plan_search"),
        ("plan_search", "retrieve"),
        ("retrieve", "assess"),
        ("assess", "answer"),
        ("assess", "rewrite"),
        ("assess", "abstain"),
        ("rewrite", "plan_search"),
        ("answer", "verify"),
        ("verify", "__end__"),
        ("abstain", "__end__"),
    } <= {(edge.source, edge.target) for edge in graph.edges}


@pytest.mark.stub("build_graph")
@pytest.mark.parametrize("succeeds_at", [1, 2, 3, None], ids=["first", "second", "third", "never"])
def test_graph_tracks_searches_rewrites_and_original_question(make_deps, succeeds_at):
    rewritten_queries = ["새 검색어 첫째", "새 검색어 둘째"]
    queries = [QUESTION, *rewritten_queries]
    tool_queries = [f"도구 검색어 {i}" for i in range(1, 4)]
    # 제한이 풀리는 변이를 검출하기 위해 네 번째 시도도 관찰할 수 있게 준비한다.
    tool_queries.append("허용하면 안 되는 검색어")
    searches = succeeds_at or 3
    results_by_query = {query: [OLD_HIT] for query in tool_queries}
    if succeeds_at:
        results_by_query[tool_queries[succeeds_at - 1]] = [HIT]
    model = ScriptedModel(
        plans=[search_request(query, f"call-{i}") for i, query in enumerate(tool_queries)],
        rewrites=[*rewritten_queries, "허용하면 안 되는 재작성"],
        assessments=[Assessment(sufficient=i == succeeds_at) for i in range(1, 5)],
        drafts=[DRAFT],
    )
    deps, executed = make_deps(model, results_by_query)

    result = build_graph(deps).invoke(initial_state(QUESTION), config={"recursion_limit": 15})

    assert model.plan_queries == queries[:searches]
    assert executed == tool_queries[:searches]
    assert result["question"] == QUESTION
    assert result["searches"] == searches
    assert result["rewrites"] == searches - 1
    assert model.rewrite_calls == [(QUESTION, query) for query in queries[:searches - 1]]
    assert model.assess_calls == [(QUESTION, results_by_query[query]) for query in tool_queries[:searches]]
    assert result["hits"] == results_by_query[tool_queries[searches - 1]]
    if succeeds_at:
        assert model.answer_calls == [(QUESTION, [HIT])]
        assert result["answer"] == DRAFT.answer
        assert result["citations"] == [VALID]
    else:
        assert model.answer_calls == []
        assert result["answer"] == ABSTAIN_TEXT
        assert result["citations"] == []


@pytest.mark.stub("build_graph")
def test_graph_discards_quote_from_an_earlier_search(make_deps):
    model = ScriptedModel(
        plans=[search_request("첫째"), search_request("둘째")],
        rewrites=[QUERY],
        assessments=[Assessment(sufficient=False), Assessment(sufficient=True)],
        drafts=[Draft(answer="예전 초안", citations=[Citation(chunk_id="old", quote=OLD_HIT.chunk.text)])],
    )
    deps, _ = make_deps(model, {"첫째": [OLD_HIT], "둘째": [HIT]})

    result = build_graph(deps).invoke(initial_state(QUESTION), config={"recursion_limit": 15})

    assert result["hits"] == [HIT]
    assert result["answer"] == ABSTAIN_TEXT
    assert result["citations"] == []
