"""QA 노드를 연결하는 그래프."""

from functools import partial
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from qa import nodes
from qa.types import MAX_REWRITES, Deps, QAState


def route_after_assess(state: QAState) -> Literal["answer", "rewrite", "abstain"]:
    """근거가 충분하면 답변하고, 부족하면 재작성 상한에 따라 분기한다."""
    if state["sufficient"]:
        return "answer"
    if state["rewrites"] < MAX_REWRITES:
        return "rewrite"
    return "abstain"


def build_graph(deps: Deps) -> CompiledStateGraph:
    """QA 그래프를 구성해 컴파일한다."""
    builder = StateGraph(QAState)

    for node in (
        nodes.plan_search,
        nodes.retrieve,
        nodes.assess,
        nodes.rewrite,
        nodes.answer,
        nodes.verify,
        nodes.abstain,
    ):
        builder.add_node(node.__name__, partial(node, deps=deps))

    builder.add_edge(START, "plan_search")
    builder.add_edge("plan_search", "retrieve")
    builder.add_edge("retrieve", "assess")
    builder.add_conditional_edges(
        "assess",
        route_after_assess,
        path_map=["answer", "rewrite", "abstain"],
    )
    builder.add_edge("rewrite", "plan_search")
    builder.add_edge("answer", "verify")
    builder.add_edge("verify", END)
    builder.add_edge("abstain", END)

    return builder.compile()
