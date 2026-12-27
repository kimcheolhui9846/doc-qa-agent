"""학습한 그래프에 질문하거나 같은 자료로 두 방식의 결과를 비교한다."""

import argparse
import json
from pathlib import Path

from qa.baseline import run_baseline
from qa.clients import make_clients
from qa.config import K, OVERLAP, SIZE
from qa.eval_io import load_cases
from qa.graph import build_graph
from qa.io import load_documents
from qa.metrics import answer_accuracy, hit_at_k
from qa.retrieval import split_document
from qa.tools import build_index, make_search_tool
from qa.types import Deps, EvalResult, QAState, initial_state

DATA = Path(__file__).resolve().parents[1] / "data"


def _dependencies(folder: Path, k: int, real: bool) -> Deps:
    chunks = [
        chunk
        for page in load_documents(folder)
        for chunk in split_document(page, SIZE, OVERLAP)
    ]
    if not chunks:
        raise ValueError("검색할 문서 내용이 없습니다.")
    llm, embedder = make_clients(real=real)
    vectors = build_index(chunks, embedder)
    return Deps(make_search_tool(chunks, vectors, embedder, k), llm)


def _summary(results: list[EvalResult], k: int) -> dict:
    return {
        "count": len(results),
        "k": k,
        "hit_at_k": hit_at_k(results, k),
        "answer_accuracy": answer_accuracy(results),
        "searches": sum(item.retrieval_count for item in results),
    }


def _evaluate(path: Path, deps: Deps, ask, k: int) -> dict:
    runs = {"baseline": [], "graph": []}
    for case in load_cases(path):
        # 채점용 정답과 근거는 두 실행이 끝난 뒤에만 결과에 결합한다.
        states = {
            "baseline": run_baseline(case.question, deps),
            "graph": ask(case.question),
        }
        for name, state in states.items():
            runs[name].append(EvalResult(
                case, state["hits"], state["answer"], state["citations"], state["searches"]
            ))
    return {name: _summary(results, k) for name, results in runs.items()}


def _response(state: QAState) -> dict:
    sources = {hit.chunk.id: hit.chunk for hit in state["hits"]}
    return {
        "answer": state["answer"],
        "citations": [
            {
                **citation.model_dump(),
                "source": sources[citation.chunk_id].source,
                "page": sources[citation.chunk_id].page,
            }
            for citation in state["citations"]
        ],
        "searches": state["searches"],
        "rewrites": state["rewrites"],
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ask_cmd = commands.add_parser("ask", help="한 가지 질문에 답합니다.")
    ask_cmd.add_argument("question")
    eval_cmd = commands.add_parser("eval", help="단순 RAG와 그래프를 비교합니다.")
    eval_cmd.add_argument("--cases", type=Path, default=DATA / "eval.jsonl")
    for command in (ask_cmd, eval_cmd):
        command.add_argument("--docs", type=Path, default=DATA / "docs")
        command.add_argument("--k", type=int, default=K)
        command.add_argument("--real", action="store_true", help="실제 API 사용 (과금 가능)")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k는 양수여야 합니다.")
    if args.command == "ask" and not args.question.strip():
        parser.error("질문을 입력하세요.")

    deps = _dependencies(args.docs, args.k, args.real)
    graph = build_graph(deps)

    def ask(question: str) -> QAState:
        return graph.invoke(initial_state(question), config={"recursion_limit": 15})

    if args.command == "ask":
        output = _response(ask(args.question))
    else:
        output = _evaluate(args.cases, deps, ask, args.k)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except NotImplementedError as exc:
        raise SystemExit(f"아직 채워야 할 함수가 있습니다. README에서 {exc} 과제를 확인하세요.") from None
