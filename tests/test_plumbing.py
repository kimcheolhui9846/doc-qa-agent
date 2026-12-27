"""배포된 학습용 뼈대의 로더, 설정, 오프라인 모델을 점검한다."""

from pathlib import Path

import numpy as np
from pypdf import PdfWriter

from qa.types import ABSTAIN_TEXT, Chunk, Document, initial_state


ROOT = Path(__file__).resolve().parents[1]


def test_initial_state_uses_original_question_and_fresh_lists():
    state = initial_state("질문")
    assert state["question"] == state["query"] == "질문"
    assert state["searches"] == state["rewrites"] == 0
    assert state["tool_request"] is None
    assert state["hits"] == state["citations"] == []
    assert state["hits"] is not initial_state("다른 질문")["hits"]


def test_txt_is_read_as_utf8(tmp_path):
    from qa.io import load_document

    path = tmp_path / "안내.txt"
    path.write_text("한글 안내", encoding="utf-8")

    assert load_document(path) == [Document(path.name, 1, "한글 안내")]


def test_pdf_reports_one_based_pages(tmp_path):
    from qa.io import load_document

    path = tmp_path / "빈책.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as output:
        writer.write(output)

    assert load_document(path) == [Document(path.name, 1, ""), Document(path.name, 2, "")]


def test_fake_embedding_is_deterministic_and_normalized():
    from qa.clients import FakeEmbedder

    first = np.asarray(FakeEmbedder().embed_query("가상 규정"))
    second = np.asarray(FakeEmbedder().embed_query("가상 규정"))
    empty = np.asarray(FakeEmbedder().embed_query(""))

    assert first.ndim == 1 and first.shape == second.shape == empty.shape
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(np.linalg.norm(first), 1.0)
    np.testing.assert_array_equal(empty, np.zeros_like(first))


def test_build_index_preserves_chunk_row_order():
    from qa.clients import FakeEmbedder
    from qa.tools import build_index

    chunks = [Chunk("a", "doc.txt", 1, "가나다라"), Chunk("b", "doc.txt", 1, "마바사아")]
    embedder = FakeEmbedder()
    index = build_index(chunks, embedder)

    assert isinstance(index, np.ndarray)
    np.testing.assert_allclose(index, [embedder.embed_query(chunk.text) for chunk in chunks])


def test_fake_model_requests_the_bound_search_tool():
    from qa.clients import make_clients
    from qa.tools import build_index, make_search_tool

    llm, embedder = make_clients()
    chunks = [Chunk("a", "doc.txt", 1, "가상 안내입니다.")]
    tool = make_search_tool(chunks, build_index(chunks, embedder), embedder, 1)
    request = llm.bind_tools([tool]).invoke("가상 안내가 있나요?")

    assert tool.name == "search"
    assert len(request.tool_calls) == 1
    call = request.tool_calls[0]
    assert call["name"] == tool.name
    assert isinstance(call["args"]["query"], str) and call["args"]["query"].strip()
    assert isinstance(call["id"], str) and call["id"]


def test_malformed_structured_output_falls_back_safely():
    from qa.clients import parse_assessment, parse_draft

    assessment = parse_assessment({"sufficient": "yes"})
    draft = parse_draft({"answer": "근거 없는 초안", "citations": "깨진 목록"})
    assert assessment.sufficient is False
    assert draft.citations == []


def test_gold_evidence_fits_in_an_overlap_safe_span():
    from qa.config import OVERLAP, SIZE
    from qa.eval_io import load_cases, normalize_quote
    from qa.io import load_documents

    cases = load_cases(ROOT / "data" / "eval.jsonl")
    pages = {
        (doc.source, doc.page): normalize_quote(doc.text)
        for doc in load_documents(ROOT / "data" / "docs")
    }

    assert 20 <= len(cases) <= 30
    assert any(case.evidence is not None for case in cases)
    assert any(case.evidence is None for case in cases)
    for case in cases:
        assert case.answers and all(answer.strip() for answer in case.answers)
        if case.evidence is None:
            assert ABSTAIN_TEXT in case.answers
            continue
        evidence = case.evidence
        quote = normalize_quote(evidence.quote)
        assert 0 < len(quote) <= len(evidence.quote) < SIZE - OVERLAP, case.question
        assert quote in pages[(evidence.source, evidence.page)], case.question
