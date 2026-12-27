"""1일차에 작성하는 문서 분할과 검색을 채점한다."""

import numpy as np
import pytest

from qa.retrieval import search, split_document
from qa.types import Chunk, Document


@pytest.mark.stub("split_document")
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("abcdefghijk", ["abcde", "defgh", "ghijk"]),
        ("abcdefghi", ["abcde", "defgh", "ghi"]),
        ("aaaaaaaa", ["aaaaa", "aaaaa"]),
        ("abc", ["abc"]),
        ("", []),
        (" \n\t", []),
    ],
)
def test_split_keeps_overlap_short_tail_and_page(text, expected):
    doc = Document("guide.pdf", 7, text)
    chunks = split_document(doc, size=5, overlap=2)

    assert [chunk.text for chunk in chunks] == expected
    assert all(chunk.source == doc.source and chunk.page == doc.page for chunk in chunks)
    assert len({chunk.id for chunk in chunks}) == len(chunks)


@pytest.mark.stub("split_document")
def test_chunk_ids_stay_stable_and_distinguish_sources_and_pages():
    doc = Document("guide.pdf", 7, "abcdefgh")
    original_ids = [chunk.id for chunk in split_document(doc, 5, 2)]
    assert original_ids == [chunk.id for chunk in split_document(doc, 5, 2)]
    for other in [Document("other.pdf", 7, doc.text), Document(doc.source, 8, doc.text)]:
        assert set(original_ids).isdisjoint(chunk.id for chunk in split_document(other, 5, 2))


@pytest.mark.stub("split_document")
@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (3, 3), (3, -1)])
def test_split_rejects_invalid_window(size, overlap):
    with pytest.raises(ValueError):
        split_document(Document("guide.txt", 1, "abcdef"), size, overlap)


@pytest.fixture
def vector_rows():
    chunks = [Chunk(name, "guide.txt", 1, name) for name in ["a", "b", "c", "d", "e"]]
    return np.array([[6.0, 8.0], [1.0, 0.0], [2.0, 0.0], [-3.0, 0.0], [0.0, 0.0]]), chunks


@pytest.mark.stub("search")
def test_cosine_normalizes_both_sides_and_keeps_tie_order(vector_rows):
    vectors, chunks = vector_rows
    result = search(np.array([4.0, 0.0]), vectors, chunks, k=3)

    assert [hit.chunk.id for hit in result] == ["b", "c", "a"]
    assert [hit.score for hit in result] == pytest.approx([1.0, 1.0, 0.6])


@pytest.mark.stub("search")
def test_search_limits_to_available_chunks_with_zero_vector(vector_rows):
    vectors, chunks = vector_rows
    result = search(np.array([4.0, 0.0]), vectors, chunks, k=99)

    assert [hit.chunk.id for hit in result] == ["b", "c", "a", "e", "d"]
    assert [hit.score for hit in result] == pytest.approx([1.0, 1.0, 0.6, 0.0, -1.0])


@pytest.mark.stub("search")
def test_zero_query_preserves_order_with_zero_scores(vector_rows):
    vectors, chunks = vector_rows
    result = search(np.zeros(2), vectors, chunks, k=2)

    assert [hit.chunk for hit in result] == chunks[:2]
    assert [hit.score for hit in result] == [0.0, 0.0]


@pytest.mark.stub("search")
@pytest.mark.parametrize("k", [0, -1])
def test_nonpositive_k_returns_no_hits(vector_rows, k):
    vectors, chunks = vector_rows
    assert search(np.array([1.0, 0.0]), vectors, chunks, k=k) == []


@pytest.mark.stub("search")
def test_no_chunks_returns_no_hits():
    assert search(np.array([1.0, 0.0]), np.zeros((0, 2)), [], k=3) == []
