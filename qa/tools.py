"""문서 색인을 만들고 검색 함수를 LangChain 도구로 감싼다."""

import numpy as np
from langchain_core.tools import BaseTool, tool

from qa import retrieval
from qa.types import Chunk, Hit


def build_index(chunks: list[Chunk], embedder) -> np.ndarray:
    """청크 순서와 행 순서가 같은 (n, d) 임베딩 행렬을 만든다."""
    if not chunks:
        return np.empty((0, 0))
    return np.asarray(embedder.embed_documents([c.text for c in chunks]), dtype=float)


def make_search_tool(
    chunks: list[Chunk], vectors: np.ndarray, embedder, k: int
) -> BaseTool:
    """색인과 k는 도구 안에 묶어 두고, 모델에게는 query 인자만 보여 준다."""

    @tool("search")
    def search_tool(query: str) -> list[Hit]:
        """문서에서 질문의 근거가 될 구절을 검색한다."""
        query_vector = np.asarray(embedder.embed_query(query), dtype=float)
        return retrieval.search(query_vector, vectors, chunks, k)

    return search_tool
