"""페이지 분할과 코사인 유사도 검색."""

import numpy as np
from numpy import ndarray

from qa.types import Chunk, Document, Hit


def split_document(doc: Document, size: int, overlap: int) -> list[Chunk]:
    """페이지를 글자 수 기준으로 나누고 원문과 출처를 보존한다."""
    if not 0 <= overlap < size:
        raise ValueError("0 <= overlap < size")
    if not doc.text.strip():
        return []

    chunks = []
    for start in range(0, len(doc.text), size - overlap):
        end = start + size
        chunks.append(Chunk(
            id=f"{doc.source}:{doc.page}:{start}",
            source=doc.source,
            page=doc.page,
            text=doc.text[start:end],
        ))
        if end >= len(doc.text):
            break
    return chunks


def search(query_vector: ndarray, vectors: ndarray, chunks: list[Chunk], k: int) -> list[Hit]:
    """코사인 유사도 상위 k건을 반환하고 동점은 입력 순서를 유지한다."""
    if not chunks or k <= 0:
        return []

    dot_products = vectors @ query_vector
    lengths = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector)
    scores = np.divide(
        dot_products, lengths, out=np.zeros(len(chunks)), where=lengths != 0
    )
    top_indices = np.argsort(-scores, kind="stable")[:k]
    return [Hit(chunks[index], float(scores[index])) for index in top_indices]
