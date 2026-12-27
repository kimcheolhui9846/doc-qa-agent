"""TXT와 PDF를 페이지 단위의 Document로 읽는다."""

from pathlib import Path

from pypdf import PdfReader

from qa.types import Document

SUFFIXES = {".txt", ".pdf"}


def load_document(path: Path) -> list[Document]:
    """출처 표시를 위해 파일명과 1부터 시작하는 페이지 번호를 함께 보관한다."""
    suffix = path.suffix.lower()
    if suffix == ".txt":
        # utf-8-sig는 Windows 편집기가 붙이는 BOM도 제거한다.
        texts = [path.read_text(encoding="utf-8-sig")]
    elif suffix == ".pdf":
        texts = [page.extract_text() or "" for page in PdfReader(path).pages]
    else:
        raise ValueError(f"지원하지 않는 문서 형식입니다: {path.name}")
    return [Document(path.name, number, text) for number, text in enumerate(texts, start=1)]


def load_documents(folder: Path) -> list[Document]:
    """실행할 때마다 같은 순서가 되도록 파일 경로를 정렬해서 읽는다."""
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
    return [document for path in paths for document in load_document(path)]
