from pathlib import Path

import chardet
from langchain_community.document_loaders import Docx2txtLoader, PyPDFLoader
from langchain_core.documents import Document

_BINARY_LOADERS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
}

_TEXT_EXTENSIONS = {
    ".txt", ".md", ".csv",
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".json", ".yaml", ".yml",
    ".html", ".css", ".sql", ".jsp", ".java", ".xml",
}


def _sanitize(text: str) -> str:
    """null 바이트·서로게이트 등 토크나이저가 거부하는 문자 제거."""
    return text.encode("utf-8", errors="replace").decode("utf-8").replace("\x00", "")


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    encoding = chardet.detect(raw).get("encoding") or "utf-8"
    return _sanitize(raw.decode(encoding, errors="replace"))


def load_documents(paths: list[Path]) -> list[Document]:
    """파일 목록에서 LangChain Document 리스트 반환."""
    docs: list[Document] = []
    for path in paths:
        suffix = path.suffix.lower()
        meta = {"source": str(path)}

        try:
            if suffix in _BINARY_LOADERS:
                loaded = _BINARY_LOADERS[suffix](str(path)).load()
                for doc in loaded:
                    doc.metadata.setdefault("source", str(path))
                docs.extend(loaded)
            elif suffix in _TEXT_EXTENSIONS:
                content = _read_text(path)
                docs.append(Document(page_content=content, metadata=meta))
        except Exception as e:
            print(f"[loader] 건너뜀 {path.name}: {e}")

    return docs
