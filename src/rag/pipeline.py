import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from .loader import load_documents

load_dotenv()

_PROMPT = ChatPromptTemplate.from_template(
    """다음 문서들을 참고해서 질문에 답해줘.
모르는 내용은 모른다고 솔직하게 말해.

[참고 문서]
{context}

[질문]
{question}"""
)


def _format_docs(docs) -> str:
    return "\n\n---\n\n".join(
        f"출처: {d.metadata.get('source', '알 수 없음')}\n{d.page_content}" for d in docs
    )


class RAGPipeline:
    def __init__(self):
        self.embedding_model = os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        )
        self.chroma_dir = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma")
        self.llm_model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self.chunk_size = int(os.getenv("CHUNK_SIZE", 1000))
        self.chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 200))
        self.top_k = int(os.getenv("TOP_K", 5))

        self._embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)
        self._vectorstore: Chroma | None = None
        self._chain = None

    def _get_vectorstore(self) -> Chroma:
        if self._vectorstore is None:
            Path(self.chroma_dir).mkdir(parents=True, exist_ok=True)
            self._vectorstore = Chroma(
                persist_directory=self.chroma_dir,
                embedding_function=self._embeddings,
            )
        return self._vectorstore

    def index(self, file_paths: list[Path]) -> int:
        """파일들을 청킹 후 벡터 DB에 색인. 추가된 청크 수 반환."""
        docs = load_documents(file_paths)
        if not docs:
            return 0

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        chunks = splitter.split_documents(docs)
        for c in chunks:
            if isinstance(c.page_content, str):
                c.page_content = (
                    c.page_content
                    .encode("utf-8", errors="replace")
                    .decode("utf-8")
                    .replace("\x00", "")
                )
        chunks = [c for c in chunks if isinstance(c.page_content, str) and c.page_content.strip()]

        if not chunks:
            return 0

        vs = self._get_vectorstore()
        vs.add_documents(chunks)
        return len(chunks)

    def _build_chain(self):
        llm = ChatGroq(model=self.llm_model)
        retriever = self._get_vectorstore().as_retriever(
            search_kwargs={"k": self.top_k}
        )
        self._chain = (
            {"context": retriever | _format_docs, "question": RunnablePassthrough()}
            | _PROMPT
            | llm
            | StrOutputParser()
        )

    def query(self, question: str) -> str:
        """질문에 대해 RAG로 답변 생성."""
        if self._chain is None:
            self._build_chain()
        return self._chain.invoke(question)

    def query_stream(self, question: str):
        """스트리밍으로 답변 생성 (generator)."""
        if self._chain is None:
            self._build_chain()
        yield from self._chain.stream(question)
