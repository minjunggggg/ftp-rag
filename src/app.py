"""
FTP RAG — Streamlit 웹 인터페이스

실행:
  streamlit run src/app.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from dotenv import load_dotenv

from src.ftp.client import FTPClient
from src.rag.pipeline import RAGPipeline

load_dotenv()

st.set_page_config(page_title="FTP RAG", page_icon="📂", layout="wide")


@st.cache_resource
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


def run_sync(pipeline: RAGPipeline) -> None:
    ftp_root = os.getenv("FTP_ROOT_DIR", "/")
    local_dir = os.getenv("FTP_DOWNLOAD_DIR", "./data/ftp")

    with st.status("FTP 동기화 중...", expanded=True) as status:
        st.write(f"FTP 연결 → {os.getenv('FTP_HOST', '(FTP_HOST 미설정)')}")
        try:
            with FTPClient() as ftp:
                st.write(f"파일 스캔: {ftp_root}")
                downloaded = ftp.sync(ftp_root, local_dir)

            st.write(f"다운로드 완료: {len(downloaded)}개 파일")
            st.write("벡터 DB 색인 중...")
            n = pipeline.index(downloaded)
            status.update(label=f"동기화 완료 — {len(downloaded)}개 파일, {n}개 청크", state="complete")
            st.session_state.sync_done = True
        except Exception as e:
            import traceback
            status.update(label=f"오류 발생: {e}", state="error")
            st.error(str(e))
            st.code(traceback.format_exc())


def main() -> None:
    pipeline = get_pipeline()

    # --- 사이드바 ---
    with st.sidebar:
        st.title("📂 FTP RAG")
        st.divider()

        st.subheader("FTP 동기화")
        host = os.getenv("FTP_HOST", "")
        st.caption(f"호스트: `{host}`" if host else "⚠️ FTP_HOST 미설정")

        if st.button("동기화 실행", type="primary", use_container_width=True):
            run_sync(pipeline)

        if st.session_state.get("sync_done"):
            st.success("마지막 동기화 완료")

        st.divider()
        st.subheader("설정")
        st.caption(f"임베딩 모델: `{pipeline.embedding_model}`")
        st.caption(f"LLM: `{pipeline.llm_model}`")
        st.caption(f"청크 크기: `{pipeline.chunk_size}` / 겹침: `{pipeline.chunk_overlap}`")
        st.caption(f"검색 Top-K: `{pipeline.top_k}`")

        st.divider()
        if st.button("대화 초기화", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # --- 메인 채팅 영역 ---
    st.title("문서 질의")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("질문을 입력하세요..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            placeholder = st.empty()
            answer = ""
            try:
                for chunk in pipeline.query_stream(question):
                    answer += chunk
                    placeholder.markdown(answer + "▌")
                placeholder.markdown(answer)
            except Exception as e:
                answer = f"오류가 발생했습니다: {e}"
                placeholder.error(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
