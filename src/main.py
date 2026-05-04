"""
FTP RAG — 메인 진입점

사용법:
  python -m src.main sync        # FTP 파일 동기화 + 색인
  python -m src.main query       # 대화형 질의 모드
  python -m src.main sync-query  # 동기화 후 바로 질의 모드
"""

import os
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.prompt import Prompt

from .ftp.client import FTPClient
from .rag.pipeline import RAGPipeline

load_dotenv()
console = Console()


def cmd_sync(pipeline: RAGPipeline) -> None:
    ftp_root = os.getenv("FTP_ROOT_DIR", "/")
    local_dir = os.getenv("FTP_DOWNLOAD_DIR", "./data/ftp")

    console.print(f"[bold cyan]FTP 연결[/] → {os.environ.get('FTP_HOST')}")
    with FTPClient() as ftp:
        console.print(f"[bold cyan]파일 스캔[/] {ftp_root} ...")
        downloaded = ftp.sync(ftp_root, local_dir)

    console.print(f"[green]다운로드 완료:[/] {len(downloaded)}개 파일")

    console.print("[bold cyan]벡터 DB 색인 중...[/]")
    n = pipeline.index(downloaded)
    console.print(f"[green]색인 완료:[/] {n}개 청크")


def cmd_query(pipeline: RAGPipeline) -> None:
    console.print("[bold]질의 모드 시작[/] (종료: [yellow]exit[/] 또는 [yellow]quit[/])\n")
    while True:
        question = Prompt.ask("[bold cyan]질문[/]")
        if question.strip().lower() in {"exit", "quit", ""}:
            break

        console.print("[bold]답변:[/] ", end="")
        for chunk in pipeline.query_stream(question):
            console.print(chunk, end="", highlight=False)
        console.print()


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "query"
    pipeline = RAGPipeline()

    if command == "sync":
        cmd_sync(pipeline)
    elif command == "query":
        cmd_query(pipeline)
    elif command == "sync-query":
        cmd_sync(pipeline)
        console.rule()
        cmd_query(pipeline)
    else:
        console.print(f"[red]알 수 없는 명령:[/] {command}")
        console.print("사용 가능한 명령: sync | query | sync-query")
        sys.exit(1)


if __name__ == "__main__":
    main()
