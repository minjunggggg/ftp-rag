import ftplib
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

SUPPORTED_EXTENSIONS = {
    ".pdf", ".txt", ".docx", ".md", ".csv",
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".json", ".yaml", ".yml",
    ".html", ".css", ".sql", ".jsp", ".java", ".xml",
}


class FTPClient:
    def __init__(
        self,
        host: Optional[str] = None,
        port: int = 21,
        user: Optional[str] = None,
        password: Optional[str] = None,
    ):
        self.host = host or os.environ["FTP_HOST"]
        self.port = int(os.getenv("FTP_PORT", port))
        self.user = user or os.getenv("FTP_USER", "anonymous")
        self.password = password or os.getenv("FTP_PASSWORD", "")
        self.encoding = os.getenv("FTP_ENCODING", "cp949")
        self._ftp: Optional[ftplib.FTP] = None

    def connect(self) -> None:
        self._ftp = ftplib.FTP(encoding=self.encoding)
        self._ftp.connect(self.host, self.port)
        self._ftp.login(self.user, self.password)

    def disconnect(self) -> None:
        if self._ftp:
            try:
                self._ftp.quit()
            except Exception:
                try:
                    self._ftp.close()
                except Exception:
                    pass
            self._ftp = None

    def _reconnect(self) -> None:
        self.disconnect()
        self.connect()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.disconnect()

    def list_files(self, remote_dir: str = "/", recursive: bool = True) -> list[str]:
        """FTP 디렉토리에서 지원 파일 목록 반환."""
        files: list[str] = []
        self._walk(remote_dir, files, recursive)
        return files

    def _walk(self, path: str, result: list[str], recursive: bool) -> None:
        assert self._ftp
        try:
            entries = []
            self._ftp.retrlines(f"LIST {path}", entries.append)
        except ftplib.error_perm:
            return
        except (ftplib.error_temp, EOFError, OSError):
            # 서버가 연결을 끊은 경우 재연결 후 재시도
            self._reconnect()
            try:
                entries = []
                self._ftp.retrlines(f"LIST {path}", entries.append)
            except Exception:
                return

        for entry in entries:
            parts = entry.split(None, 8)
            if len(parts) < 9:
                continue
            name = parts[8]
            is_dir = entry.startswith("d")
            full_path = f"{path.rstrip('/')}/{name}"

            if is_dir:
                if recursive:
                    self._walk(full_path, result, recursive)
            else:
                ext = Path(name).suffix.lower()
                if ext in SUPPORTED_EXTENSIONS:
                    result.append(full_path)

    def download_file(self, remote_path: str, local_dir: str) -> Path:
        """원격 파일을 로컬에 다운로드하고 경로 반환."""
        assert self._ftp
        local_path = Path(local_dir) / Path(remote_path).name
        local_path.parent.mkdir(parents=True, exist_ok=True)

        with open(local_path, "wb") as f:
            try:
                self._ftp.retrbinary(f"RETR {remote_path}", f.write)
            except (ftplib.error_temp, EOFError, OSError):
                self._reconnect()
                self._ftp.retrbinary(f"RETR {remote_path}", f.write)

        return local_path

    def sync(self, remote_dir: str, local_dir: str) -> list[Path]:
        """FTP에서 신규 파일만 다운로드하고 전체 파일 경로 목록 반환."""
        remote_files = self.list_files(remote_dir)
        all_files: list[Path] = []
        for remote_path in remote_files:
            local_path = Path(local_dir) / Path(remote_path).name
            if not local_path.exists():
                local_path = self.download_file(remote_path, local_dir)
            all_files.append(local_path)
        return all_files
