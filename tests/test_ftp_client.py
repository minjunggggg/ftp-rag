import ftplib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.ftp.client import FTPClient, SUPPORTED_EXTENSIONS


def test_supported_extensions():
    assert ".pdf" in SUPPORTED_EXTENSIONS
    assert ".txt" in SUPPORTED_EXTENSIONS
    assert ".exe" not in SUPPORTED_EXTENSIONS


def test_connect_and_disconnect():
    with patch("ftplib.FTP") as mock_ftp_cls:
        mock_ftp = MagicMock()
        mock_ftp_cls.return_value = mock_ftp

        client = FTPClient(host="ftp.example.com", user="user", password="pass")
        client.connect()

        mock_ftp.connect.assert_called_once_with("ftp.example.com", 21)
        mock_ftp.login.assert_called_once_with("user", "pass")

        client.disconnect()
        mock_ftp.quit.assert_called_once()


def test_list_files_filters_by_extension():
    with patch("ftplib.FTP") as mock_ftp_cls:
        mock_ftp = MagicMock()
        mock_ftp_cls.return_value = mock_ftp

        def fake_retrlines(cmd, callback):
            callback("-rw-r--r-- 1 user group 1234 Jan 01 00:00 report.pdf")
            callback("-rw-r--r-- 1 user group 1234 Jan 01 00:00 script.exe")
            callback("-rw-r--r-- 1 user group 1234 Jan 01 00:00 notes.txt")

        mock_ftp.retrlines.side_effect = fake_retrlines

        client = FTPClient(host="ftp.example.com")
        client._ftp = mock_ftp
        files = client.list_files("/docs", recursive=False)

        assert "/docs/report.pdf" in files
        assert "/docs/notes.txt" in files
        assert "/docs/script.exe" not in files
