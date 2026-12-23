"""A file at a pinned URL, downloaded once into the `datasets` cache."""

from pathlib import Path

from datasets import DownloadConfig, DownloadManager


class Download:
    @staticmethod
    def path(url: str) -> Path:
        """The cached file; cached by its URL alone, so one that is there needs no network."""
        config = DownloadConfig(use_etag=False, disable_tqdm=True)
        return Path(DownloadManager(download_config=config).download(url))

    @staticmethod
    def get(url: str) -> bytes:
        return Download.path(url).read_bytes()
