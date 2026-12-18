"""A GitHub repo at a pinned commit, where the small eval sets are published."""

import io
import json
import tarfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor


class GitHub:
    def __init__(self, repo: str, ref: str) -> None:
        self.repo = repo
        self.ref = ref  # a commit sha, so a set cannot change under a reported number

    def raw(self, path: str) -> bytes:
        path = urllib.parse.quote(path)
        return self.get(f"https://raw.githubusercontent.com/{self.repo}/{self.ref}/{path}")

    def media(self, path: str) -> bytes:
        """A Git LFS file; `raw` returns only its pointer."""
        return self.get(f"https://media.githubusercontent.com/media/{self.repo}/{self.ref}/{path}")

    def paths(self) -> list[str]:
        """Every file of the repo, for one too large for `tarball`."""
        url = f"https://api.github.com/repos/{self.repo}/git/trees/{self.ref}?recursive=1"
        tree = json.loads(self.get(url))
        if tree["truncated"]:
            raise ValueError(f"{self.repo}: the file listing is truncated")
        return [entry["path"] for entry in tree["tree"] if entry["type"] == "blob"]

    def raws(self, paths: list[str]) -> list[bytes]:
        """`raw` of many files, in order."""
        with ThreadPoolExecutor(max_workers=16) as pool:
            return list(pool.map(self.raw, paths))

    def tarball(self) -> dict[str, bytes]:
        """Every file of the repo by its path, read in memory, never extracted."""
        data = self.get(f"https://codeload.github.com/{self.repo}/tar.gz/{self.ref}")
        files = {}
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for member in tar:
                content = tar.extractfile(member) if member.isfile() else None
                if content is not None:
                    files[member.name.split("/", 1)[1]] = content.read()
        return files

    @staticmethod
    def get(url: str) -> bytes:
        with urllib.request.urlopen(url) as resp:
            return resp.read()
