"""Match uploads to local annotations by exact file content, never by filename."""
from functools import lru_cache
from pathlib import Path
import hashlib
from .data import read_manifest


@lru_cache(maxsize=4096)
def _file_digest(path: str, modified_ns: int, size: int) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matching_cases(image_bytes: bytes, manifest: Path) -> list[dict[str, str]]:
    if not manifest.is_file():
        return []
    digest = hashlib.sha256(image_bytes).hexdigest()
    matches = []
    for row in read_manifest(manifest):
        path = Path(row['image'])
        if not path.is_file() or not Path(row['mask']).is_file():
            continue
        stat = path.stat()
        if stat.st_size != len(image_bytes):
            continue
        if _file_digest(str(path.resolve()), stat.st_mtime_ns, stat.st_size) == digest:
            matches.append(row)
    return matches
