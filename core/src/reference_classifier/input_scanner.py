from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .exceptions import ImageInputError

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class ImageItem:
    index: int
    path: Path
    relative_path: str
    name: str
    size: int
    mtime_ns: int

    def as_dict(self) -> dict:
        row = asdict(self)
        row["path"] = str(self.path)
        return row


def _is_supported(path: Path) -> bool:
    return path.is_file() and path.suffix.casefold() in SUPPORTED_IMAGE_EXTENSIONS


def scan_images(path_value: str | Path, *, recursive: bool = True) -> list[ImageItem]:
    root = Path(path_value).expanduser().resolve()
    if not root.exists():
        raise ImageInputError(f"输入路径不存在：{root}")

    if root.is_file():
        if not _is_supported(root):
            raise ImageInputError(f"不支持的图片格式：{root.suffix or '无扩展名'}")
        paths = [root]
        base = root.parent
    else:
        iterator: Iterable[Path] = root.rglob("*") if recursive else root.glob("*")
        paths = [path for path in iterator if _is_supported(path)]
        base = root

    paths.sort(key=lambda path: path.relative_to(base).as_posix().casefold())
    if not paths:
        raise ImageInputError("输入路径里没有找到支持的图片（jpg/jpeg/png/webp）。")

    items: list[ImageItem] = []
    for index, path in enumerate(paths, start=1):
        stat = path.stat()
        items.append(ImageItem(
            index=index,
            path=path,
            relative_path=path.relative_to(base).as_posix(),
            name=path.name,
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
        ))
    return items


def input_signature(items: list[ImageItem]) -> str:
    payload = [
        {
            "relative_path": item.relative_path,
            "size": item.size,
            "mtime_ns": item.mtime_ns,
        }
        for item in items
    ]
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "input-" + hashlib.sha256(raw).hexdigest()[:24]
