from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .exceptions import ReferenceClassifierError
from .policy import MAX_THEME_COUNT

THEME_PACKAGE_SCHEMA_VERSION = "album-theme-v1"
SUPPORTED_REFERENCE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class ThemePackageError(ReferenceClassifierError):
    """Raised when an .album-theme.zip package is invalid."""


@dataclass(frozen=True)
class ThemeDefinition:
    theme_id: str
    name: str
    direction_prompt: str
    reference_image: bytes
    reference_name: str
    reference_path: str
    reference_type: str
    reference_size: int
    reference_last_modified: int

    def as_engine_input(self) -> dict[str, Any]:
        return {
            "theme_id": self.theme_id,
            "theme_name": self.name,
            "direction_prompt": self.direction_prompt,
            "reference_image": self.reference_image,
            "reference_name": self.reference_name,
        }


@dataclass(frozen=True)
class ThemePackage:
    path: Path
    signature: str
    schema_version: str
    app: str
    saved_at: str
    manifest: dict[str, Any]
    themes: tuple[ThemeDefinition, ...]

    @property
    def theme_count(self) -> int:
        return len(self.themes)

    def summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "signature": self.signature,
            "schema_version": self.schema_version,
            "app": self.app,
            "saved_at": self.saved_at,
            "theme_count": self.theme_count,
            "themes": [
                {
                    "theme_id": theme.theme_id,
                    "name": theme.name,
                    "direction_prompt": theme.direction_prompt,
                    "reference_name": theme.reference_name,
                    "reference_path": theme.reference_path,
                    "reference_size": theme.reference_size,
                    "reference_type": theme.reference_type,
                }
                for theme in self.themes
            ],
        }


def _safe_reference_path(value: Any, *, theme_name: str) -> str:
    raw = str(value or "").strip().replace("\\", "/")
    if not raw:
        raise ThemePackageError(f"分类“{theme_name}”缺少参考图路径。")
    pure = PurePosixPath(raw)
    if pure.is_absolute() or ".." in pure.parts or not raw.startswith("references/"):
        raise ThemePackageError(f"分类“{theme_name}”的参考图路径不合法：{raw}")
    if pure.suffix.casefold() not in SUPPORTED_REFERENCE_EXTENSIONS:
        raise ThemePackageError(f"分类“{theme_name}”的参考图格式不支持：{pure.suffix or '无扩展名'}")
    return pure.as_posix()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_theme_package(path_value: str | Path) -> ThemePackage:
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise ThemePackageError(f"主题包不存在：{path}")
    try:
        package_bytes = path.read_bytes()
    except OSError as exc:
        raise ThemePackageError(f"无法读取主题包：{exc}") from exc
    signature = f"theme-{_sha256(package_bytes)[:24]}"

    try:
        archive = zipfile.ZipFile(path, "r")
    except (OSError, zipfile.BadZipFile) as exc:
        raise ThemePackageError("主题包不是有效的 ZIP 文件。") from exc

    with archive:
        names = set(archive.namelist())
        if "theme_config.json" not in names:
            raise ThemePackageError("这不是有效的主题模板：缺少 theme_config.json。")
        try:
            manifest = json.loads(archive.read("theme_config.json").decode("utf-8-sig"))
        except Exception as exc:
            raise ThemePackageError("主题模板里的 theme_config.json 无法解析。") from exc
        if not isinstance(manifest, dict):
            raise ThemePackageError("主题模板配置无法识别。")
        schema_version = str(manifest.get("schema_version") or "").strip()
        if schema_version != THEME_PACKAGE_SCHEMA_VERSION:
            raise ThemePackageError(f"暂不支持这个主题模板版本：{schema_version or '未知版本'}")
        configs = manifest.get("themes")
        if not isinstance(configs, list) or not configs:
            raise ThemePackageError("这个主题模板里没有找到分类。")
        if len(configs) > MAX_THEME_COUNT:
            raise ThemePackageError(f"这个模板有 {len(configs)} 个分类，当前最多支持 {MAX_THEME_COUNT} 个。")

        seen_names: set[str] = set()
        seen_ids: set[str] = set()
        seen_paths: set[str] = set()
        themes: list[ThemeDefinition] = []
        for index, item in enumerate(configs, start=1):
            if not isinstance(item, dict):
                raise ThemePackageError(f"模板中的分类 {index} 格式无效。")
            name = str(item.get("name") or "").strip()
            if not name:
                raise ThemePackageError(f"模板中的分类 {index} 缺少名称。")
            name_key = name.casefold()
            if name_key in seen_names:
                raise ThemePackageError(f"模板里有重复分类名称：“{name}”。")
            seen_names.add(name_key)

            theme_id = str(item.get("theme_id") or f"theme_{index:03d}").strip()
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", theme_id):
                raise ThemePackageError(f"分类“{name}”的 theme_id 不合法：{theme_id}")
            if theme_id in seen_ids:
                raise ThemePackageError(f"模板里有重复 theme_id：{theme_id}")
            seen_ids.add(theme_id)

            reference = item.get("reference")
            if not isinstance(reference, dict):
                raise ThemePackageError(f"分类“{name}”缺少 reference 配置。")
            reference_path = _safe_reference_path(reference.get("path"), theme_name=name)
            if reference_path in seen_paths:
                raise ThemePackageError(f"多个分类引用了同一参考图路径：{reference_path}")
            seen_paths.add(reference_path)
            if reference_path not in names or archive.getinfo(reference_path).is_dir():
                raise ThemePackageError(f"模板不完整：缺少“{name}”的参考图。")
            try:
                image_bytes = archive.read(reference_path)
            except Exception as exc:
                raise ThemePackageError(f"无法读取“{name}”的参考图。") from exc
            if not image_bytes:
                raise ThemePackageError(f"分类“{name}”的参考图为空文件。")

            original_name = str(reference.get("original_name") or PurePosixPath(reference_path).name).strip()
            reference_type = str(reference.get("type") or mimetypes.guess_type(original_name)[0] or "application/octet-stream")
            try:
                last_modified = int(reference.get("last_modified") or 0)
            except Exception:
                last_modified = 0

            themes.append(ThemeDefinition(
                theme_id=theme_id,
                name=name,
                direction_prompt=str(item.get("direction_prompt") or "").strip(),
                reference_image=image_bytes,
                reference_name=original_name,
                reference_path=reference_path,
                reference_type=reference_type,
                reference_size=len(image_bytes),
                reference_last_modified=last_modified,
            ))

    declared_count = manifest.get("theme_count")
    if declared_count is not None:
        try:
            if int(declared_count) != len(themes):
                raise ThemePackageError("主题模板 theme_count 与实际 themes 数量不一致。")
        except (TypeError, ValueError) as exc:
            raise ThemePackageError("主题模板 theme_count 无效。") from exc

    return ThemePackage(
        path=path,
        signature=signature,
        schema_version=schema_version,
        app=str(manifest.get("app") or ""),
        saved_at=str(manifest.get("saved_at") or ""),
        manifest=manifest,
        themes=tuple(themes),
    )


def inspect_theme_package(path_value: str | Path) -> dict[str, Any]:
    return load_theme_package(path_value).summary()
