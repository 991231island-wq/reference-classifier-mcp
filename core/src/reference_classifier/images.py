from __future__ import annotations

import base64
import io
import mimetypes
from pathlib import Path
from typing import BinaryIO, Any

from PIL import Image, ImageDraw, ImageOps

from .batching import MAX_BATCH_SIZE, contact_sheet_grid
from .exceptions import ImageInputError

ImageSource = str | Path | bytes | bytearray | BinaryIO


def _read_source(source: ImageSource) -> tuple[bytes, str, int]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ImageInputError(f"图片不存在：{path}")
        data = path.read_bytes()
        try:
            modified_ms = int(path.stat().st_mtime * 1000)
        except OSError:
            modified_ms = 0
        return data, path.name, modified_ms
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), "image", 0
    if hasattr(source, "read"):
        try:
            data = source.read()
        except Exception as exc:
            raise ImageInputError(f"读取图片失败：{exc}") from exc
        if not isinstance(data, (bytes, bytearray)):
            raise ImageInputError("文件对象 read() 必须返回 bytes。")
        name = Path(str(getattr(source, "name", "image"))).name
        return bytes(data), name, 0
    raise ImageInputError(f"不支持的图片输入类型：{type(source).__name__}")


def reference_metadata(source: ImageSource, *, name: str | None = None) -> dict:
    data, detected_name, modified_ms = _read_source(source)
    filename = str(name or detected_name or "image")
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return {
        "name": filename,
        "size": len(data),
        "type": mime,
        "last_modified": modified_ms,
    }


def _open_rgb(source: ImageSource) -> tuple[Image.Image, str, int, bytes]:
    data, name, modified_ms = _read_source(source)
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image)
        image.load()
    except Exception as exc:
        raise ImageInputError(f"无法解析图片 {name}：{exc}") from exc
    if image.mode in ("RGBA", "LA"):
        background = Image.new("RGB", image.size, "white")
        alpha = image.getchannel("A") if "A" in image.getbands() else None
        background.paste(image.convert("RGBA"), mask=alpha)
        image = background
    elif image.mode != "RGB":
        image = image.convert("RGB")
    return image, name, modified_ms, data


def image_to_data_url(
    source: ImageSource,
    *,
    max_side: int = 1800,
    jpeg_quality: int = 92,
) -> str:
    """Encode a complete image for vision input without cropping.

    The aspect ratio is preserved. Images larger than max_side are scaled down;
    smaller images are not enlarged.
    """
    image, _, _, _ = _open_rgb(source)
    if max_side > 0 and max(image.size) > max_side:
        scale = max_side / max(image.size)
        new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=int(jpeg_quality), optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def make_contact_sheet(
    sources: list[ImageSource],
    *,
    cell_width: int = 720,
    cell_height: int = 720,
    gap: int = 18,
    label_height: int = 46,
    jpeg_quality: int = 90,
) -> str:
    """Create a numbered 1~8 image Contact Sheet used by the scorer.

    Grid layout adapts to batch size. The complete content of every source image
    is preserved with ImageOps.contain; only the temporary sheet presentation is
    resized.
    """
    if not 1 <= len(sources) <= MAX_BATCH_SIZE:
        raise ImageInputError(f"Contact Sheet 必须包含 1~{MAX_BATCH_SIZE} 张图片。")
    cols, rows = contact_sheet_grid(len(sources))
    canvas_w = cols * cell_width + (cols + 1) * gap
    canvas_h = rows * (cell_height + label_height) + (rows + 1) * gap
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    for idx, source in enumerate(sources):
        row, col = divmod(idx, cols)
        x = gap + col * (cell_width + gap)
        y = gap + row * (cell_height + label_height + gap)
        draw.rectangle((x, y, x + cell_width, y + label_height - 1), fill=(25, 25, 30))
        draw.text((x + 16, y + 12), str(idx + 1), fill="white", stroke_width=1, stroke_fill="black")
        image, _, _, _ = _open_rgb(source)
        fitted = ImageOps.contain(image, (cell_width, cell_height), method=Image.Resampling.LANCZOS)
        px = x + (cell_width - fitted.width) // 2
        py = y + label_height + (cell_height - fitted.height) // 2
        canvas.paste(fitted, (px, py))
        draw.rectangle((x, y + label_height, x + cell_width - 1, y + label_height + cell_height - 1), outline=(210, 210, 215), width=2)

    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=int(jpeg_quality), optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
