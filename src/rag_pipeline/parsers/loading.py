"""把本地文件读取为统一的 Doc 输入契约。"""

from __future__ import annotations

from pathlib import Path

from rag_pipeline.errors import ParseFailedError
from rag_pipeline.parsers.common import DOCX_MEDIA_TYPE, source_suffix
from rag_pipeline.schema import Doc

_SUFFIX_MEDIA_TYPES = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".pdf": "application/pdf",
    ".docx": DOCX_MEDIA_TYPE,
}


def media_type_for_source(source_uri: str) -> str:
    """根据文件扩展名推断媒体类型，未知类型返回二进制流。"""
    return _SUFFIX_MEDIA_TYPES.get(source_suffix(source_uri), "application/octet-stream")


def load_doc(path: str | Path) -> Doc:
    """读取本地文件并构造成 Doc；读取失败时转换为结构化错误。"""
    file_path = Path(path)
    try:
        raw_content = file_path.read_bytes()
    except OSError as exc:
        raise ParseFailedError(
            "无法读取输入文件",
            details={"path": str(file_path), "error": str(exc)},
        ) from exc

    source_uri = str(file_path)
    return Doc(
        source_uri=source_uri,
        media_type=media_type_for_source(source_uri),
        raw_content=raw_content,
    )
