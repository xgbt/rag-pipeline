"""OCR 版面还原：文本框几何聚类、视觉行排序与候选表格重建。

本模块与具体 OCR 引擎解耦：输入为 RapidOCR 兼容的 ``txts``/``boxes``，
输出为单页 Markdown（正文行 + 管道表）。表格识别优先模型（RapidTable），
不可用时退化为文本框几何聚类重建。
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Protocol, cast

from rag_pipeline.errors import UnsupportedInputError
from rag_pipeline.parsers.common import normalize_block, render_markdown_table

# 表格候选判定：先按行列几何筛选，避免把偶发并排的正文行误判为表格。
OCR_TABLE_MIN_ROWS = 3
OCR_TABLE_MIN_COLS = 2
OCR_TABLE_MAX_COLS = 20
# 列分组容差与行间最大空隙均以文本行高为基准；表格行距通常明显大于正文行距。
OCR_TABLE_COLUMN_TOLERANCE = 0.75
OCR_TABLE_ROW_GAP_RATIO = 1.5
# 几何重建方式的标识，同时写入 parser_info.metadata 便于排查表格来源。
GEOMETRY_TABLE_MODE = "geometry"

OCRBoxes = Sequence[Sequence[Sequence[float]]]
TableOCRResult = tuple[OCRBoxes, Sequence[str], Sequence[float]]
TableRows = tuple[tuple[str, ...], ...]


class OCRResultLike(Protocol):
    """仅描述版面还原消费的 RapidOCR 输出字段。"""

    txts: Sequence[str] | None
    boxes: Sequence[Sequence[Sequence[float]]] | None


class TableEngineLike(Protocol):
    """RapidTable 推理引擎的最小接口。"""

    def __call__(self, image: bytes, *, ocr_results: Sequence[TableOCRResult]) -> object: ...


TableEngineFactory = Callable[[], TableEngineLike]


class TableRecognizerLike(Protocol):
    """把候选表格区域的文本框还原为行列文本。"""

    name: str

    def __call__(
        self,
        image: bytes,
        items: Sequence[_OCRItem],
    ) -> TableRows | None: ...


TableRecognizerFactory = Callable[[], TableRecognizerLike]


@dataclass(frozen=True, slots=True)
class _OCRItem:
    """单个 OCR 文本框及其几何边界。"""

    text: str
    left: float
    top: float
    right: float
    bottom: float

    @property
    def height(self) -> float:
        return max(1.0, self.bottom - self.top)

    @property
    def center_y(self) -> float:
        return self.top + (self.bottom - self.top) / 2


@dataclass(slots=True)
class _OCRLine:
    """同一视觉行内的 OCR 文本框集合。"""

    items: list[_OCRItem]
    left: float
    top: float
    right: float
    bottom: float

    @classmethod
    def from_item(cls, item: _OCRItem) -> _OCRLine:
        """以单个文本框初始化一行。"""
        return cls(
            items=[item],
            left=item.left,
            top=item.top,
            right=item.right,
            bottom=item.bottom,
        )

    def absorb(self, item: _OCRItem) -> None:
        """把同行文本框并入当前行并扩展外接矩形。"""
        self.items.append(item)
        self.left = min(self.left, item.left)
        self.top = min(self.top, item.top)
        self.right = max(self.right, item.right)
        self.bottom = max(self.bottom, item.bottom)

    @property
    def height(self) -> float:
        return max(1.0, self.bottom - self.top)

    @property
    def center_y(self) -> float:
        return self.top + (self.bottom - self.top) / 2


@dataclass(frozen=True, slots=True)
class _PageLayout:
    """单页 OCR 版面：正文、正文行数、表格数、表格重建方式与退化标记。"""

    text: str
    line_count: int
    table_count: int
    table_modes: tuple[str, ...]
    table_fallback: bool


def _box_bounds(box: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """从四边形顶点计算外接矩形。"""
    xs = [float(point[0]) for point in box]
    ys = [float(point[1]) for point in box]
    return min(xs), min(ys), max(xs), max(ys)


def _extract_items(result: OCRResultLike) -> list[_OCRItem]:
    """把 RapidOCR 结果转换为可排序的文本行项目。"""
    texts = result.txts or ()
    boxes = result.boxes
    if boxes is None or not texts:
        return []

    items: list[_OCRItem] = []
    for text, box in zip(texts, boxes, strict=True):
        normalized = normalize_block(text).replace("\n", " ")
        if not normalized:
            continue
        left, top, right, bottom = _box_bounds(box)
        items.append(_OCRItem(text=normalized, left=left, top=top, right=right, bottom=bottom))
    return items


def _is_same_line(item: _OCRItem, line: _OCRLine) -> bool:
    """按垂直重叠比例或中心线距离判断文本框是否属于同一视觉行。"""
    overlap = max(0.0, min(item.bottom, line.bottom) - max(item.top, line.top))
    min_height = max(1.0, min(item.height, line.height))
    center_diff = abs(item.center_y - line.center_y)
    return overlap / min_height > 0.5 or center_diff < min_height * 0.35


def _join_line_items(items: list[_OCRItem]) -> str:
    """同一视觉行内按从左到右拼接文本，按间隙决定是否插入空格。"""
    ordered = sorted(items, key=lambda item: item.left)
    parts = [ordered[0].text]
    previous = ordered[0]
    for current in ordered[1:]:
        gap = current.left - previous.right
        if gap > max(1.0, min(previous.height, current.height) * 0.25):
            parts.append(" ")
        parts.append(current.text)
        previous = current
    return "".join(parts)


def _group_lines(items: Sequence[_OCRItem]) -> list[_OCRLine]:
    """把文本框聚成视觉行，并按从上到下、从左到右排序。"""
    lines: list[_OCRLine] = []
    for item in sorted(items, key=lambda current: (current.center_y, current.left)):
        matched_line = next((line for line in lines if _is_same_line(item, line)), None)
        if matched_line is None:
            lines.append(_OCRLine.from_item(item))
        else:
            matched_line.absorb(item)
    lines.sort(key=lambda line: (line.top, line.left))
    return lines


def _column_bands(items: Sequence[_OCRItem]) -> list[tuple[float, float]]:
    """按左边界聚类出列区间，并合并高度重叠的相邻列。"""
    bands: list[list[float]] = []
    for item in sorted(items, key=lambda current: (current.left, current.right)):
        tolerance = max(4.0, item.height * OCR_TABLE_COLUMN_TOLERANCE)
        for band in bands:
            if abs(item.left - band[0]) <= tolerance:
                band[0] = min(band[0], item.left)
                band[1] = max(band[1], item.right)
                break
        else:
            bands.append([item.left, item.right])

    merged: list[list[float]] = []
    for left, right in sorted(bands):
        if merged:
            previous_left, previous_right = merged[-1]
            overlap = min(previous_right, right) - max(previous_left, left)
            narrower = max(1.0, min(previous_right - previous_left, right - left))
            if overlap / narrower > 0.5:
                merged[-1][1] = max(previous_right, right)
                continue
        merged.append([left, right])
    return [(left, right) for left, right in merged]


def _band_index(item: _OCRItem, bands: Sequence[tuple[float, float]]) -> int:
    """按水平重叠面积把文本框归入列区间，无重叠时按中心距离取最近列。"""
    best_index = 0
    best_overlap = 0.0
    for index, (left, right) in enumerate(bands):
        overlap = min(item.right, right) - max(item.left, left)
        if overlap > best_overlap:
            best_index = index
            best_overlap = overlap
    if best_overlap > 0:
        return best_index
    center = (item.left + item.right) / 2
    return min(
        range(len(bands)),
        key=lambda index: abs((bands[index][0] + bands[index][1]) / 2 - center),
    )


def _grid_rows(
    lines: Sequence[_OCRLine],
    bands: Sequence[tuple[float, float]],
) -> tuple[tuple[str, ...], ...]:
    """按行与列区间把文本框填进表格网格。"""
    rows: list[tuple[str, ...]] = []
    for line in lines:
        cells: list[list[str]] = [[] for _ in bands]
        for item in sorted(line.items, key=lambda current: current.left):
            cells[_band_index(item, bands)].append(item.text)
        rows.append(tuple(" ".join(cell) for cell in cells))
    return tuple(rows)


def _is_table_run(lines: Sequence[_OCRLine]) -> bool:
    """要求行数、列数达标且每列至少被两行复用，避免把正文误判为表格。"""
    if len(lines) < OCR_TABLE_MIN_ROWS:
        return False
    bands = _column_bands([item for line in lines for item in line.items])
    if not OCR_TABLE_MIN_COLS <= len(bands) <= OCR_TABLE_MAX_COLS:
        return False
    usage = [0] * len(bands)
    for line in lines:
        for index in {_band_index(item, bands) for item in line.items}:
            usage[index] += 1
    return min(usage) >= 2


def _table_runs(lines: Sequence[_OCRLine]) -> list[tuple[int, int]]:
    """找出连续且列布局稳定的多列文本行区间，作为表格候选。"""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, line in enumerate(lines):
        if len(line.items) < OCR_TABLE_MIN_COLS:
            if start is not None:
                runs.append((start, index))
                start = None
            continue
        if start is None:
            start = index
            continue
        previous = lines[index - 1]
        if line.top - previous.bottom > max(previous.height, line.height) * OCR_TABLE_ROW_GAP_RATIO:
            runs.append((start, index))
            start = index
    if start is not None:
        runs.append((start, len(lines)))
    return [run for run in runs if _is_table_run(lines[run[0] : run[1]])]


class GeometryTableRecognizer:
    """基于文本框几何行列聚类重建管道表，作为模型不可用时的退化路径。"""

    name = GEOMETRY_TABLE_MODE

    def __call__(self, image: bytes, items: Sequence[_OCRItem]) -> TableRows | None:
        del image  # 几何重建不需要页面图像
        lines = _group_lines(items)
        bands = _column_bands(items)
        if len(lines) < OCR_TABLE_MIN_ROWS:
            return None
        if not OCR_TABLE_MIN_COLS <= len(bands) <= OCR_TABLE_MAX_COLS:
            return None
        return _grid_rows(lines, bands)


class _TableHTMLParser(HTMLParser):
    """把 RapidTable 输出的 HTML 表格转换成行列文本。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag == "tr":
            self._row = []
        elif tag in {"td", "th"}:
            self._cell = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self._cell is not None and self._row is not None:
            self._row.append(normalize_block("".join(self._cell)).replace("\n", " "))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def _rows_from_html(html: str) -> TableRows:
    """解析 RapidTable 的 HTML 输出，空结果由调用方触发退化。"""
    parser = _TableHTMLParser()
    parser.feed(html)
    return tuple(tuple(row) for row in parser.rows)


def _first_html(result: object) -> str:
    """从 RapidTable 返回值中取出 HTML 文本，兼容不同版本的字段差异。"""
    for attribute in ("pred_htmls", "pred_html"):
        value = getattr(result, attribute, None)
        if isinstance(value, (list, tuple)):
            value = next(
                (item for item in value if isinstance(item, str) and item.strip()),
                "",
            )
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _png_to_array(image: bytes) -> object:
    """把页面 PNG 字节解码为 RapidTable 可接受的图像数组。"""
    try:
        numpy = importlib.import_module("numpy")
        cv2 = importlib.import_module("cv2")
    except ImportError as exc:
        raise UnsupportedInputError(
            "表格结构还原需要 numpy 与 opencv（随 ocr 可选依赖安装）",
            details={"install": "uv sync --extra ocr"},
        ) from exc
    buffer = numpy.frombuffer(image, dtype=numpy.uint8)
    array = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if array is None:
        raise UnsupportedInputError("无法解码页面图像，表格结构还原已跳过")
    return array


class _RapidTableEngine:
    """RapidTable 推理适配器：创建时才导入模型，避免阻塞普通 OCR 路径。"""

    def __init__(self) -> None:
        try:
            module = importlib.import_module("rapid_table")
        except ImportError as exc:
            raise UnsupportedInputError(
                "需要安装 rapid-table 可选依赖才能还原扫描件表格结构",
                details={"install": "uv sync --extra ocr-table"},
            ) from exc
        table_class = getattr(module, "RapidTable", None)
        if not callable(table_class):
            raise UnsupportedInputError(
                "rapid-table 安装不完整：缺少 RapidTable 类",
                details={"module": "rapid_table"},
            )
        input_class = getattr(module, "RapidTableInput", None)
        self._engine = table_class(input_class()) if callable(input_class) else table_class()

    def __call__(self, image: bytes, *, ocr_results: Sequence[TableOCRResult]) -> object:
        engine = cast(Callable[..., object], self._engine)
        return engine(_png_to_array(image), ocr_results=ocr_results)


class RapidTableRecognizer:
    """优先使用 RapidTable 模型还原候选表格区域的行列结构。"""

    name = "rapid_table"

    def __init__(self, *, engine_factory: TableEngineFactory | None = None) -> None:
        self._engine_factory = engine_factory or _RapidTableEngine
        self._engine: TableEngineLike | None = None

    def __call__(self, image: bytes, items: Sequence[_OCRItem]) -> TableRows | None:
        engine = self._engine
        if engine is None:
            engine = self._engine_factory()
            self._engine = engine
        boxes = [
            (
                (item.left, item.top),
                (item.right, item.top),
                (item.right, item.bottom),
                (item.left, item.bottom),
            )
            for item in items
        ]
        texts = [item.text for item in items]
        result = engine(image, ocr_results=[(boxes, texts, [1.0] * len(items))])
        rows = _rows_from_html(_first_html(result))
        if len(rows) < OCR_TABLE_MIN_ROWS:
            return None
        return rows


_GEOMETRY_RECOGNIZER = GeometryTableRecognizer()


def _layout_ocr_page(
    result: OCRResultLike,
    *,
    image: bytes,
    recognizer: TableRecognizerLike,
) -> _PageLayout:
    """按视觉行还原 Markdown，并把候选表格区域重建为管道表。"""
    items = _extract_items(result)
    if not items:
        return _PageLayout(
            text="",
            line_count=0,
            table_count=0,
            table_modes=(),
            table_fallback=False,
        )

    lines = _group_lines(items)
    tables: dict[int, tuple[int, str]] = {}
    modes: list[str] = []
    table_fallback = False
    for start, end in _table_runs(lines):
        run_items = [item for line in lines[start:end] for item in line.items]
        try:
            rows = recognizer(image, run_items)
        except Exception:
            rows = None
        mode = recognizer.name
        if not rows:
            rows = _GEOMETRY_RECOGNIZER(image, run_items)
            mode = GEOMETRY_TABLE_MODE
            if rows and recognizer.name != GEOMETRY_TABLE_MODE:
                table_fallback = True
        markdown = render_markdown_table(rows) if rows else ""
        if not markdown:
            # 无法重建表格时保留原始文本行，避免静默丢内容。
            continue
        tables[start] = (end, markdown)
        if mode not in modes:
            modes.append(mode)

    parts: list[str] = []
    line_count = 0
    previous: _OCRLine | None = None
    index = 0
    while index < len(lines):
        table = tables.get(index)
        if table is not None:
            end, markdown = table
            if parts:
                parts.append("")
            parts.append(markdown)
            previous = None
            index = end
            continue

        line = lines[index]
        if previous is None:
            if parts:
                parts.append("")
        elif line.top - previous.bottom > max(previous.height, line.height) * 0.8:
            parts.append("")
        parts.append(_join_line_items(line.items))
        line_count += 1
        previous = line
        index += 1

    return _PageLayout(
        text="\n".join(parts).strip(),
        line_count=line_count,
        table_count=len(tables),
        table_modes=tuple(modes),
        table_fallback=table_fallback,
    )
