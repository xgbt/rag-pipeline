"""M1 离线测试使用的二进制夹具生成器。"""

from __future__ import annotations

from io import BytesIO

import pymupdf
from docx import Document

_BODY_LINES = [
    "Regular physical activity improves cardiovascular health and muscular strength.",
    "Aim for at least one hundred fifty minutes of moderate activity each week.",
    "Strength training should cover the major muscle groups at least twice a week.",
    "Warm up before exercise and cool down gradually after each session.",
] * 4

_BODY_TEXT = "\n".join(_BODY_LINES)


def make_small_png() -> bytes:
    """生成一张小尺寸 PNG，供扫描 PDF 与 DOCX 内嵌图片测试使用。"""
    document = pymupdf.open()
    page = document.new_page(width=64, height=64)
    page.draw_rect(page.rect, color=(0, 0, 0), fill=(0.92, 0.92, 0.92))
    page.insert_text((8, 36), "scan", fontsize=12)
    png_bytes = page.get_pixmap().tobytes("png")
    document.close()
    return png_bytes


def make_simple_text_pdf(page_count: int = 2) -> bytes:
    """生成文本层充足的简单 PDF。"""
    document = pymupdf.open()
    for index in range(page_count):
        page = document.new_page(width=595, height=842)
        page.insert_text((50, 60), f"Training Guide Page {index + 1}", fontsize=16)
        page.insert_textbox(
            pymupdf.Rect(50, 90, 545, 780),
            _BODY_TEXT,
            fontsize=12,
        )
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def make_scanned_pdf() -> bytes:
    """生成整页图片且没有文本层的扫描 PDF。"""
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=make_small_png())
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def make_blank_cover_pdf() -> bytes:
    """生成前两页空白、后三页有正文的 PDF，用于验证向后采样。"""
    document = pymupdf.open()
    document.new_page(width=595, height=842)
    document.new_page(width=595, height=842)
    for index in range(3):
        page = document.new_page(width=595, height=842)
        page.insert_text((50, 60), f"Content Page {index + 1}", fontsize=16)
        page.insert_textbox(
            pymupdf.Rect(50, 90, 545, 780),
            _BODY_TEXT,
            fontsize=12,
        )
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _draw_grid(
    page: pymupdf.Page,
    *,
    top: float,
    rows: int,
    cols: int,
    x0: float = 40.0,
    x1: float = 555.0,
    row_height: float = 40.0,
) -> None:
    width = (x1 - x0) / cols
    for row_index in range(rows):
        for col_index in range(cols):
            rect = pymupdf.Rect(
                x0 + col_index * width,
                top + row_index * row_height,
                x0 + (col_index + 1) * width,
                top + (row_index + 1) * row_height,
            )
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text(
                (rect.x0 + 3, rect.y0 + 14),
                f"R{row_index + 1}C{col_index + 1}",
                fontsize=8,
            )


def make_complex_table_pdf() -> bytes:
    """生成包含大表格且跨页延续的 PDF。"""
    document = pymupdf.open()
    first_page = document.new_page(width=595, height=842)
    first_page.insert_text((40, 60), "Complex table fixture", fontsize=16)
    _draw_grid(first_page, top=200, rows=14, cols=8)

    second_page = document.new_page(width=595, height=842)
    _draw_grid(second_page, top=40, rows=10, cols=8)
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def make_simple_docx() -> bytes:
    """生成包含标题、段落与普通表格的简单 DOCX。"""
    document = Document()
    document.add_heading("训练入门", level=1)
    document.add_heading("深蹲", level=2)
    document.add_paragraph("保持膝盖与脚尖方向一致。")
    document.add_paragraph("每组完成 8 到 12 次，共 3 组。")

    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "动作"
    table.cell(0, 1).text = "组数"
    table.cell(1, 0).text = "深蹲"
    table.cell(1, 1).text = "3"

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_complex_merged_docx() -> bytes:
    """生成包含合并单元格的复杂 DOCX。"""
    document = Document()
    document.add_heading("复杂版式", level=1)
    document.add_paragraph("表格含合并单元格，用于验证版式告警。")

    table = document.add_table(rows=3, cols=3)
    table.cell(0, 0).merge(table.cell(0, 1))
    table.cell(0, 0).text = "合并表头"
    table.cell(0, 2).text = "说明"
    table.cell(1, 0).text = "项目 A"
    table.cell(1, 1).text = "10"
    table.cell(1, 2).text = "备注"
    table.cell(2, 0).text = "项目 B"
    table.cell(2, 1).text = "20"
    table.cell(2, 2).text = "备注"

    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_inline_image_docx() -> bytes:
    """生成正文内嵌图片的 DOCX。"""
    document = Document()
    document.add_paragraph("正文包含一张示意图。")
    document.add_picture(BytesIO(make_small_png()))
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()
