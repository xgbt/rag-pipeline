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


def make_two_column_pdf() -> bytes:
    """生成带标题、双栏正文与页脚的 PDF，用于验证跨栏阅读顺序。"""
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((50, 60), "Two column reading order fixture", fontsize=16)
    left_lines = [
        "LEFT ONE aerobic exercise keeps the heart healthy.",
        "LEFT TWO brisk walking is easy to start.",
        "LEFT THREE cycling builds leg endurance.",
        "LEFT FOUR swimming reduces joint load.",
        "LEFT FIVE rest between hard sessions.",
    ]
    right_lines = [
        "RIGHT ONE strength training builds muscle.",
        "RIGHT TWO squats improve lower body power.",
        "RIGHT THREE rows support posture.",
        "RIGHT FOUR presses develop upper body strength.",
        "RIGHT FIVE progress gradually each week.",
    ]
    for index, line in enumerate(left_lines):
        page.insert_text((50, 100 + index * 20), line, fontsize=10)
    for index, line in enumerate(right_lines):
        page.insert_text((315, 100 + index * 20), line, fontsize=10)
    page.insert_text((50, 260), "Footer after both columns.", fontsize=10)
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def make_two_column_section_pdf() -> bytes:
    """生成两栏各有章节标题和正文的 PDF，用于验证栏内阅读顺序。"""
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((50, 55), "Two column section fixture", fontsize=15)
    page.insert_text((50, 100), "LEFT SECTION", fontsize=12.5)
    left_lines = [
        "Left body one explains aerobic exercise.",
        "Left body two describes steady pacing.",
        "Left body three reminds readers to warm up.",
        "Left body four suggests a short cool down.",
        "Left body five records the total time.",
    ]
    right_lines = [
        "Right body one explains strength training.",
        "Right body two describes controlled squats.",
        "Right body three reminds readers to rest.",
        "Right body four suggests recording reps.",
        "Right body five keeps technique stable.",
    ]
    for index, line in enumerate(left_lines):
        page.insert_text((50, 125 + index * 18), line, fontsize=10.5)
    page.insert_text((315, 100), "RIGHT SECTION", fontsize=12.5)
    for index, line in enumerate(right_lines):
        page.insert_text((315, 125 + index * 18), line, fontsize=10.5)
    page.insert_text((50, 270), "Footer after both columns.", fontsize=10.5)
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def make_heading_section_pdf() -> bytes:
    """生成带大字号章节标题与正文段落的 PDF，用于验证标题识别。"""
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((50, 60), "PDF Heading Fixture", fontsize=16)
    page.insert_text((50, 100), "Warm Up Section", fontsize=13)
    page.insert_textbox(
        pymupdf.Rect(50, 120, 545, 220),
        "Start with five minutes of easy movement to raise the heart rate.\n"
        "Move the ankles, knees, hips and shoulders through a comfortable range.\n"
        "Keep the breathing steady and avoid holding the breath during the warm up.\n"
        "Finish with two relaxed practice repetitions of the main movement.\n"
        "Only begin the main session when the joints feel ready and the technique is stable.\n"
        "Stop and reassess if any movement causes sharp pain or dizziness.",
        fontsize=10.5,
    )
    page.insert_text((50, 260), "Strength Section", fontsize=13)
    page.insert_textbox(
        pymupdf.Rect(50, 280, 545, 380),
        "Complete two controlled sets of squats with a comfortable range of motion.\n"
        "Rest between sets and keep the technique stable before adding more load.\n"
        "Record the repetitions and note any pain or unusual fatigue after the session.\n"
        "Progress by changing only one variable at a time, such as reps or weight.\n"
        "Use a spotter or stable support when the exercise requires extra balance.\n"
        "End the session with easy walking and gentle stretching for recovery.",
        fontsize=10.5,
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


def _draw_labelled_table(
    page: pymupdf.Page,
    *,
    top: float,
    cells: list[list[str]],
    x0: float = 60.0,
    x1: float = 400.0,
    row_height: float = 28.0,
) -> None:
    """按给定行列文本绘制带边框表格，用于验证表格结构还原。"""
    cols = max(len(row) for row in cells)
    width = (x1 - x0) / cols
    for row_index, row in enumerate(cells):
        for col_index, text in enumerate(row):
            rect = pymupdf.Rect(
                x0 + col_index * width,
                top + row_index * row_height,
                x0 + (col_index + 1) * width,
                top + (row_index + 1) * row_height,
            )
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            page.insert_text((rect.x0 + 4, rect.y0 + 16), text, fontsize=10)


def make_table_pdf() -> bytes:
    """生成含一张小表格与前后正文的文本型 PDF。"""
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((50, 60), "Table fixture guide", fontsize=16)
    page.insert_textbox(
        pymupdf.Rect(50, 90, 545, 190),
        "The weekly plan below lists the main lifts together with their set counts.\n"
        "Follow the progression rules before adding any weight to the bar.\n"
        "Record every session so that the trend stays visible over time.\n"
        "Keep the tempo controlled and stop the set once form starts to break.\n"
        "Ask a coach to review the plan whenever the numbers stall for weeks.",
        fontsize=11,
    )
    _draw_labelled_table(
        page,
        top=210,
        cells=[["Exercise", "Sets"], ["Squat", "3"], ["Plank", "2"]],
    )
    page.insert_textbox(
        pymupdf.Rect(50, 320, 545, 360),
        "Rest two minutes between sets and keep the technique stable.",
        fontsize=11,
    )
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def make_merged_cell_table_pdf() -> bytes:
    """生成表头横向合并、末列纵向合并的表格 PDF。"""
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((50, 60), "Merged cell fixture", fontsize=16)
    page.insert_textbox(
        pymupdf.Rect(50, 90, 545, 180),
        "The table below keeps a merged header cell and a merged value column.\n"
        "Readers should still see every label after structural restoration.\n"
        "The paragraph proves that surrounding text is not swallowed by tables.\n"
        "Every cell label must survive the approximate merged cell rendering.",
        fontsize=11,
    )

    x0, x1, top, rows, cols, row_height = 60.0, 420.0, 200.0, 3, 3, 30.0
    width = (x1 - x0) / cols
    # 横线：第 2、3 行之间在第三列留缺口，形成纵向合并单元格。
    for row_index in range(rows + 1):
        y = top + row_index * row_height
        if row_index == 2:
            page.draw_line((x0, y), (x0 + 2 * width, y), width=0.8)
            page.draw_line((x0 + 3 * width, y), (x1, y), width=0.8)
        else:
            page.draw_line((x0, y), (x1, y), width=0.8)
    # 竖线：表头第 1、2 列之间留缺口，形成横向合并单元格。
    for col_index in range(cols + 1):
        x = x0 + col_index * width
        if col_index == 1:
            page.draw_line((x, top + row_height), (x, top + rows * row_height), width=0.8)
        else:
            page.draw_line((x, top), (x, top + rows * row_height), width=0.8)

    def write(rect: pymupdf.Rect, text: str) -> None:
        target = pymupdf.Rect(rect.x0 + 4, rect.y0 + 4, rect.x1 - 4, rect.y1)
        page.insert_textbox(target, text, fontsize=9)

    write(pymupdf.Rect(x0, top, x0 + 2 * width, top + row_height), "MERGED HEADER")
    write(pymupdf.Rect(x0 + 2 * width, top, x1, top + row_height), "Note")
    write(pymupdf.Rect(x0, top + row_height, x0 + width, top + 2 * row_height), "ItemA")
    write(
        pymupdf.Rect(x0 + width, top + row_height, x0 + 2 * width, top + 2 * row_height),
        "10",
    )
    write(
        pymupdf.Rect(x0 + 2 * width, top + row_height, x1, top + 3 * row_height),
        "SPAN ROWS",
    )
    write(pymupdf.Rect(x0, top + 2 * row_height, x0 + width, top + 3 * row_height), "ItemB")
    write(
        pymupdf.Rect(x0 + width, top + 2 * row_height, x0 + 2 * width, top + 3 * row_height),
        "20",
    )

    page.insert_textbox(
        pymupdf.Rect(50, 330, 545, 370),
        "Closing paragraph after the merged table stays readable.",
        fontsize=11,
    )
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
    table.cell(1, 2).merge(table.cell(2, 2))
    table.cell(1, 2).text = "备注"
    table.cell(2, 0).text = "项目 B"
    table.cell(2, 1).text = "20"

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
