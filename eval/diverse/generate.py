# ruff: noqa: E501
"""生成多格式、多版式的 RAG 压力评测语料与金标问题。

默认输出到 ``eval/diverse/generated/``，``source_uri`` 固定为仓库相对路径，
因此 ``golden.jsonl`` 中的 chunk_id 可在干净检出中复算。二进制文件不提交，
运行本脚本即可重建 Markdown、TXT、DOCX 与 PDF 语料。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pymupdf
from docx import Document
from pydantic import JsonValue

from rag_pipeline.chunkers import (
    ChunkConfig,
    FitnessTagExtractor,
    HeuristicTokenCounter,
    HierarchicalChunker,
)
from rag_pipeline.domain import Doc, GoldenCase
from rag_pipeline.fingerprints import EmbeddingSignature
from rag_pipeline.parsers import FileParser

ROOT = Path(__file__).resolve().parents[2]
GENERATED_DIR = Path(__file__).resolve().parent / "generated"
GOLDEN_PATH = Path(__file__).resolve().parent / "golden.jsonl"
SOURCE_PREFIX = "eval/diverse/generated"
DATASET_VERSION = "fitness-diverse-v1"
FIXED_TIMESTAMP = datetime(2026, 1, 1, 0, 0, 0)

_MEDIA_TYPES = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@dataclass(frozen=True, slots=True)
class CaseSpec:
    """一条金标问题的语义定位规则：用唯一原文标记定位期望切片。"""

    case_id: str
    question: str
    filename: str
    marker: str
    tags: tuple[str, ...]
    question_type: str
    metadata_filters: dict[str, JsonValue] = field(default_factory=dict)
    extra_markers: tuple[str, ...] = ()


def _media_type(filename: str) -> str:
    return _MEDIA_TYPES[Path(filename).suffix]


def _markdown_strength() -> bytes:
    return """---
title: 力量训练进阶手册
author: rag-eval
tags:
  - strength
  - progression
---
# 力量训练进阶手册

## 训练容量

力量训练容量通常用组数 × 次数 × 重量估算。初学者每个肌群每周安排 8–12 组有效组；进阶者可以逐步提高到 16–20 组，但每次增加不超过 10%。深蹲、卧推和硬拉等复合动作应优先保证动作质量，再考虑增加容量。

## 强度与次数

增肌训练常用 6–12 次力竭前的次数范围；最大力量训练更偏向 3–5 次、强度 85% 1RM 以上；肌肉耐力训练可以采用 15–20 次。不同目标不要混用同一套次数区间。

## 疲劳管理

连续两周训练表现下降、晨起心率升高或睡眠变差时，应安排减量周，把总容量降低 40%–50%，并保留动作技术练习。减量周不是完全停练，而是降低疲劳并维持动作模式。

## 训练日志

深蹲等复合动作的训练日志至少记录重量、次数、组数、主观疲劳评分和疼痛位置。动作变形时应立即降低重量，不要为了追求酸痛而盲目增加组数。
""".encode()


def _plain_text_recovery() -> bytes:
    return """恢复与睡眠指南

睡眠是训练恢复的核心。成年人每晚建议保证 7–9 小时睡眠，训练日尽量固定入睡和起床时间。连续两晚睡眠少于 6 小时时，应把当周高强度训练减少一半，并优先补充睡眠。

高强度训练后 30–60 分钟内补充 20–25 克蛋白质和 1–1.2 克/公斤体重的碳水化合物，有助于肌糖原恢复。训练后补水应根据出汗量少量多次进行，大量出汗时补充含钠饮品。

如果静息心率连续两天比平时高 7 次/分钟以上，或训练表现连续下降，应安排一天低强度活动或完全休息。恢复不足时不要继续增加训练量。
""".encode()


def _set_docx_properties(document: Document, *, title: str) -> None:
    properties = document.core_properties
    properties.title = title
    properties.author = "rag-eval"
    properties.created = FIXED_TIMESTAMP
    properties.modified = FIXED_TIMESTAMP


def _docx_bytes(document: Document) -> bytes:
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _docx_program() -> bytes:
    document = Document()
    _set_docx_properties(document, title="12周跑步入门计划")
    document.add_heading("12周跑步入门计划", level=1)
    document.add_heading("前四周：基础适应", level=2)
    document.add_paragraph(
        "前四周每周跑三次，每次 20–30 分钟，周末长跑 5 公里。"
        "目标是完成连续慢跑 30 分钟，训练之间至少休息一天。"
    )
    document.add_heading("第五到八周：耐力进阶", level=2)
    document.add_paragraph(
        "第五到八周每周跑量 25–35 公里，周末长跑 8 公里。"
        "每周安排一次 20 分钟节奏跑，配速保持可以说短句的程度。"
    )
    document.add_heading("第九到十二周：半马强化", level=2)
    document.add_paragraph(
        "第九到十二周每周跑量 35–45 公里，周末长跑 12 公里。"
        "每周安排一次间歇跑 5 × 3 分钟，组间慢跑 2 分钟。"
    )
    document.add_heading("每周跑量对照表", level=2)
    table = document.add_table(rows=4, cols=4)
    rows = [
        ["阶段", "每周跑量", "长跑距离", "目标"],
        ["基础期", "15–20 公里", "5 公里", "完成连续慢跑 30 分钟"],
        ["进阶期", "25–35 公里", "8 公里", "完成 10 公里"],
        ["强化期", "35–45 公里", "12 公里", "完成半程马拉松"],
    ]
    for row_index, row in enumerate(rows):
        for col_index, value in enumerate(row):
            table.cell(row_index, col_index).text = value
    return _docx_bytes(document)


def _docx_merged_table() -> bytes:
    document = Document()
    _set_docx_properties(document, title="康复训练记录模板")
    document.add_heading("康复训练记录模板", level=1)
    document.add_heading("记录说明", level=2)
    document.add_paragraph(
        "每次训练记录疼痛评分 0–10、肿胀程度、关节活动度和完成动作数量。"
        "疼痛评分超过 5/10 或夜间痛明显时应暂停训练并咨询专业人员。"
    )
    document.add_heading("阶段进阶表", level=2)
    table = document.add_table(rows=4, cols=3)
    table.cell(0, 0).text = "阶段"
    table.cell(0, 1).text = "训练内容"
    table.cell(0, 2).text = "进阶条件"
    table.cell(1, 0).text = "急性期"
    table.cell(1, 1).text = "等长收缩、无痛活动度"
    table.cell(1, 2).text = "静息痛低于 2/10"
    table.cell(2, 0).text = "活动期"
    table.cell(2, 1).text = "低负荷离心、步态练习"
    table.cell(2, 2).text = "日常活动无明显疼痛"
    table.cell(3, 0).text = "力量期"
    table.cell(3, 1).merge(table.cell(3, 1))
    table.cell(3, 1).text = "单腿力量、负重练习"
    table.cell(3, 2).text = "动作质量稳定且次日无明显加重"
    document.add_heading("何时暂停", level=2)
    document.add_paragraph(
        "出现夜间痛、关节肿胀加重、发热或无法承重时暂停训练。"
        "恢复训练前先完成专业评估，不要用止痛药掩盖症状后继续训练。"
    )
    return _docx_bytes(document)


def _draw_table(
    page: pymupdf.Page,
    *,
    top: float,
    cells: list[list[str]],
    x0: float = 45.0,
    x1: float = 550.0,
    row_height: float = 28.0,
    font_size: float = 8.5,
    fontname: str | None = None,
) -> None:
    cols = max(len(row) for row in cells)
    width = (x1 - x0) / cols
    for row_index, row in enumerate(cells):
        for col_index, value in enumerate(row):
            rect = pymupdf.Rect(
                x0 + col_index * width,
                top + row_index * row_height,
                x0 + (col_index + 1) * width,
                top + (row_index + 1) * row_height,
            )
            page.draw_rect(rect, color=(0, 0, 0), width=0.8)
            kwargs: dict[str, object] = {"fontsize": font_size}
            if fontname is not None:
                kwargs["fontname"] = fontname
            page.insert_text((rect.x0 + 3, rect.y0 + 14), value, **kwargs)


def _pdf_single_column_zh() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((50, 55), "力量训练热身与安全", fontname="china-s", fontsize=15)
    sections = [
        (
            "热身流程",
            90,
            "先做 5–10 分钟低强度有氧，再完成动态拉伸和动作专项热身。"
            "热身结束时心率应接近正式训练强度的 60%–70%，不要一开始就做最大重量。"
            "如果天气寒冷，应延长低强度有氧时间并增加关节活动范围。",
        ),
        (
            "动态拉伸",
            190,
            "每个动作做 8–12 次，覆盖髋、膝、踝和肩关节。"
            "动作应缓慢可控，不要弹震；动作末端可以停留一到两秒。"
            "动态拉伸的目标是提高活动度和动作控制，而不是追求疼痛或极限范围。",
        ),
        (
            "训练前禁忌",
            290,
            "爆发力训练前避免超过 60 秒的静态拉伸；出现关节锐痛、头晕或胸闷时应停止训练并评估。"
            "有心血管疾病或近期受伤的人群应先咨询专业人员，再决定热身和训练强度。",
        ),
        (
            "组间恢复",
            390,
            "最大力量训练组间休息 2–4 分钟，增肌训练休息 60–90 秒，耐力训练休息 30–45 秒。"
            "如果呼吸和心率没有恢复，下一组动作质量会下降，应适当延长休息。",
        ),
    ]
    for title, top, body in sections:
        page.insert_text((50, top), title, fontname="china-s", fontsize=12.5)
        page.insert_textbox(
            pymupdf.Rect(50, top + 18, 545, top + 82),
            body,
            fontname="china-s",
            fontsize=10.5,
        )
    return document.tobytes()


def _pdf_two_column_en() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((50, 55), "Endurance Training Field Guide", fontsize=15)
    left_sections = [
        (
            "Aerobic Base",
            100,
            "Easy running should stay at 60-70% of maximum heart rate. "
            "Easy volume should make up about 80% of weekly running volume. "
            "The long run should not exceed 35% of weekly volume.",
        ),
        (
            "Tempo Workouts",
            220,
            "Tempo sessions last 20-40 minutes at 80-85% of maximum heart rate. "
            "Do one or two tempo sessions per week, not more. "
            "Keep the remaining sessions easy and conversational.",
        ),
    ]
    right_sections = [
        (
            "Interval Sessions",
            100,
            "Run 4-6 repetitions of 3 minutes at 90-95% of maximum heart rate. "
            "Recover for 2 minutes between repetitions. "
            "Stop the session if form breaks or heart rate stays too high.",
        ),
        (
            "Race Taper",
            220,
            "Reduce weekly volume by 40-50% in the final two weeks. "
            "Keep some race-pace intensity during the taper. "
            "Sleep and nutrition are part of the taper plan.",
        ),
    ]
    for title, top, body in left_sections:
        page.insert_text((50, top), title, fontsize=12.5)
        page.insert_textbox(
            pymupdf.Rect(50, top + 15, 280, top + 95),
            body,
            fontsize=10.5,
        )
    for title, top, body in right_sections:
        page.insert_text((315, top), title, fontsize=12.5)
        page.insert_textbox(
            pymupdf.Rect(315, top + 15, 545, top + 95),
            body,
            fontsize=10.5,
        )
    page.insert_text(
        (50, 360),
        "Recovery check: if resting heart rate stays 7 bpm above normal for two days, take an easy day.",
        fontsize=10.5,
    )
    return document.tobytes()


def _pdf_two_column_zh() -> bytes:
    document = pymupdf.open()
    page = document.new_page(width=595, height=842)
    page.insert_text((50, 55), "中老年平衡训练双栏指南", fontname="china-s", fontsize=15)
    left_sections = [
        (
            "基础评估",
            100,
            "单腿站立测试：睁眼目标 30 秒，闭眼目标 10 秒。"
            "同时询问过去一年跌倒史和目前用药情况。"
            "评估前确认地面防滑，并准备稳定支撑物。",
        ),
        (
            "下肢力量",
            220,
            "坐站练习每次 10 次，靠墙静蹲保持 20–30 秒。"
            "每周安排 2–3 次下肢力量训练。"
            "动作过程中保持正常呼吸，不要憋气。"
            "训练时穿防滑鞋，必要时使用助行器。",
        ),
    ]
    right_sections = [
        (
            "平衡进阶",
            100,
            "脚跟对脚尖走 10 步，单腿站立保持 30 秒。"
            "平衡进阶每周练习 3 次，每次 15 分钟。"
            "练习时先扶稳，再逐步减少支撑。",
        ),
        (
            "安全边界",
            220,
            "出现头晕、胸痛或关节剧痛时应立即停止训练。"
            "训练环境要光线充足，地面防滑并有固定支撑物。"
            "训练后记录疲劳和跌倒情况，便于下次调整。"
            "如果当天疲劳明显，应降低训练量。",
        ),
    ]
    for title, top, body in left_sections:
        page.insert_text((50, top), title, fontname="china-s", fontsize=12.5)
        page.insert_textbox(
            pymupdf.Rect(50, top + 15, 280, top + 105),
            body,
            fontname="china-s",
            fontsize=10.5,
        )
    for title, top, body in right_sections:
        page.insert_text((315, top), title, fontname="china-s", fontsize=12.5)
        page.insert_textbox(
            pymupdf.Rect(315, top + 15, 545, top + 105),
            body,
            fontname="china-s",
            fontsize=10.5,
        )
    page.insert_text(
        (50, 360),
        "训练原则：循序渐进，每次只增加一个变量。",
        fontname="china-s",
        fontsize=10.5,
    )
    return document.tobytes()


def _pdf_cross_page_table() -> bytes:
    document = pymupdf.open()
    first_page = document.new_page(width=595, height=842)
    first_page.insert_text((45, 50), "Supplement Timing Reference", fontsize=15)
    first_page.insert_textbox(
        pymupdf.Rect(45, 70, 550, 150),
        "Use the table below to compare common sports supplements. "
        "Always check third-party testing and individual tolerance before use. "
        "The table continues on the next page with the same columns.",
        fontsize=10.5,
    )
    first_rows = [
        ["Supplement", "Dose", "Timing", "Note"],
        ["Creatine", "3-5 g daily", "Any time, with meals", "No loading phase required"],
        [
            "Protein powder",
            "20-25 g per serving",
            "Within 1 hour after training",
            "Choose tested product",
        ],
        ["Caffeine", "3-6 mg/kg", "30-60 min before training", "Avoid late afternoon use"],
        ["Beta-alanine", "3.2-6.4 g daily", "Split into small doses", "Tingling is common"],
        ["Sodium", "300-600 mg/hour", "During long sweaty sessions", "Useful in heat"],
        ["Electrolytes", "500-750 ml/hour", "During endurance exercise", "Adjust to sweat rate"],
    ]
    _draw_table(first_page, top=210, cells=first_rows, row_height=80, font_size=8.5)

    second_page = document.new_page(width=595, height=842)
    second_rows = [
        ["Supplement", "Dose", "Timing", "Note"],
        ["Vitamin D", "1000-2000 IU daily", "With a meal", "Check blood level first"],
        ["Iron", "18 mg daily", "With vitamin C", "Only if deficiency confirmed"],
        ["Omega-3", "1-2 g daily", "With meals", "Choose low oxidation product"],
        ["Magnesium", "200-400 mg daily", "Evening", "May help sleep quality"],
        ["Collagen", "10-15 g daily", "30-60 min before loading", "Evidence is limited"],
        ["Probiotic", "10 billion CFU daily", "With breakfast", "Strain matters"],
    ]
    _draw_table(second_page, top=40, cells=second_rows, row_height=80, font_size=8.5)
    second_page.insert_textbox(
        pymupdf.Rect(45, 620, 550, 700),
        "Before using any supplement, review medications and medical conditions with a qualified clinician. "
        "Stop and seek advice if you develop rash, breathing difficulty, or severe gastrointestinal symptoms.",
        fontsize=10.5,
    )
    return document.tobytes()


def _pdf_long_sections() -> bytes:
    document = pymupdf.open()
    page1 = document.new_page(width=595, height=842)
    page1.insert_text((50, 55), "Long-Distance Nutrition Handbook", fontsize=15)
    page1.insert_text((50, 100), "Carbohydrate Loading", fontsize=12.5)
    page1.insert_textbox(
        pymupdf.Rect(50, 120, 545, 300),
        "Three days before a race, increase carbohydrate intake to 8-10 g/kg per day. "
        "Choose low-fiber and low-fat foods to reduce gastrointestinal discomfort. "
        "Keep protein and fluids steady, and practice the same foods during training. "
        "Do not try a new loading plan on race day. Measure portions carefully because "
        "excessive intake can cause bloating and reduce appetite. "
        "Athletes who struggle with large meals can split the total into five or six smaller meals.",
        fontsize=10.5,
    )
    page1.insert_text((50, 330), "Race Morning", fontsize=12.5)
    page1.insert_textbox(
        pymupdf.Rect(50, 350, 545, 520),
        "Eat a familiar meal 3-4 hours before the start with 1-2 g/kg of carbohydrate. "
        "Drink 500 ml of fluid with the meal. If the race starts early, use a liquid "
        "carbohydrate option 60-90 minutes before the start. Avoid high-fat and high-fiber "
        "foods on race morning. Check that the meal has been tested in training and does not "
        "cause stomach discomfort during hard efforts.",
        fontsize=10.5,
    )

    page2 = document.new_page(width=595, height=842)
    page2.insert_text((50, 55), "During Race", fontsize=12.5)
    page2.insert_textbox(
        pymupdf.Rect(50, 75, 545, 260),
        "Target 60-90 g of carbohydrate per hour and 500-750 ml of fluid per hour. "
        "Add 300-600 mg of sodium per hour in hot conditions. Use gels, chews, or sports "
        "drinks that you have tested in training. Start fueling early instead of waiting until "
        "you feel tired. Divide the intake into small frequent doses and follow each gel with "
        "water. Adjust the plan when humidity is high or the race lasts longer than expected.",
        fontsize=10.5,
    )
    page2.insert_text((50, 290), "Post-Race Recovery", fontsize=12.5)
    page2.insert_textbox(
        pymupdf.Rect(50, 310, 545, 490),
        "Within 30-60 minutes after the race, consume 1-1.2 g/kg of carbohydrate and 20-25 g "
        "of protein. Continue fluids and electrolytes for the next few hours. A balanced meal "
        "within two hours can replace a special recovery product. Prioritize sleep after the "
        "race because recovery continues overnight. Avoid alcohol until hydration and food "
        "intake have returned to normal.",
        fontsize=10.5,
    )

    page3 = document.new_page(width=595, height=842)
    page3.insert_text((50, 55), "Gastrointestinal Issues", fontsize=12.5)
    page3.insert_textbox(
        pymupdf.Rect(50, 75, 545, 280),
        "Practice race nutrition during long training sessions. Avoid high-fiber, high-fat, "
        "and overly concentrated drinks. If cramping or nausea occurs, reduce concentration "
        "and slow the intake rate. Seek medical advice if symptoms include blood or severe pain. "
        "Keep a simple log of fluid, carbohydrate, sodium, and symptoms so the plan can be "
        "adjusted before the next race. Do not start a new supplement on race day.",
        fontsize=10.5,
    )
    page3.insert_text((50, 310), "Race Week Checklist", fontsize=12.5)
    page3.insert_textbox(
        pymupdf.Rect(50, 330, 545, 520),
        "Pack tested gels, chews, and electrolyte tablets. Confirm aid station locations and "
        "water availability. Prepare a backup plan for hot weather and delayed starts. "
        "Check that shoes, clothing, and race gear have been used in training. Review the "
        "race plan with a coach or dietitian if you have medical conditions or a history of "
        "gastrointestinal problems during endurance events.",
        fontsize=10.5,
    )
    return document.tobytes()


def _markdown_mobility_en() -> bytes:
    return """---
title: Mobility Screening Checklist
author: rag-eval
tags:
  - mobility
  - screening
---
# Mobility Screening Checklist

## Squat Screen

观察脚跟是否贴地、膝盖是否跟随脚尖、下蹲深度是否达到大腿平行地面。若脚跟抬起或膝盖内扣，记录为动作控制不足。测试时保持胸廓稳定，不要憋气。

## Shoulder Screen

双臂上举时观察是否出现肋骨外翻、腰部过度伸展或肩部疼痛。出现代偿时先降低活动范围，再通过胸椎活动和肩胛控制练习改善。

## Scoring

| Score | Description |
| --- | --- |
| 0 | No limitation |
| 1 | Mild limitation, correctable with cueing |
| 2 | Moderate limitation, needs targeted exercise |
| 3 | Severe limitation or pain, refer for assessment |

## Red Flags

锐痛、麻木、无力、夜间痛或关节卡锁需要转介专业评估。不要用拉伸强行突破疼痛范围，也不要在测试当天进行大重量训练。
""".encode()


def _markdown_mobility_zh() -> bytes:
    return """# 居家拉伸与活动度

## 髋关节活动度

90/90 转换每侧 8–10 次；髋屈肌拉伸每侧保持 30 秒，做 2 组。动作过程中保持骨盆稳定，不要用腰部代偿。

## 胸椎活动度

猫牛式 10 次；胸椎旋转每侧 8 次，动作末端停留 2 秒。呼吸要缓慢，避免快速甩动。

## 注意事项

拉伸时不要弹震；疼痛超过 3/10 应停止。训练后出现持续疼痛超过 24 小时，应降低活动量并重新评估动作。
""".encode()


def build_corpus() -> dict[str, bytes]:
    """返回文件名到语料字节的确定性映射。"""
    return {
        "01_markdown_strength.md": _markdown_strength(),
        "02_plain_text_recovery.txt": _plain_text_recovery(),
        "03_docx_program.docx": _docx_program(),
        "04_pdf_single_column_zh.pdf": _pdf_single_column_zh(),
        "05_pdf_two_column_en.pdf": _pdf_two_column_en(),
        "06_pdf_two_column_zh.pdf": _pdf_two_column_zh(),
        "07_pdf_cross_page_table.pdf": _pdf_cross_page_table(),
        "08_pdf_long_sections.pdf": _pdf_long_sections(),
        "09_docx_merged_table.docx": _docx_merged_table(),
        "10_markdown_mobility_en.md": _markdown_mobility_en(),
        "11_markdown_mobility_zh.markdown": _markdown_mobility_zh(),
    }


CASE_SPECS: tuple[CaseSpec, ...] = (
    CaseSpec(
        "diverse-strength-volume",
        "初学者每个肌群每周应该安排多少有效组？",
        "01_markdown_strength.md",
        "8–12 组有效组",
        ("markdown", "力量"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-strength-max",
        "最大力量训练通常采用几次和什么强度？",
        "01_markdown_strength.md",
        "3–5 次、强度 85% 1RM",
        ("markdown", "力量"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-strength-log-filter",
        "深蹲训练日志至少应记录哪些内容？",
        "01_markdown_strength.md",
        "主观疲劳评分和疼痛位置",
        ("markdown", "力量"),
        "记录要求",
        {"tags": {"movements": ["深蹲"]}},
    ),
    CaseSpec(
        "diverse-recovery-sleep",
        "成年人每晚建议睡多久？",
        "02_plain_text_recovery.txt",
        "7–9 小时睡眠",
        ("txt", "恢复"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-recovery-post",
        "高强度训练后多久补充蛋白质和碳水？",
        "02_plain_text_recovery.txt",
        "30–60 分钟内补充 20–25 克蛋白质",
        ("txt", "恢复"),
        "恢复建议",
    ),
    CaseSpec(
        "diverse-program-phase2",
        "第五到八周每周跑量是多少？",
        "03_docx_program.docx",
        "第五到八周每周跑量 25–35 公里",
        ("docx", "训练计划"),
        "训练计划",
    ),
    CaseSpec(
        "diverse-program-table-base",
        "基础期的目标是什么？",
        "03_docx_program.docx",
        "基础期 | 15–20 公里",
        ("docx", "训练计划"),
        "表格",
    ),
    CaseSpec(
        "diverse-program-phase3",
        "第九到十二周间歇跑怎么安排？",
        "03_docx_program.docx",
        "5 × 3 分钟",
        ("docx", "训练计划"),
        "训练计划",
    ),
    CaseSpec(
        "diverse-warmup-duration",
        "力量训练前热身需要多长时间？",
        "04_pdf_single_column_zh.pdf",
        "5–10 分钟低强度有氧",
        ("pdf", "中文", "热身"),
        "训练流程",
    ),
    CaseSpec(
        "diverse-warmup-avoid",
        "爆发力训练前应避免什么？",
        "04_pdf_single_column_zh.pdf",
        "超过 60 秒的静态拉伸",
        ("pdf", "中文", "安全"),
        "安全提示",
    ),
    CaseSpec(
        "diverse-warmup-rest",
        "最大力量训练组间休息多久？",
        "04_pdf_single_column_zh.pdf",
        "2–4 分钟",
        ("pdf", "中文", "恢复"),
        "训练流程",
    ),
    CaseSpec(
        "diverse-endurance-easy",
        "What percentage of weekly volume should be easy running?",
        "05_pdf_two_column_en.pdf",
        "about 80% of weekly running volume",
        ("pdf", "english", "two-column"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-endurance-tempo",
        "How long are tempo sessions and at what heart rate?",
        "05_pdf_two_column_en.pdf",
        "20-40 minutes at 80-85%",
        ("pdf", "english", "two-column"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-endurance-interval",
        "How many interval repetitions and how long?",
        "05_pdf_two_column_en.pdf",
        "4-6 repetitions of 3 minutes",
        ("pdf", "english", "two-column"),
        "训练计划",
    ),
    CaseSpec(
        "diverse-endurance-taper",
        "How much should volume drop during race taper?",
        "05_pdf_two_column_en.pdf",
        "40-50% in the final two weeks",
        ("pdf", "english", "two-column"),
        "训练计划",
    ),
    CaseSpec(
        "diverse-endurance-recovery",
        "What resting heart rate change suggests an easy day?",
        "05_pdf_two_column_en.pdf",
        "7 bpm above normal",
        ("pdf", "english", "two-column"),
        "恢复建议",
    ),
    CaseSpec(
        "diverse-balance-test",
        "单腿站立测试睁眼和闭眼目标时间是多少？",
        "06_pdf_two_column_zh.pdf",
        "睁眼目标 30 秒，闭眼目标 10 秒",
        ("pdf", "中文", "two-column"),
        "评估方法",
    ),
    CaseSpec(
        "diverse-balance-wall",
        "靠墙静蹲建议保持多久？",
        "06_pdf_two_column_zh.pdf",
        "20–30 秒",
        ("pdf", "中文", "two-column"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-balance-frequency",
        "平衡进阶每周练习几次？",
        "06_pdf_two_column_zh.pdf",
        "每周练习 3 次",
        ("pdf", "中文", "two-column"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-balance-stop",
        "出现哪些症状应立即停止训练？",
        "06_pdf_two_column_zh.pdf",
        "头晕、胸痛或关节剧痛",
        ("pdf", "中文", "two-column"),
        "安全提示",
    ),
    CaseSpec(
        "diverse-balance-principle",
        "中老年平衡训练的原则是什么？",
        "06_pdf_two_column_zh.pdf",
        "循序渐进，每次只增加一个变量",
        ("pdf", "中文", "two-column"),
        "训练原则",
    ),
    CaseSpec(
        "diverse-supp-creatine",
        "What is the dose and timing for creatine?",
        "07_pdf_cross_page_table.pdf",
        "3-5 g daily",
        ("pdf", "english", "table"),
        "表格",
    ),
    CaseSpec(
        "diverse-supp-caffeine",
        "What note is given for caffeine?",
        "07_pdf_cross_page_table.pdf",
        "Avoid late afternoon use",
        ("pdf", "english", "table"),
        "表格",
    ),
    CaseSpec(
        "diverse-supp-safety",
        "When should you stop a supplement and seek advice?",
        "07_pdf_cross_page_table.pdf",
        "rash, breathing difficulty",
        ("pdf", "english", "table"),
        "安全提示",
    ),
    CaseSpec(
        "diverse-long-carb-load",
        "How many carbs per kg per day during carbohydrate loading?",
        "08_pdf_long_sections.pdf",
        "8-10 g/kg per day",
        ("pdf", "english", "long"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-long-race-morning",
        "When and how much should you eat on race morning?",
        "08_pdf_long_sections.pdf",
        "3-4 hours before the start",
        ("pdf", "english", "long"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-long-during",
        "What are the hourly carb and fluid targets during the race?",
        "08_pdf_long_sections.pdf",
        "60-90 g of carbohydrate per hour",
        ("pdf", "english", "long"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-long-post",
        "What should you consume within 30-60 minutes after the race?",
        "08_pdf_long_sections.pdf",
        "1-1.2 g/kg of carbohydrate",
        ("pdf", "english", "long"),
        "恢复建议",
    ),
    CaseSpec(
        "diverse-rehab-record",
        "每次康复训练需要记录哪些指标？",
        "09_docx_merged_table.docx",
        "疼痛评分 0–10",
        ("docx", "康复"),
        "记录要求",
    ),
    CaseSpec(
        "diverse-rehab-acute",
        "急性期的进阶条件是什么？",
        "09_docx_merged_table.docx",
        "静息痛低于 2/10",
        ("docx", "康复"),
        "表格",
    ),
    CaseSpec(
        "diverse-rehab-stop",
        "疼痛评分超过多少应暂停训练？",
        "09_docx_merged_table.docx",
        "超过 5/10",
        ("docx", "康复"),
        "安全提示",
    ),
    CaseSpec(
        "diverse-mobility-squat",
        "What should be checked in the squat screen?",
        "10_markdown_mobility_en.md",
        "脚跟是否贴地",
        ("markdown", "english", "mobility"),
        "评估方法",
    ),
    CaseSpec(
        "diverse-mobility-score2",
        "What does a score of 2 mean?",
        "10_markdown_mobility_en.md",
        "Moderate limitation, needs targeted exercise",
        ("markdown", "english", "mobility"),
        "概念定义",
    ),
    CaseSpec(
        "diverse-mobility-red",
        "Which red flags require referral?",
        "10_markdown_mobility_en.md",
        "锐痛、麻木、无力",
        ("markdown", "english", "mobility"),
        "安全提示",
    ),
    CaseSpec(
        "diverse-mobility-hip",
        "髋屈肌拉伸每侧保持多久？",
        "11_markdown_mobility_zh.markdown",
        "每侧保持 30 秒",
        ("markdown", "中文", "mobility"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-mobility-thoracic",
        "胸椎旋转每侧做多少次？",
        "11_markdown_mobility_zh.markdown",
        "每侧 8 次",
        ("markdown", "中文", "mobility"),
        "推荐量",
    ),
    CaseSpec(
        "diverse-mobility-pain",
        "拉伸时疼痛超过多少应停止？",
        "11_markdown_mobility_zh.markdown",
        "超过 3/10",
        ("markdown", "中文", "mobility"),
        "安全提示",
    ),
    CaseSpec(
        "diverse-warmup-multi",
        "力量训练前热身和组间休息分别有什么建议？",
        "04_pdf_single_column_zh.pdf",
        "5–10 分钟低强度有氧",
        ("pdf", "中文", "多证据"),
        "多证据",
        extra_markers=("2–4 分钟",),
    ),
    CaseSpec(
        "diverse-balance-multi",
        "单腿站立测试和靠墙静蹲的目标分别是什么？",
        "06_pdf_two_column_zh.pdf",
        "睁眼目标 30 秒",
        ("pdf", "中文", "two-column", "多证据"),
        "多证据",
        extra_markers=("20–30 秒",),
    ),
    CaseSpec(
        "diverse-endurance-multi",
        "What are the easy running volume and tempo session targets?",
        "05_pdf_two_column_en.pdf",
        "about 80% of weekly running volume",
        ("pdf", "english", "two-column", "多证据"),
        "多证据",
        extra_markers=("20-40 minutes at 80-85%",),
    ),
    CaseSpec(
        "diverse-supp-multi",
        "What is the creatine dose and when should a supplement be stopped?",
        "07_pdf_cross_page_table.pdf",
        "3-5 g daily",
        ("pdf", "english", "table", "多证据"),
        "多证据",
        extra_markers=("rash, breathing difficulty",),
    ),
)


def _jsonb_contains(container: JsonValue, expected: JsonValue) -> bool:
    if isinstance(expected, dict):
        return isinstance(container, dict) and all(
            key in container and _jsonb_contains(container[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(container, list) and all(
            any(_jsonb_contains(item, expected_item) for item in expected)
            for expected_item in expected
        )
    return container == expected


def _parse_and_chunk(filename: str, raw_content: bytes, *, source_prefix: str) -> list:
    source_uri = f"{source_prefix}/{filename}"
    parsed = FileParser().parse(
        Doc(
            source_uri=source_uri,
            media_type=_media_type(filename),
            raw_content=raw_content,
        )
    )
    chunker = HierarchicalChunker(
        token_counter=HeuristicTokenCounter(),
        config=ChunkConfig(),
        metadata_extractor=FitnessTagExtractor(),
        embedding_signature=EmbeddingSignature(),
    )
    return list(chunker.chunk_document(parsed).chunks)


def build_golden(
    corpus: dict[str, bytes] | None = None,
    *,
    source_prefix: str = SOURCE_PREFIX,
) -> list[GoldenCase]:
    """按语义标记定位期望切片，生成可复算的 GoldenCase 列表。"""
    corpus = corpus or build_corpus()
    chunks_by_file = {
        filename: _parse_and_chunk(filename, raw_content, source_prefix=source_prefix)
        for filename, raw_content in corpus.items()
    }
    cases: list[GoldenCase] = []
    for spec in CASE_SPECS:
        chunks = chunks_by_file[spec.filename]
        expected_chunks = []
        seen_chunk_ids: set[str] = set()
        for marker in (spec.marker, *spec.extra_markers):
            matches = [chunk for chunk in chunks if marker in chunk.raw_content]
            if len(matches) != 1:
                raise ValueError(
                    f"{spec.case_id}: marker {marker!r} matched {len(matches)} chunks "
                    f"in {spec.filename}"
                )
            chunk = matches[0]
            if chunk.chunk_id not in seen_chunk_ids:
                expected_chunks.append(chunk)
                seen_chunk_ids.add(chunk.chunk_id)
        for chunk in expected_chunks:
            if spec.metadata_filters and not _jsonb_contains(chunk.metadata, spec.metadata_filters):
                raise ValueError(
                    f"{spec.case_id}: metadata_filters not satisfied by chunk {chunk.chunk_id}"
                )
        cases.append(
            GoldenCase(
                case_id=spec.case_id,
                question=spec.question,
                expected_chunk_ids=[chunk.chunk_id for chunk in expected_chunks],
                expected_section_ids=[],
                metadata_filters=spec.metadata_filters,
                dataset_version=DATASET_VERSION,
                tags=list(spec.tags),
                question_type=spec.question_type,
                notes=f"{spec.filename}#{spec.marker}",
            )
        )
    return cases


def write_corpus(
    output_dir: Path = GENERATED_DIR, *, corpus: dict[str, bytes] | None = None
) -> list[Path]:
    """写出生成语料并返回文件路径列表。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus = corpus or build_corpus()
    paths: list[Path] = []
    for filename, raw_content in sorted(corpus.items()):
        path = output_dir / filename
        path.write_bytes(raw_content)
        paths.append(path)
    return paths


def write_golden(cases: list[GoldenCase], path: Path = GOLDEN_PATH) -> Path:
    """把 GoldenCase 写成 JSONL。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(case.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))
        for case in cases
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="生成多格式 RAG 压力评测语料")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=GENERATED_DIR,
        help="语料输出目录，默认 eval/diverse/generated",
    )
    parser.add_argument(
        "--write-golden",
        action="store_true",
        help="同时按当前解析/切片结果重写 eval/diverse/golden.jsonl",
    )
    args = parser.parse_args()
    corpus = build_corpus()
    paths = write_corpus(args.output_dir, corpus=corpus)
    print(f"已生成 {len(paths)} 份语料到 {args.output_dir}")
    if args.write_golden:
        cases = build_golden(corpus)
        golden_path = write_golden(cases)
        print(f"已生成 {len(cases)} 条金标到 {golden_path}")


if __name__ == "__main__":
    main()
