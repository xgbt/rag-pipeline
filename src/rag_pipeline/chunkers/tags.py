"""健身领域标签提取器：按内置词典标注器械、肌群与伤病禁忌。"""

from __future__ import annotations

import re
from typing import Final

from pydantic import JsonValue

from rag_pipeline.schema import ChunkDraft, ParsedDocument

DICTIONARY_VERSION: Final = "fitness-tags-v1"

# 类别 -> 规范标签 -> 别名（中文按子串匹配，英文按词边界忽略大小写匹配）。
_TAG_DICTIONARY: Final[dict[str, dict[str, tuple[str, ...]]]] = {
    "equipment": {
        "杠铃": ("杠铃", "barbell"),
        "哑铃": ("哑铃", "dumbbell"),
        "壶铃": ("壶铃", "kettlebell"),
        "固定器械": ("固定器械", "器械训练"),
        "史密斯机": ("史密斯机", "smith machine"),
        "龙门架": ("龙门架", "cable machine", "拉力器"),
        "弹力带": ("弹力带", "阻力带", "resistance band"),
        "战绳": ("战绳", "battle rope"),
        "跑步机": ("跑步机", "treadmill"),
        "动感单车": ("动感单车", "spinning bike"),
        "划船机": ("划船机", "rowing machine"),
        "椭圆机": ("椭圆机", "elliptical"),
        "引体向上杆": ("引体向上杆", "单杠", "pull-up bar"),
        "瑜伽垫": ("瑜伽垫", "yoga mat"),
        "泡沫轴": ("泡沫轴", "foam roller"),
        "深蹲架": ("深蹲架", "squat rack"),
        "卧推凳": ("卧推凳", "bench"),
    },
    "muscle_groups": {
        "胸大肌": ("胸大肌", "胸肌", "胸部", "chest"),
        "背阔肌": ("背阔肌", "背部", "latissimus"),
        "三角肌": ("三角肌", "肩部", "肩膀", "deltoid", "shoulder"),
        "肱二头肌": ("肱二头肌", "二头肌", "biceps"),
        "肱三头肌": ("肱三头肌", "三头肌", "triceps"),
        "腹部": ("腹部", "腹肌", "核心肌群", "核心力量", "core", "abs"),
        "臀大肌": ("臀大肌", "臀肌", "臀部", "glutes", "glute"),
        "股四头肌": ("股四头肌", "大腿前侧", "quadriceps", "quads"),
        "腘绳肌": ("腘绳肌", "大腿后侧", "hamstrings"),
        "小腿": ("小腿", "腓肠肌", "calves"),
        "斜方肌": ("斜方肌", "trapezius", "traps"),
        "竖脊肌": ("竖脊肌", "下背部", "erector spinae"),
        "前臂": ("前臂", "forearm", "forearms"),
    },
    "contraindications": {
        "膝关节": ("膝关节", "膝盖", "半月板", "knee"),
        "腰椎": ("腰椎", "腰部", "腰痛", "下背痛", "腰椎间盘突出", "lower back pain"),
        "肩关节": ("肩关节", "肩袖", "rotator cuff"),
        "腕关节": ("腕关节", "手腕", "wrist"),
        "肘关节": ("肘关节", "手肘", "elbow"),
        "踝关节": ("踝关节", "脚踝", "ankle"),
        "颈椎": ("颈椎", "颈部", "neck"),
        "高血压": ("高血压", "hypertension"),
        "心血管疾病": ("心血管", "心脏病", "heart disease"),
        "孕期": ("孕期", "孕妇", "妊娠", "pregnancy"),
        "骨质疏松": ("骨质疏松", "osteoporosis"),
        "韧带损伤": ("韧带损伤", "韧带", "ligament"),
    },
}


def _compile_alias(alias: str) -> re.Pattern[str]:
    escaped = re.escape(alias)
    if alias.isascii():
        return re.compile(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", re.IGNORECASE)
    return re.compile(escaped)


_TAG_PATTERNS: Final[dict[str, list[tuple[str, list[re.Pattern[str]]]]]] = {
    category: [
        (label, [_compile_alias(alias) for alias in aliases]) for label, aliases in labels.items()
    ]
    for category, labels in _TAG_DICTIONARY.items()
}


class FitnessTagExtractor:
    """按内置词典提取器械、肌群与伤病禁忌标签，并记录词典版本。"""

    def extract(self, document: ParsedDocument, chunk: ChunkDraft) -> dict[str, JsonValue]:
        text = f"{chunk.context_prefix}\n{chunk.raw_content}"
        tags: dict[str, JsonValue] = {
            category: [
                label
                for label, patterns in entries
                if any(pattern.search(text) for pattern in patterns)
            ]
            for category, entries in _TAG_PATTERNS.items()
        }
        tags["dictionary_version"] = DICTIONARY_VERSION
        return {"tags": tags}
