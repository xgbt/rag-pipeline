"""M6 离线检索评测：金标用例加载、混合检索 RRF 融合与指标报告。"""

from rag_pipeline.eval.dataset import load_golden_cases
from rag_pipeline.eval.retrieval import FusedHit, reciprocal_rank_fusion
from rag_pipeline.eval.runner import EvalRunner, QuestionEmbedder

__all__ = [
    "EvalRunner",
    "FusedHit",
    "QuestionEmbedder",
    "load_golden_cases",
    "reciprocal_rank_fusion",
]
