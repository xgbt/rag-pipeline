"""外部服务客户端与传输边界。"""

from rag_pipeline.clients.base import EmbeddingClient, RerankClient
from rag_pipeline.clients.http import HttpResponse, HttpTransport, UrllibHttpTransport
from rag_pipeline.clients.siliconflow import SiliconFlowEmbeddingClient
from rag_pipeline.domain import EmbeddingClientError

__all__ = [
    "EmbeddingClient",
    "EmbeddingClientError",
    "HttpResponse",
    "HttpTransport",
    "RerankClient",
    "SiliconFlowEmbeddingClient",
    "UrllibHttpTransport",
]
