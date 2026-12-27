"""标准库 HTTP JSON Transport，供 Embedding 客户端注入替身。"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from pydantic import JsonValue


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """与传输库无关的最小 HTTP 响应。"""

    status_code: int
    body: bytes


class HttpTransport(Protocol):
    """JSON POST 传输边界，测试可注入 Mock Transport 隔离真实网络。"""

    def post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, JsonValue],
        timeout: float,
    ) -> HttpResponse:
        """发送 JSON 请求并返回状态码与响应体；网络错误抛 HttpTransportError。"""
        ...


class HttpTransportError(Exception):
    """网络超时、连接失败等可重试传输错误。"""


class UrllibHttpTransport:
    """基于 ``urllib.request`` 的零额外依赖 JSON POST 传输。"""

    def post_json(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: Mapping[str, JsonValue],
        timeout: float,
    ) -> HttpResponse:
        """执行 JSON POST；HTTP 错误码作为正常响应返回，网络层异常转传输错误。"""
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        request = Request(  # noqa: S310
            url=url,
            data=body,
            headers=dict(headers),
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout) as response:  # noqa: S310
                return HttpResponse(
                    status_code=int(response.status),
                    body=response.read(),
                )
        except HTTPError as exc:
            return HttpResponse(status_code=int(exc.code), body=exc.read())
        except (URLError, TimeoutError, OSError) as exc:
            raise HttpTransportError("HTTP 请求失败") from exc
