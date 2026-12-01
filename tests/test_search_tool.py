"""Веб-поиск Tavily: успех, отсутствие ключа, ошибки API и HTML-блок."""

from __future__ import annotations

import json

import httpx
import pytest
from respx import MockRouter

from app.llm.search_tool import WebSearchTool, register_search_tool
from app.llm.tooling import ToolRegistry

_URL = "https://api.tavily.com/search"
_KEY = "tvly-test-key"


def _payload(content: str = "короткий текст") -> dict[str, object]:
    return {
        "results": [
            {
                "title": "Заголовок",
                "url": "https://example.com/a",
                "content": content,
            }
        ]
    }


@pytest.mark.asyncio
async def test_web_search_returns_results(respx_mock: MockRouter) -> None:
    long_content = "я" * 400
    respx_mock.post(_URL).mock(
        return_value=httpx.Response(200, json=_payload(long_content))
    )
    raw = await WebSearchTool(_KEY).execute(query="вред курения")
    data = json.loads(raw)
    assert isinstance(raw, str)
    assert set(data) == {"query", "results"}
    assert data["query"] == "вред курения"
    assert isinstance(data["results"], list)
    item = data["results"][0]
    assert set(item) >= {"title", "url", "snippet"}
    assert item["snippet"] == long_content[:350]
    assert len(item["snippet"]) <= 350


@pytest.mark.asyncio
async def test_web_search_no_key_does_not_register() -> None:
    registry = ToolRegistry()
    register_search_tool(registry, tavily_api_key="")
    assert registry.get("web_search") is None


@pytest.mark.asyncio
async def test_web_search_http_error_returns_error_json(respx_mock: MockRouter) -> None:
    respx_mock.post(_URL).mock(
        return_value=httpx.Response(
            500,
            json={"detail": "boom"},
            headers={"content-type": "application/json"},
        )
    )
    raw = await WebSearchTool(_KEY).execute(query="новости")
    data = json.loads(raw)
    assert "error" in data
    assert _KEY not in raw
    assert "tavily.com" not in raw


@pytest.mark.asyncio
async def test_web_search_html_403_is_blocked_message(respx_mock: MockRouter) -> None:
    respx_mock.post(_URL).mock(
        return_value=httpx.Response(
            403,
            text="<html>blocked</html>",
            headers={"content-type": "text/html; charset=utf-8"},
        )
    )
    raw = await WebSearchTool(_KEY).execute(query="новости")
    data = json.loads(raw)
    assert "сетевых ограничений" in data["error"]
    assert _KEY not in raw
    assert "tavily" not in raw.lower()
    assert "://" not in data["error"]


@pytest.mark.asyncio
async def test_web_search_empty_results(respx_mock: MockRouter) -> None:
    respx_mock.post(_URL).mock(return_value=httpx.Response(200, json={"results": []}))
    raw = await WebSearchTool(_KEY).execute(query="ничего")
    assert json.loads(raw) == {"error": "Поиск не дал результатов."}


@pytest.mark.asyncio
async def test_web_search_normalizes_query(respx_mock: MockRouter) -> None:
    route = respx_mock.post(_URL).mock(
        return_value=httpx.Response(200, json=_payload())
    )
    await WebSearchTool(_KEY).execute(query="вред курения.  ")
    sent = json.loads(route.calls.last.request.content)
    assert sent["query"] == "вред курения"
