"""引用元の教材の言語（document_locale）を、配信と履歴の両方で返すテスト"""

from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from quri_chat_core.application.chat_engine_event import SourceDocument as EngineSourceDocument

from tests.conftest import FakeChatEngine, parse_sse_events

_MATERIAL_ID = UUID("11111111-1111-1111-1111-111111111111")


@pytest.fixture
def fake_engine() -> FakeChatEngine:
    """日本語の教材を引用して答えるフェイクエンジン"""
    return FakeChatEngine(
        response_text="Respuesta",
        citations=[
            EngineSourceDocument(
                source_type="material",
                media_type="application/pdf",
                title="第8回 講義資料",
                excerpt="品質ゲート",
                material_id=_MATERIAL_ID,
                page_number=37,
                document_locale="ja",
            )
        ],
    )


class TestCitationDocumentLocale:
    async def test_配信する引用元に教材の言語を載せる(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat", json={"message": "¿Qué es?", "request_token": str(uuid4())}
        )

        source = next(
            e for e in parse_sse_events(response.text) if e.get("type") == "source-document"
        )
        assert source["documentLocale"] == "ja"

    async def test_履歴の引用元にも教材の言語を残す(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat", json={"message": "¿Qué es?", "request_token": str(uuid4())}
        )
        thread_id = next(
            e for e in parse_sse_events(response.text) if e.get("type") == "data-thread"
        )["data"]["threadId"]

        detail = (await client.get(f"/v1/threads/{thread_id}")).json()

        assistant = next(m for m in detail["messages"] if m["role"] == "assistant")
        assert assistant["citations"][0]["document_locale"] == "ja"
