"""POST /v1/chat SSE ストリーミングのテスト

主なテスト:
- SSE イベント順序の検証
- messageId → GET /v1/threads/{id} → PUT feedback の貫通テスト（回帰防止）
- エラーケース（scope + thread_id 同時指定、存在しない thread_id、scope 解決失敗）
"""

from typing import override
from uuid import UUID

from httpx import AsyncClient
from quri_chat_core.application.chat_engine import ChatEngine

from tests.conftest import parse_sse_events

_REQUEST_TOKEN = "550e8400-e29b-41d4-a716-446655440000"


class TestChatSSEEventSequence:
    """SSE イベント順序の検証"""

    async def test_start_から_DONE_まで正しい順序で返る(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat",
            json={"message": "テスト", "request_token": _REQUEST_TOKEN},
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

        events = parse_sse_events(response.text)
        types = [e.get("type") for e in events]

        # 契約どおりの順序（FakeChatEngine は text-delta 1 件 + citation なし）
        assert types == [
            "start",
            "data-thread",
            "start-step",
            "text-start",
            "text-delta",
            "text-end",
            "data-sequence",
            "finish-step",
            "finish",
        ]

    async def test_start_eventにmessageIdが含まれる(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat",
            json={"message": "ID テスト", "request_token": _REQUEST_TOKEN},
        )
        events = parse_sse_events(response.text)
        start_event = next(e for e in events if e.get("type") == "start")
        assert "messageId" in start_event
        # UUID として解析できる
        UUID(start_event["messageId"])

    async def test_data_thread_eventにthreadIdが含まれる(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat",
            json={"message": "スレッド ID テスト", "request_token": _REQUEST_TOKEN},
        )
        events = parse_sse_events(response.text)
        dt_event = next(e for e in events if e.get("type") == "data-thread")
        assert "data" in dt_event
        assert "threadId" in dt_event["data"]
        UUID(dt_event["data"]["threadId"])

    async def test_finishイベントのreasonはstopである(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat",
            json={"message": "finish テスト", "request_token": _REQUEST_TOKEN},
        )
        events = parse_sse_events(response.text)
        finish_event = next(e for e in events if e.get("type") == "finish")
        assert finish_event["reason"] == "stop"

    async def test_ストリームの最後は_DONE_で終わる(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat",
            json={"message": "終端テスト", "request_token": _REQUEST_TOKEN},
        )
        assert response.text.rstrip().endswith("[DONE]")

    async def test_既存スレッドに続けてチャットできる(self, client: AsyncClient) -> None:
        # 1回目: スレッド作成
        r1 = await client.post(
            "/v1/chat",
            json={"message": "1回目", "request_token": _REQUEST_TOKEN},
        )
        events1 = parse_sse_events(r1.text)
        dt_event = next(e for e in events1 if e.get("type") == "data-thread")
        thread_id = dt_event["data"]["threadId"]

        # 2回目: 同じスレッドに続ける
        r2 = await client.post(
            "/v1/chat",
            json={
                "message": "2回目",
                "request_token": "550e8400-e29b-41d4-a716-446655440001",
                "thread_id": thread_id,
            },
        )
        assert r2.status_code == 200
        events2 = parse_sse_events(r2.text)
        assert any(e.get("type") == "start" for e in events2)


class TestChatSSEPenetrationTest:
    """messageId → feedback 貫通テスト（初回フィードバック 404 回帰防止）

    SSE `start` イベントの messageId が DB に保存された assistant message の
    external_id と一致していない場合、feedback API が 404 を返す。
    このテストで SSE → DB → feedback のパスを端から端まで検証する。
    """

    async def test_SSE_messageId_でフィードバックAPIが204を返す(self, client: AsyncClient) -> None:
        # 1. SSE を受信して messageId を取得
        response = await client.post(
            "/v1/chat",
            json={"message": "フィードバック貫通テスト", "request_token": _REQUEST_TOKEN},
        )
        assert response.status_code == 200

        events = parse_sse_events(response.text)
        start_event = next(e for e in events if e.get("type") == "start")
        sse_message_id = start_event["messageId"]

        # 2. SSE で受け取った messageId を用いてフィードバックを投げる
        feedback_response = await client.put(
            f"/v1/messages/{sse_message_id}/feedback",
            json={"type": "good"},
        )
        assert feedback_response.status_code == 204, (
            f"SSE messageId ({sse_message_id}) で feedback 投げたが "
            f"{feedback_response.status_code} が返った: {feedback_response.text}"
        )

    async def test_SSE_messageId_は_GET_スレッド_でも参照できる(self, client: AsyncClient) -> None:
        # 1. チャットを実行
        response = await client.post(
            "/v1/chat",
            json={"message": "メッセージID検証", "request_token": _REQUEST_TOKEN},
        )
        events = parse_sse_events(response.text)
        start_event = next(e for e in events if e.get("type") == "start")
        dt_event = next(e for e in events if e.get("type") == "data-thread")
        sse_message_id = start_event["messageId"]
        thread_id = dt_event["data"]["threadId"]

        # 2. スレッド詳細から assistant message の id を確認
        thread_response = await client.get(f"/v1/threads/{thread_id}")
        messages = thread_response.json()["messages"]
        asst_msgs = [m for m in messages if m["role"] == "assistant"]
        assert len(asst_msgs) == 1
        assert str(asst_msgs[0]["id"]) == sse_message_id, (
            f"SSE messageId={sse_message_id} が DB の assistant message.id="
            f"{asst_msgs[0]['id']} と一致しない"
        )


class TestChatSSEValidation:
    """バリデーションエラーのテスト"""

    async def test_scope_と_thread_id_を同時指定すると400になる(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat",
            json={
                "message": "テスト",
                "request_token": _REQUEST_TOKEN,
                "thread_id": "550e8400-e29b-41d4-a716-446655440000",
                "scope": {"type": "course", "course_slug": "ml-basics"},
            },
        )
        assert response.status_code == 400

    async def test_存在しないthread_idは404になる(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat",
            json={
                "message": "テスト",
                "request_token": _REQUEST_TOKEN,
                "thread_id": "00000000-0000-0000-0000-000000000000",
            },
        )
        assert response.status_code == 404

    async def test_存在しないスコープは400になる(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat",
            json={
                "message": "テスト",
                "request_token": _REQUEST_TOKEN,
                "scope": {"type": "course", "course_slug": "nonexistent-course"},
            },
        )
        assert response.status_code == 400

    async def test_10000字ちょうどのmessageは受理される(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat",
            json={"message": "あ" * 10000, "request_token": _REQUEST_TOKEN},
        )
        assert response.status_code == 200

    async def test_10000字を超えるmessageは422になる(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat",
            json={"message": "あ" * 10001, "request_token": _REQUEST_TOKEN},
        )
        assert response.status_code == 422
        assert isinstance(response.json()["detail"], str)


class _FailingChatEngine(ChatEngine):
    """ストリーミング途中で例外を投げるフェイクエンジン"""

    def __init__(self, error: Exception):
        self._error = error

    @override
    async def stream_response(self, message, history, resolved_scope=None, *, response_locale=None):
        from quri_chat_core.application.chat_engine_event import TextDelta

        yield TextDelta(content="途中まで")
        raise self._error


class TestChatSSEErrorSequence:
    """エンジン例外時のエラーイベント列（契約の補完含む）"""

    async def test_エンジン例外時はエラーイベント列で閉じる(
        self, agent_settings, index_conn
    ) -> None:
        from httpx import ASGITransport, AsyncClient

        from src.main import create_app
        from tests.conftest import parse_sse_events

        app = create_app(
            agent_settings,
            chat_engine=_FailingChatEngine(RuntimeError("boom")),
            index_conn=index_conn,
        )
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            response = await client.post(
                "/v1/chat",
                json={"message": "テスト", "request_token": _REQUEST_TOKEN},
            )

        assert response.status_code == 200
        events = parse_sse_events(response.text)
        types = [e.get("type") for e in events]
        assert types == [
            "start",
            "data-thread",
            "start-step",
            "text-start",
            "text-delta",
            "text-end",
            "finish-step",
            "error",
            "finish",
        ]
        error_event = next(e for e in events if e["type"] == "error")
        assert error_event["errorCode"] == "internal_error"
        finish_event = next(e for e in events if e["type"] == "finish")
        assert finish_event["reason"] == "error"
        assert response.text.rstrip().endswith("[DONE]")


class TestChatSSEDataSequence:
    """data-sequence によるバージョン分岐メタデータの配信（issue #113）

    送信直後のメッセージを編集・バージョン切替の対象にするために、
    クライアントが GET /v1/threads/{thread_id} を再取得せずに済むことを支える。
    """

    async def test_新規スレッドの初回送信は親なしの単独兄弟として返る(
        self, client: AsyncClient
    ) -> None:
        response = await client.post(
            "/v1/chat",
            json={"message": "初回", "request_token": _REQUEST_TOKEN},
        )
        events = parse_sse_events(response.text)
        payload = next(e for e in events if e.get("type") == "data-sequence")["data"]

        UUID(payload["sequenceId"])
        assert payload["parentSequenceId"] is None
        assert payload["siblingIndex"] == 0
        assert payload["siblingCount"] == 1
        assert payload["siblingIds"] == [payload["sequenceId"]]

    async def test_続けての送信は直前の_sequence_を親として返る(self, client: AsyncClient) -> None:
        r1 = await client.post(
            "/v1/chat",
            json={"message": "1回目", "request_token": _REQUEST_TOKEN},
        )
        events1 = parse_sse_events(r1.text)
        thread_id = next(e for e in events1 if e.get("type") == "data-thread")["data"]["threadId"]
        first = next(e for e in events1 if e.get("type") == "data-sequence")["data"]

        r2 = await client.post(
            "/v1/chat",
            json={
                "message": "2回目",
                "thread_id": thread_id,
                "request_token": _REQUEST_TOKEN,
            },
        )
        second = next(e for e in parse_sse_events(r2.text) if e.get("type") == "data-sequence")[
            "data"
        ]

        assert second["parentSequenceId"] == first["sequenceId"]
        assert second["sequenceId"] != first["sequenceId"]
        # 兄弟はまだ自分だけ（未編集なのでバージョン切替 UI は出ない）
        assert second["siblingCount"] == 1
        assert second["siblingIds"] == [second["sequenceId"]]
