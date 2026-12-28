"""POST /v1/chatのparent指定（メッセージ編集のバージョン分岐）の統合テスト。

HTTP → UseCase → SQLite → SSE / GETを通し、``data-sequence``で公開するmetadataと
parent指定による兄弟バージョン書き込みが端から端まで対応することを検証する。
"""

from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from httpx import AsyncClient
from quri_chat_core.application.chat_engine_event import TextDelta
from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope

from tests.conftest import parse_sse_events


class RecordingChatEngine:
    """呼び出しごとの history を記録するフェイクエンジン（文脈構築の検証用）"""

    def __init__(self) -> None:
        self.histories: list[tuple[str, ...]] = []

    async def stream_response(
        self,
        message: str,  # noqa: ARG002
        history: tuple[Message, ...],
        resolved_scope: ResolvedScope | None = None,  # noqa: ARG002
        *,
        response_locale: str | None = None,  # noqa: ARG002
    ) -> AsyncIterator:
        self.histories.append(tuple(m.content for m in history))
        yield TextDelta(content="テスト応答です。")


@pytest.fixture
def fake_engine() -> RecordingChatEngine:
    """conftest の fake_engine を history 記録版で上書きする"""
    return RecordingChatEngine()


def _token() -> str:
    return str(uuid4())


async def _send(
    client: AsyncClient,
    message: str,
    *,
    thread_id: str | None = None,
    parent: dict | None = None,
) -> tuple[int, list[dict]]:
    body: dict = {"message": message, "request_token": _token()}
    if thread_id is not None:
        body["thread_id"] = thread_id
    if parent is not None:
        body["parent"] = parent
    response = await client.post("/v1/chat", json=body)
    if response.status_code != 200:
        return response.status_code, []
    return response.status_code, parse_sse_events(response.text)


def _sequence_event(events: list[dict]) -> dict:
    return next(e for e in events if e.get("type") == "data-sequence")["data"]


def _thread_id(events: list[dict]) -> str:
    return next(e for e in events if e.get("type") == "data-thread")["data"]["threadId"]


class TestRootParentEdit:
    """第一階層の編集（parent = {type: root}）"""

    async def test_root指定の編集はroot直下の兄弟バージョンとして保存される(
        self, client: AsyncClient
    ) -> None:
        _, first = await _send(client, "最初の質問")
        thread_id = _thread_id(first)
        first_seq = _sequence_event(first)
        assert first_seq["parentSequenceId"] is None
        assert first_seq["siblingCount"] == 1

        status, edited = await _send(
            client, "編集後の質問", thread_id=thread_id, parent={"type": "root"}
        )
        assert status == 200
        edited_seq = _sequence_event(edited)

        assert edited_seq["parentSequenceId"] is None
        assert edited_seq["siblingCount"] == 2
        assert edited_seq["siblingIndex"] == 1
        assert set(edited_seq["siblingIds"]) == {
            first_seq["sequenceId"],
            edited_seq["sequenceId"],
        }

    async def test_root指定の編集では祖先の文脈を渡さない(
        self, client: AsyncClient, fake_engine: RecordingChatEngine
    ) -> None:
        _, first = await _send(client, "最初の質問")
        thread_id = _thread_id(first)

        await _send(client, "編集後の質問", thread_id=thread_id, parent={"type": "root"})

        # 第一階層の兄弟なので、親は仮想 root＝文脈は空
        assert fake_engine.histories[-1] == ()

    async def test_root指定の編集後はアクティブパスが編集後の枝になる(
        self, client: AsyncClient
    ) -> None:
        _, first = await _send(client, "最初の質問")
        thread_id = _thread_id(first)
        await _send(client, "編集後の質問", thread_id=thread_id, parent={"type": "root"})

        detail = await client.get(f"/v1/threads/{thread_id}")
        contents = [m["content"] for m in detail.json()["messages"]]

        assert "編集後の質問" in contents
        assert "最初の質問" not in contents


class TestSequenceParentEdit:
    """第二階層以降の編集（parent = {type: sequence}）"""

    async def test_sequence指定の編集は指定sequenceの子として保存される(
        self, client: AsyncClient
    ) -> None:
        _, first = await _send(client, "1往復目")
        thread_id = _thread_id(first)
        first_seq = _sequence_event(first)
        _, second = await _send(client, "2往復目", thread_id=thread_id)
        second_seq = _sequence_event(second)
        assert second_seq["parentSequenceId"] == first_seq["sequenceId"]

        status, edited = await _send(
            client,
            "2往復目の編集",
            thread_id=thread_id,
            parent={"type": "sequence", "sequence_id": first_seq["sequenceId"]},
        )
        assert status == 200
        edited_seq = _sequence_event(edited)

        assert edited_seq["parentSequenceId"] == first_seq["sequenceId"]
        assert edited_seq["siblingCount"] == 2
        assert set(edited_seq["siblingIds"]) == {
            second_seq["sequenceId"],
            edited_seq["sequenceId"],
        }

    async def test_sequence指定の編集では編集対象の親までを文脈に渡す(
        self, client: AsyncClient, fake_engine: RecordingChatEngine
    ) -> None:
        _, first = await _send(client, "1往復目")
        thread_id = _thread_id(first)
        first_seq = _sequence_event(first)
        await _send(client, "2往復目", thread_id=thread_id)

        await _send(
            client,
            "2往復目の編集",
            thread_id=thread_id,
            parent={"type": "sequence", "sequence_id": first_seq["sequenceId"]},
        )

        # 編集で置き換える 2往復目は文脈に含めない（親→root の祖先パスのみ）
        assert fake_engine.histories[-1] == ("1往復目", "テスト応答です。")


class TestParentValidation:
    """契約どおりのエラー応答（ストリーミング開始前に HTTP ステータスで返す）"""

    async def test_thread_idなしでsequence指定すると400(self, client: AsyncClient) -> None:
        response = await client.post(
            "/v1/chat",
            json={
                "message": "新規スレッドで sequence 指定",
                "request_token": _token(),
                "parent": {"type": "sequence", "sequence_id": str(uuid4())},
            },
        )
        assert response.status_code == 400

    async def test_存在しないsequence_idを指定すると404(self, client: AsyncClient) -> None:
        _, first = await _send(client, "最初の質問")
        thread_id = _thread_id(first)

        response = await client.post(
            "/v1/chat",
            json={
                "message": "存在しない親",
                "request_token": _token(),
                "thread_id": thread_id,
                "parent": {"type": "sequence", "sequence_id": str(uuid4())},
            },
        )
        assert response.status_code == 404

    async def test_別スレッドのsequence_idを指定すると404(self, client: AsyncClient) -> None:
        _, first = await _send(client, "スレッドA")
        thread_a = _thread_id(first)
        _, other = await _send(client, "スレッドB")
        other_seq = _sequence_event(other)

        response = await client.post(
            "/v1/chat",
            json={
                "message": "他スレッドの親",
                "request_token": _token(),
                "thread_id": thread_a,
                "parent": {"type": "sequence", "sequence_id": other_seq["sequenceId"]},
            },
        )
        assert response.status_code == 404


class TestThreadDetailVersionMetadata:
    """GET /v1/threads/{id} が SSE と同じバージョン分岐メタデータを返す

    再読込後に編集・バージョン切替のアフォーダンスが消えると、送信直後と状態が食い違う。
    """

    async def test_送信直後のdata_sequenceと同じ値をスレッド詳細が返す(
        self, client: AsyncClient
    ) -> None:
        _, first = await _send(client, "最初の質問")
        thread_id = _thread_id(first)
        seq = _sequence_event(first)

        detail = (await client.get(f"/v1/threads/{thread_id}")).json()

        assert detail["current_leaf_sequence_id"] == seq["sequenceId"]
        for message in detail["messages"]:
            assert message["sequence_id"] == seq["sequenceId"]
            assert message["parent_sequence_id"] is None
            assert message["sibling_index"] == 0
            assert message["sibling_count"] == 1
            assert message["sibling_ids"] == [seq["sequenceId"]]

    async def test_編集後のスレッド詳細に兄弟バージョンの件数が出る(
        self, client: AsyncClient
    ) -> None:
        _, first = await _send(client, "最初の質問")
        thread_id = _thread_id(first)
        first_seq = _sequence_event(first)
        _, edited = await _send(
            client, "編集後の質問", thread_id=thread_id, parent={"type": "root"}
        )
        edited_seq = _sequence_event(edited)

        detail = (await client.get(f"/v1/threads/{thread_id}")).json()

        assert detail["current_leaf_sequence_id"] == edited_seq["sequenceId"]
        for message in detail["messages"]:
            assert message["sequence_id"] == edited_seq["sequenceId"]
            assert message["sibling_count"] == 2
            assert set(message["sibling_ids"]) == {
                first_seq["sequenceId"],
                edited_seq["sequenceId"],
            }


class TestSetActiveSequence:
    """PUT /v1/threads/{id}/sequences/{sequence_id}/active（バージョン切替）"""

    async def test_切替で表示中の枝が元のバージョンに戻る(self, client: AsyncClient) -> None:
        _, first = await _send(client, "最初の質問")
        thread_id = _thread_id(first)
        first_seq = _sequence_event(first)
        await _send(client, "編集後の質問", thread_id=thread_id, parent={"type": "root"})

        response = await client.put(
            f"/v1/threads/{thread_id}/sequences/{first_seq['sequenceId']}/active"
        )
        assert response.status_code == 204

        detail = (await client.get(f"/v1/threads/{thread_id}")).json()
        contents = [m["content"] for m in detail["messages"]]
        assert "最初の質問" in contents
        assert "編集後の質問" not in contents
        assert detail["current_leaf_sequence_id"] == first_seq["sequenceId"]

    async def test_同じsequenceへの切替は冪等(self, client: AsyncClient) -> None:
        _, first = await _send(client, "最初の質問")
        thread_id = _thread_id(first)
        first_seq = _sequence_event(first)

        path = f"/v1/threads/{thread_id}/sequences/{first_seq['sequenceId']}/active"
        assert (await client.put(path)).status_code == 204
        assert (await client.put(path)).status_code == 204

    async def test_存在しないsequenceへの切替は404(self, client: AsyncClient) -> None:
        _, first = await _send(client, "最初の質問")
        thread_id = _thread_id(first)

        response = await client.put(f"/v1/threads/{thread_id}/sequences/{uuid4()}/active")
        assert response.status_code == 404

    async def test_別スレッドのsequenceへの切替は404(self, client: AsyncClient) -> None:
        _, first = await _send(client, "スレッドA")
        thread_a = _thread_id(first)
        _, other = await _send(client, "スレッドB")
        other_seq = _sequence_event(other)

        response = await client.put(
            f"/v1/threads/{thread_a}/sequences/{other_seq['sequenceId']}/active"
        )
        assert response.status_code == 404
