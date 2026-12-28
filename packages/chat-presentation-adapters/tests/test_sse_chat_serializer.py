"""serialize_chat_stream のユニットテスト

ChatEvent ストリーム → SSE 契約イベント列の変換を検証する。
正常系のイベント順序・citation 展開・エンジン例外時のエラー補完・
ThreadConfirmed 欠落時の安全策をカバーする。
"""

import json
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from pydantic import ValidationError
from pydantic_ai.exceptions import UsageLimitExceeded
from quri_chat_core.application.chat_stream_event import (
    ChatEvent,
    FigureDrawingEvent,
    PersistenceResultUnconfirmedError,
    ReasoningDeltaEvent,
    ReasoningEndEvent,
    ReasoningStartEvent,
    StreamCompleted,
    StreamStopReason,
    TextDeltaEvent,
    ThreadConfirmed,
)
from quri_chat_core.domain.value_objects.message_id import MessageId
from quri_chat_core.domain.value_objects.sequence_id import SequenceId
from quri_chat_core.domain.value_objects.source_document import SourceDocument
from quri_chat_core.domain.value_objects.thread_id import ThreadId

from quri_chat_presentation_adapters.sse_chat_serializer import serialize_chat_stream
from quri_chat_presentation_adapters.sse_models import ChatStreamSourceDocument

_MESSAGE_ID = "11111111-1111-1111-1111-111111111111"
_TEXT_PART_ID = "22222222-2222-2222-2222-222222222222"
_REQUEST_TOKEN = "33333333-3333-3333-3333-333333333333"


async def _aiter(events: list[ChatEvent]) -> AsyncIterator[ChatEvent]:
    for event in events:
        yield event


async def _raising_aiter(events: list[ChatEvent], error: Exception) -> AsyncIterator[ChatEvent]:
    for event in events:
        yield event
    raise error


def _parse(chunks: list[str]) -> list[dict]:
    """`data: {json}\\n\\n` 列をパースする（[DONE] は除外）"""
    parsed: list[dict] = []
    for chunk in chunks:
        payload = chunk.removeprefix("data: ").strip()
        if payload == "[DONE]":
            continue
        parsed.append(json.loads(payload))
    return parsed


async def _collect(events_iter: AsyncIterator[ChatEvent]) -> list[str]:
    return [
        chunk
        async for chunk in serialize_chat_stream(
            events_iter,
            message_id=_MESSAGE_ID,
            text_part_id=_TEXT_PART_ID,
            request_token=_REQUEST_TOKEN,
        )
    ]


def _completed(
    citations: tuple[SourceDocument, ...] = (),
    *,
    sequence_id: SequenceId | None = None,
    parent_sequence_id: SequenceId | None = None,
    sibling_sequence_ids: tuple[SequenceId, ...] | None = None,
    stop_reason: StreamStopReason = StreamStopReason.completed,
) -> StreamCompleted:
    resolved_sequence_id = sequence_id or SequenceId(value=uuid4())
    return StreamCompleted(
        message_id=MessageId(value=uuid4()),
        sequence_id=resolved_sequence_id,
        citations=citations,
        parent_sequence_id=parent_sequence_id,
        sibling_sequence_ids=sibling_sequence_ids or (resolved_sequence_id,),
        stop_reason=stop_reason,
    )


class TestNormalSequence:
    async def test_start_から_DONE_まで契約どおりの順序で返る(self) -> None:
        thread_id = ThreadId(value=uuid4())
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=thread_id),
                    TextDeltaEvent(content="こんにちは"),
                    _completed(),
                ]
            )
        )

        events = _parse(chunks)
        assert [e["type"] for e in events] == [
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
        assert chunks[-1] == "data: [DONE]\n\n"

    async def test_start_に_messageId_が載る(self) -> None:
        chunks = await _collect(
            _aiter([ThreadConfirmed(thread_id=ThreadId(value=uuid4())), _completed()])
        )
        start = next(e for e in _parse(chunks) if e["type"] == "start")
        assert start["messageId"] == _MESSAGE_ID

    async def test_data_thread_に_threadId_と_requestToken_が載る(self) -> None:
        thread_id = ThreadId(value=uuid4())
        chunks = await _collect(_aiter([ThreadConfirmed(thread_id=thread_id), _completed()]))
        dt = next(e for e in _parse(chunks) if e["type"] == "data-thread")
        assert dt["data"]["threadId"] == str(thread_id.value)
        assert dt["data"]["requestToken"] == _REQUEST_TOKEN

    async def test_finish_の_reason_は_stop(self) -> None:
        chunks = await _collect(
            _aiter([ThreadConfirmed(thread_id=ThreadId(value=uuid4())), _completed()])
        )
        finish = next(e for e in _parse(chunks) if e["type"] == "finish")
        assert finish["reason"] == "stop"

    async def test_citation_が_source_document_イベントへ展開される(self) -> None:
        material_id = uuid4()
        citation = SourceDocument(
            source_type="material",
            media_type="text/markdown",
            title="教材タイトル",
            excerpt="抜粋",
            material_id=material_id,
            page_number=3,
        )
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    TextDeltaEvent(content="回答"),
                    _completed(citations=(citation,)),
                ]
            )
        )
        src = next(e for e in _parse(chunks) if e["type"] == "source-document")
        assert src["title"] == "教材タイトル"
        assert src["materialId"] == str(material_id)
        assert src["pageNumber"] == 3
        # ドキュメントを知らないエンジンでは省略する。null を出すと、クライアントが「固定先不明
        # （利用不可）」と解釈して引用を開けなくなる
        assert "documentId" not in src
        assert "documentLocale" not in src

    async def test_教材の言語が分かる引用はdocumentLocaleを載せる(self) -> None:
        citation = SourceDocument(
            source_type="material",
            media_type="application/pdf",
            title="第8回 講義資料",
            excerpt="品質ゲート",
            material_id=uuid4(),
            page_number=37,
            document_locale="ja",
        )
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    _completed(citations=(citation,)),
                ]
            )
        )
        src = next(e for e in _parse(chunks) if e["type"] == "source-document")
        assert src["documentLocale"] == "ja"
        # 版（ドキュメント）は知らないので documentId は省略のまま
        assert "documentId" not in src

    async def test_file_citation_は_documentType_file_externalUrl_なし(self) -> None:
        """FileDocument の citation は documentType=file・externalUrl=null になる（#683）"""
        citation = SourceDocument(
            source_type="material",
            media_type="application/pdf",
            title="ファイル教材",
            excerpt="抜粋",
            material_id=uuid4(),
            document_type="file",
            source_uri="s3://bucket/materials/lecture-01.pdf",
        )
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    _completed(citations=(citation,)),
                ]
            )
        )
        src = next(e for e in _parse(chunks) if e["type"] == "source-document")
        assert src["documentType"] == "file"
        assert src.get("externalUrl") is None

    async def test_link_citation_は_documentType_link_externalUrl_あり(self) -> None:
        """HTTP(S) LinkDocument の citation は documentType=link・externalUrl 入りで送信される（#683）"""
        citation = SourceDocument(
            source_type="material",
            media_type="text/html",
            title="Notion ページ",
            excerpt="抜粋",
            material_id=uuid4(),
            document_type="link",
            source_uri="https://www.notion.so/page-id",
        )
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    _completed(citations=(citation,)),
                ]
            )
        )
        src = next(e for e in _parse(chunks) if e["type"] == "source-document")
        assert src["documentType"] == "link"
        assert src["externalUrl"] == "https://www.notion.so/page-id"

    async def test_非_HTTP_S_の_link_citation_は防御ガードで除外される(self) -> None:
        """document_type=link を主張するが非 HTTP(S) の不整合 citation は送信しない（#683 防御ガード）"""
        citation = SourceDocument(
            source_type="material",
            media_type="application/octet-stream",
            title="不整合な link",
            excerpt="抜粋",
            material_id=uuid4(),
            document_type="link",
            source_uri="s3://bucket/not-a-link.pdf",
        )
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    _completed(citations=(citation,)),
                ]
            )
        )
        types = [e["type"] for e in _parse(chunks)]
        assert "source-document" not in types

    async def test_text_delta_が無くても_text_start_end_を補完する(self) -> None:
        """citation のみ（delta 無し）でも text-start/text-end は出力される"""
        chunks = await _collect(
            _aiter([ThreadConfirmed(thread_id=ThreadId(value=uuid4())), _completed()])
        )
        types = [e["type"] for e in _parse(chunks)]
        assert "text-start" in types
        assert "text-end" in types


class TestReasoning:
    """推論イベント（思考本文の配信）"""

    async def test_推論の開始_本文_終了が契約イベントへ変換される(self) -> None:
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    ReasoningStartEvent(id="r1"),
                    ReasoningDeltaEvent(id="r1", delta="考えた内容"),
                    ReasoningEndEvent(id="r1"),
                    _completed(),
                ]
            )
        )

        events = _parse(chunks)
        reasoning = [e for e in events if str(e["type"]).startswith("reasoning-")]
        assert reasoning == [
            {"type": "reasoning-start", "id": "r1"},
            {"type": "reasoning-delta", "id": "r1", "delta": "考えた内容"},
            {"type": "reasoning-end", "id": "r1"},
        ]


class TestErrorSequence:
    async def test_エンジン例外時はエラーイベント列で閉じる(self) -> None:
        chunks = await _collect(
            _raising_aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    TextDeltaEvent(content="途中まで"),
                ],
                RuntimeError("boom"),
            )
        )
        events = _parse(chunks)
        assert [e["type"] for e in events] == [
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
        error = next(e for e in events if e["type"] == "error")
        assert error["errorCode"] == "internal_error"
        finish = next(e for e in events if e["type"] == "finish")
        assert finish["reason"] == "error"
        assert chunks[-1] == "data: [DONE]\n\n"

    async def test_usage_limit_exceeded_closes_stream_with_usage_limit_exceeded_error(
        self,
    ) -> None:
        """1リクエストのinput tokens上限超過時、新しいチャットの開始を促すコードで通知する（#1451）"""
        chunks = await _collect(
            _raising_aiter(
                [ThreadConfirmed(thread_id=ThreadId(value=uuid4()))],
                UsageLimitExceeded("Exceeded the per_request_input_tokens_limit of 250000"),
            )
        )
        events = _parse(chunks)
        error = next(e for e in events if e["type"] == "error")
        assert error["errorCode"] == "usage_limit_exceeded"
        finish = next(e for e in events if e["type"] == "finish")
        assert finish["reason"] == "error"

    async def test_non_per_request_usage_limit_exceeded_falls_back_to_internal_error(
        self,
    ) -> None:
        """request_limit等、per_request_input_tokens_limit以外が原因のUsageLimitExceededは
        「会話が長すぎる」という誤った案内をせず、既存のinternal_errorとして扱う（#1451）。
        """
        chunks = await _collect(
            _raising_aiter(
                [ThreadConfirmed(thread_id=ThreadId(value=uuid4()))],
                UsageLimitExceeded("The next request would exceed the request_limit of 10"),
            )
        )
        events = _parse(chunks)
        error = next(e for e in events if e["type"] == "error")
        assert error["errorCode"] == "internal_error"

    async def test_start前の例外でも契約を補完して閉じる(self) -> None:
        """ThreadConfirmed 到達前に例外が起きても start 以降を補完する"""
        chunks = await _collect(_raising_aiter([], RuntimeError("early boom")))
        types = [e["type"] for e in _parse(chunks)]
        assert types == [
            "start",
            "start-step",
            "text-start",
            "text-end",
            "finish-step",
            "error",
            "finish",
        ]


class TestSafetyFallback:
    async def test_StreamCompleted_なしで終了したら正常完了にせずエラーで閉じる(self) -> None:
        chunks = await _collect(_aiter([]))
        types = [e["type"] for e in _parse(chunks)]
        assert types == [
            "start",
            "start-step",
            "text-start",
            "text-end",
            "finish-step",
            "error",
            "finish",
        ]
        events = _parse(chunks)
        assert next(e for e in events if e["type"] == "error")["errorCode"] == "internal_error"
        assert next(e for e in events if e["type"] == "finish")["reason"] == "error"
        assert chunks[-1] == "data: [DONE]\n\n"

    async def test_永続化後に完了metadataを確定できなければ結果不明として閉じる(self) -> None:
        chunks = await _collect(
            _raising_aiter(
                [ThreadConfirmed(thread_id=ThreadId(value=uuid4()))],
                PersistenceResultUnconfirmedError("saved without completion metadata"),
            )
        )
        events = _parse(chunks)
        assert all(event["type"] != "data-sequence" for event in events)
        assert next(event for event in events if event["type"] == "error")["errorCode"] == (
            "save_result_unconfirmed"
        )
        assert next(event for event in events if event["type"] == "finish")["reason"] == "error"


class TestDataSequence:
    """バージョン分岐メタデータの配信（issue #113）

    送信直後のメッセージを編集・バージョン切替の対象にするために必要な値を、
    GET /v1/threads/{thread_id} の再取得なしでストリーム経路から返せることを検証する。
    """

    async def test_ツリー管理下の完了では_finish_step_の直前に_data_sequence_が_1_回流れる(
        self,
    ) -> None:
        me = SequenceId(value=uuid4())
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    TextDeltaEvent(content="こんにちは"),
                    _completed(sequence_id=me, sibling_sequence_ids=(me,)),
                ]
            )
        )

        types = [e["type"] for e in _parse(chunks)]
        assert types.count("data-sequence") == 1
        assert types[types.index("data-sequence") + 1] == "finish-step"

    async def test_siblingIndex_と_siblingCount_は兄弟列から導出される(self) -> None:
        me = SequenceId(value=uuid4())
        parent = SequenceId(value=uuid4())
        older = SequenceId(value=uuid4())
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    _completed(
                        sequence_id=me,
                        parent_sequence_id=parent,
                        sibling_sequence_ids=(older, me),
                    ),
                ]
            )
        )

        ds = next(e for e in _parse(chunks) if e["type"] == "data-sequence")
        assert ds["data"] == {
            "sequenceId": str(me.value),
            "parentSequenceId": str(parent.value),
            "siblingIndex": 1,
            "siblingCount": 2,
            "siblingIds": [str(older.value), str(me.value)],
        }

    async def test_第一階層は_parentSequenceId_が_null(self) -> None:
        me = SequenceId(value=uuid4())
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    _completed(sequence_id=me, sibling_sequence_ids=(me,)),
                ]
            )
        )

        ds = next(e for e in _parse(chunks) if e["type"] == "data-sequence")
        assert ds["data"]["parentSequenceId"] is None

    async def test_自分を含まない兄弟列は誤った位置を配信せずエラーで閉じる(self) -> None:
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    _completed(
                        sequence_id=SequenceId(value=uuid4()),
                        sibling_sequence_ids=(SequenceId(value=uuid4()),),
                    ),
                ]
            )
        )

        events = _parse(chunks)
        assert all(e["type"] != "data-sequence" for e in events)
        assert [e["type"] for e in events].count("text-start") == 1
        assert [e["type"] for e in events].count("text-end") == 1
        assert (
            next(e for e in events if e["type"] == "error")["errorCode"]
            == "save_result_unconfirmed"
        )
        assert next(e for e in events if e["type"] == "finish")["reason"] == "error"

    async def test_エラー終了では_data_sequence_を配信しない(self) -> None:
        chunks = await _collect(
            _raising_aiter(
                [ThreadConfirmed(thread_id=ThreadId(value=uuid4()))],
                RuntimeError("boom"),
            )
        )

        events = _parse(chunks)
        assert all(e["type"] != "data-sequence" for e in events)
        assert next(e for e in events if e["type"] == "finish")["reason"] == "error"


class TestWeeklyUsageLimitStop:
    """週次利用上限のターン内停止(StreamCompleted.stop_reason)のSSE表現(quri#1639)"""

    async def test_生成済み内容は保持しつつerrorイベントとfinish_reason_errorで閉じる(
        self,
    ) -> None:
        """実行中の呼び出しを打ち切ったのではなく次の呼び出しを開始しなかった結果のため、
        通常完了と同じ経路(StreamCompleted)を辿りつつ、finishの直前にerrorを挟む。"""
        thread_id = ThreadId(value=uuid4())
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=thread_id),
                    TextDeltaEvent(content="途中まで生成した回答"),
                    _completed(stop_reason=StreamStopReason.weekly_usage_limit_exceeded),
                ]
            )
        )

        events = _parse(chunks)
        assert [e["type"] for e in events] == [
            "start",
            "data-thread",
            "start-step",
            "text-start",
            "text-delta",
            "text-end",
            "data-sequence",
            "finish-step",
            "error",
            "finish",
        ]
        error = next(e for e in events if e["type"] == "error")
        assert error["errorCode"] == "weekly_usage_limit_exceeded"
        finish = next(e for e in events if e["type"] == "finish")
        assert finish["reason"] == "error"
        assert chunks[-1] == "data: [DONE]\n\n"

    async def test_data_sequenceが確定していれば配信する(self) -> None:
        """バージョン管理下の完了なら、途中停止でもsequenceIdをそのまま配信する。"""
        sequence_id = SequenceId(value=uuid4())
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    _completed(
                        sequence_id=sequence_id,
                        sibling_sequence_ids=(sequence_id,),
                        stop_reason=StreamStopReason.weekly_usage_limit_exceeded,
                    ),
                ]
            )
        )

        events = _parse(chunks)
        data_sequence = next(e for e in events if e["type"] == "data-sequence")
        assert data_sequence["data"]["sequenceId"] == str(sequence_id.value)
        # data-sequence は finish-step より前、error/finish より前に配信される
        types = [e["type"] for e in events]
        assert types.index("data-sequence") < types.index("finish-step")
        assert types.index("finish-step") < types.index("error")


class TestSourceDocumentDocumentIdentity:
    """source-document が引用元のドキュメントを表現できることを検証する。"""

    _BASE = {
        "type": "source-document",
        "sourceType": "material",
        "mediaType": "application/pdf",
        "title": "Lecture 1",
        "excerpt": "excerpt",
        "materialId": "44444444-4444-4444-4444-444444444444",
        "documentType": "file",
    }

    def test_ドキュメントを持つ引用を受け付ける(self) -> None:
        event = ChatStreamSourceDocument.model_validate(
            {
                **self._BASE,
                "documentId": "55555555-5555-5555-5555-555555555555",
                "documentLocale": "en",
            }
        )

        assert event.documentLocale == "en"
        assert str(event.documentId) == "55555555-5555-5555-5555-555555555555"

    def test_言語コードが2文字でなければ拒否する(self) -> None:
        with pytest.raises(ValidationError):
            ChatStreamSourceDocument.model_validate({**self._BASE, "documentLocale": "eng"})


class TestFigureDrawing:
    async def test_図を書いている合図を_data_figure_として本文の間に送る(self) -> None:
        chunks = await _collect(
            _aiter(
                [
                    ThreadConfirmed(thread_id=ThreadId(value=uuid4())),
                    TextDeltaEvent(content="前です。"),
                    FigureDrawingEvent(drawing=True),
                    FigureDrawingEvent(drawing=False),
                    TextDeltaEvent(content="後です。"),
                    _completed(),
                ]
            )
        )

        events = _parse(chunks)
        middle = [e for e in events if e["type"] in ("text-delta", "data-figure")]
        assert middle == [
            {"type": "text-delta", "id": _TEXT_PART_ID, "delta": "前です。"},
            {"type": "data-figure", "data": {"drawing": True}},
            {"type": "data-figure", "data": {"drawing": False}},
            {"type": "text-delta", "id": _TEXT_PART_ID, "delta": "後です。"},
        ]
