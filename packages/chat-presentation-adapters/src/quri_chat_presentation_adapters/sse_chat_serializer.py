"""ChatEvent → SSE 契約ペイロードのシリアライザ

ChatUseCase が yield する ChatEvent ストリームを、受講者向け契約（py_models）の
ChatStream* イベントへマッピングし、`data: {json}\\n\\n` 形式の SSE 文字列として整形する。

outbound presentation adapter。auth・storage・ルート配線は各アプリの
プレゼンテーション層に残し、ドメイン／イベント → SSE 公開契約の変換のみをここに集約する
（learning-app に接続する複数サーバ間でのドリフトを防ぐため）。

イベント順序（契約）:
    start → data-thread → start-step → (reasoning-start/delta/end・tool・text-delta・data-figure)* →
    text-end → source-document* → data-sequence → finish-step → finish → [DONE]
"""

import logging
from collections.abc import AsyncIterator, Iterator

from pydantic import AnyUrl, BaseModel
from pydantic_ai.exceptions import ModelHTTPError, UsageLimitExceeded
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
    ToolInputAvailableEvent,
    ToolInputStartEvent,
    ToolOutputAvailableEvent,
)

from quri_chat_presentation_adapters.sse_models import (
    ChatStreamDataFigure,
    ChatStreamDataSequence,
    ChatStreamDataThread,
    ChatStreamError,
    ChatStreamFinish,
    ChatStreamFinishStep,
    ChatStreamReasoningDelta,
    ChatStreamReasoningEnd,
    ChatStreamReasoningStart,
    ChatStreamSourceDocument,
    ChatStreamStart,
    ChatStreamStartStep,
    ChatStreamTextDelta,
    ChatStreamTextEnd,
    ChatStreamTextStart,
    ChatStreamToolInputAvailable,
    ChatStreamToolInputStart,
    ChatStreamToolOutputAvailable,
    DataFigurePayload,
    DataSequencePayload,
    DataThreadPayload,
    DocumentType,
    FinishReason,
    SourceType,
    StreamErrorCode,
)

logger = logging.getLogger(__name__)

__all__ = ["serialize_chat_stream"]


def _sse_event(event: BaseModel, *, exclude_unset: bool = False) -> str:
    return f"data: {event.model_dump_json(exclude_unset=exclude_unset)}\n\n"


def _emit_error_and_close(
    started: bool,
    text_started: bool,
    text_ended: bool,
    message_id: str,
    text_part_id: str,
    error_code: StreamErrorCode,
    error_text: str,
) -> Iterator[str]:
    """エラー発生時に必要な SSE イベントを補完してストリームを閉じる"""
    if not started:
        yield _sse_event(ChatStreamStart(type="start", messageId=message_id))
        yield _sse_event(ChatStreamStartStep(type="start-step"))
    if not text_started:
        yield _sse_event(ChatStreamTextStart(type="text-start", id=text_part_id))
    if not text_ended:
        yield _sse_event(ChatStreamTextEnd(type="text-end", id=text_part_id))
    yield _sse_event(ChatStreamFinishStep(type="finish-step"))
    yield _sse_event(ChatStreamError(type="error", errorCode=error_code, errorText=error_text))
    yield _sse_event(ChatStreamFinish(type="finish", reason=FinishReason.error))
    yield "data: [DONE]\n\n"


async def serialize_chat_stream(
    events: AsyncIterator[ChatEvent],
    *,
    message_id: str,
    text_part_id: str,
    request_token: str,
) -> AsyncIterator[str]:
    """ChatEvent ストリームを SSE 文字列ストリームへ変換する。

    Args:
        events: ChatUseCase.execute() が返す ChatEvent の非同期イテレータ
        message_id: SSE `start` の messageId（assistant メッセージ UUID）
        text_part_id: text-start / text-delta / text-end を結ぶ part ID
        request_token: data-thread ペイロードに載せるリクエストトークン

    Yields:
        `data: {json}\\n\\n` 形式の SSE 文字列（終端は `data: [DONE]\\n\\n`）
    """
    started = False
    text_started = False
    text_ended = False
    completed = False
    persistence_completed = False
    try:
        async for event in events:
            match event:
                case ThreadConfirmed(thread_id=tid):
                    yield _sse_event(ChatStreamStart(type="start", messageId=message_id))
                    yield _sse_event(
                        ChatStreamDataThread(
                            type="data-thread",
                            data=DataThreadPayload(
                                threadId=str(tid.value),
                                requestToken=request_token,
                            ),
                        )
                    )
                    yield _sse_event(ChatStreamStartStep(type="start-step"))
                    started = True
                case ReasoningStartEvent(id=rid):
                    yield _sse_event(ChatStreamReasoningStart(type="reasoning-start", id=rid))
                case ReasoningDeltaEvent(id=rid, delta=delta):
                    yield _sse_event(
                        ChatStreamReasoningDelta(type="reasoning-delta", id=rid, delta=delta)
                    )
                case ReasoningEndEvent(id=rid):
                    yield _sse_event(ChatStreamReasoningEnd(type="reasoning-end", id=rid))
                case ToolInputStartEvent(tool_call_id=tc_id, tool_name=name):
                    yield _sse_event(
                        ChatStreamToolInputStart(
                            type="tool-input-start",
                            toolCallId=tc_id,
                            toolName=name,
                        )
                    )
                case ToolInputAvailableEvent(tool_call_id=tc_id, tool_name=name, input=inp):
                    yield _sse_event(
                        ChatStreamToolInputAvailable(
                            type="tool-input-available",
                            toolCallId=tc_id,
                            toolName=name,
                            input=inp,
                        )
                    )
                case ToolOutputAvailableEvent(tool_call_id=tc_id, output=out):
                    yield _sse_event(
                        ChatStreamToolOutputAvailable(
                            type="tool-output-available",
                            toolCallId=tc_id,
                            output=out,
                        )
                    )
                case FigureDrawingEvent(drawing=drawing):
                    yield _sse_event(
                        ChatStreamDataFigure(
                            type="data-figure", data=DataFigurePayload(drawing=drawing)
                        )
                    )
                case TextDeltaEvent(content=delta):
                    if not text_started:
                        yield _sse_event(ChatStreamTextStart(type="text-start", id=text_part_id))
                        text_started = True
                    yield _sse_event(
                        ChatStreamTextDelta(type="text-delta", id=text_part_id, delta=delta)
                    )
                case StreamCompleted(
                    sequence_id=sequence_id,
                    citations=citations,
                    parent_sequence_id=parent_sequence_id,
                    sibling_sequence_ids=sibling_sequence_ids,
                    stop_reason=stop_reason,
                ):
                    persistence_completed = True
                    if not text_started:
                        text_started = True
                        yield _sse_event(ChatStreamTextStart(type="text-start", id=text_part_id))
                    text_ended = True
                    yield _sse_event(ChatStreamTextEnd(type="text-end", id=text_part_id))
                    for src_doc in citations:
                        # 防御的ガード: document_type=link かつ非 HTTP(S) の不整合な SourceDocument は
                        # 送信しない。現在のエンジンは非 HTTP(S) を "file" と推定するため通常は発火しないが、
                        # link を主張する citation には必ず HTTP(S) の external_url が伴う不変条件を守る。
                        # 非 HTTP(S) LinkDocument の AC4 除外を materials に基づき権威的に行うのは
                        # 履歴取得 (GET /v1/threads/{id}) 側。
                        if src_doc.document_type == "link" and not src_doc.is_external_link():
                            continue
                        external_url = src_doc.external_url()
                        # 教材の言語だけ分かるエンジンでは documentLocale のみ載せる（documentId は省略）
                        locale_field = (
                            {"documentLocale": src_doc.document_locale}
                            if src_doc.document_locale is not None
                            else {}
                        )
                        yield _sse_event(
                            ChatStreamSourceDocument(
                                type="source-document",
                                sourceType=SourceType(src_doc.source_type),
                                mediaType=src_doc.media_type,
                                title=src_doc.title,
                                excerpt=src_doc.excerpt,
                                materialId=src_doc.material_id,
                                documentType=DocumentType(src_doc.document_type),
                                externalUrl=AnyUrl(external_url) if external_url else None,
                                pageNumber=src_doc.page_number,
                                **locale_field,
                            ),
                            # ドキュメント（documentId / documentLocale）を知らないエンジンでは未指定のまま省略する。
                            # null を出すと、クライアントが「固定先不明」と解釈して引用を開けなくなる
                            exclude_unset=True,
                        )
                    yield _sse_event(
                        ChatStreamDataSequence(
                            type="data-sequence",
                            data=DataSequencePayload(
                                sequenceId=sequence_id.value,
                                parentSequenceId=(
                                    parent_sequence_id.value
                                    if parent_sequence_id is not None
                                    else None
                                ),
                                # 自分を含まない兄弟列をガードして配信見送りにはしない（誤った n / m より検知を優先）
                                siblingIndex=sibling_sequence_ids.index(sequence_id),
                                siblingCount=len(sibling_sequence_ids),
                                siblingIds=[sibling.value for sibling in sibling_sequence_ids],
                            ),
                        )
                    )
                    yield _sse_event(ChatStreamFinishStep(type="finish-step"))
                    if stop_reason is StreamStopReason.weekly_usage_limit_exceeded:
                        # 週次利用上限のターン内停止（quri#1639）。既に生成・永続化済みの
                        # 内容（citations/data-sequence）はそのまま配信したうえで、
                        # 続きを生成しなかったことをエラーとして知らせる。実行中の呼び出しを
                        # 打ち切ったのではなく、次の呼び出しを開始しなかった結果であり、
                        # 契約上は通常完了(StreamCompleted)と同じ経路を辿る点が
                        # ModelHTTPError 等の例外系エラーと異なる。
                        yield _sse_event(
                            ChatStreamError(
                                type="error",
                                errorCode=StreamErrorCode.weekly_usage_limit_exceeded,
                                errorText="Weekly usage limit reached before the next model call.",
                            )
                        )
                        yield _sse_event(ChatStreamFinish(type="finish", reason=FinishReason.error))
                    else:
                        yield _sse_event(ChatStreamFinish(type="finish", reason=FinishReason.stop))
                    completed = True
                    yield "data: [DONE]\n\n"
    except PersistenceResultUnconfirmedError:
        logger.exception("永続化後の完了metadata確定に失敗しました")
        for chunk in _emit_error_and_close(
            started,
            text_started,
            text_ended,
            message_id,
            text_part_id,
            StreamErrorCode.save_result_unconfirmed,
            "The chat was saved, but its completion metadata could not be confirmed.",
        ):
            yield chunk
        return
    except ModelHTTPError as e:
        logger.exception("LLM API エラー: status_code=%s, body=%s", e.status_code, e.body)
        for chunk in _emit_error_and_close(
            started,
            text_started,
            text_ended,
            message_id,
            text_part_id,
            StreamErrorCode.generation_failed,
            "Failed to generate response from the language model.",
        ):
            yield chunk
        return
    except UsageLimitExceeded as e:
        # UsageLimitExceededはUsageLimitsの全項目（request_limit・input_tokens_limit(累積)・
        # tool_calls_limit等）共通の例外型のため、メッセージで区別する。会話履歴が肥大化し
        # 1リクエストのinput tokensがper_request_input_tokens_limitを超えた場合のみ、次ターン
        # 以降も必ず再発するため、リトライではなく新しいチャットの開始を促す（#1451）。
        # それ以外（暴走ループ抑止のrequest_limit等）は一時的な失敗として扱う。
        if "per_request_input_tokens_limit" in str(e):
            logger.warning("Per-request input tokens limit exceeded: %s", e)
            for chunk in _emit_error_and_close(
                started,
                text_started,
                text_ended,
                message_id,
                text_part_id,
                StreamErrorCode.usage_limit_exceeded,
                "This conversation has grown too long to continue in a single request.",
            ):
                yield chunk
            return
        logger.exception("Usage limit exceeded: %s", e)
        for chunk in _emit_error_and_close(
            started,
            text_started,
            text_ended,
            message_id,
            text_part_id,
            StreamErrorCode.internal_error,
            "An unexpected error occurred.",
        ):
            yield chunk
        return
    except Exception:
        logger.exception("ストリーミング中に予期しないエラーが発生しました")
        for chunk in _emit_error_and_close(
            started,
            text_started,
            text_ended,
            message_id,
            text_part_id,
            (
                StreamErrorCode.save_result_unconfirmed
                if persistence_completed
                else StreamErrorCode.internal_error
            ),
            "An unexpected error occurred.",
        ):
            yield chunk
        return

    # StreamCompleted なしの終了は永続化成功を確認できないため、正常完了に補完しない。
    if not completed:
        for chunk in _emit_error_and_close(
            started,
            text_started,
            text_ended,
            message_id,
            text_part_id,
            StreamErrorCode.internal_error,
            "The chat stream ended before persistence completed.",
        ):
            yield chunk
