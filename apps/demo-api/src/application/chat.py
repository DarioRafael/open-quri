"""ChatUseCase - LLM チャットストリーミングユースケース"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol
from uuid import uuid4

from quri_chat_core.application.chat_engine import ChatEngine
from quri_chat_core.application.chat_stream_event import (
    ChatEvent,
    PersistenceResultUnconfirmedError,
    StreamCompleted,
    ThreadConfirmed,
)
from quri_chat_core.application.chat_stream_reducer import ChatStreamReducer
from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.entities.sequence import Sequence
from quri_chat_core.domain.entities.thread import Thread
from quri_chat_core.domain.errors import ThreadNotFoundError
from quri_chat_core.domain.thread_repository import ThreadRepository
from quri_chat_core.domain.value_objects.context_reference import ContextReference
from quri_chat_core.domain.value_objects.message_id import MessageId
from quri_chat_core.domain.value_objects.message_role import MessageRole
from quri_chat_core.domain.value_objects.parent_ref import (
    ParentRef,
    RootParent,
    SequenceParent,
)
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.domain.value_objects.scope import Scope
from quri_chat_core.domain.value_objects.sequence_id import SequenceId
from quri_chat_core.domain.value_objects.thread_id import ThreadId
from quri_chat_core.domain.value_objects.user_id import UserId

from src.application.catalog import ScopeResolver


@dataclass(frozen=True)
class ChatInput:
    """チャット入力データ"""

    user_sub: UserId
    thread_id: ThreadId | None
    message: str
    resolved_scope: ResolvedScope | None = None
    references: tuple[ContextReference, ...] = ()
    # メッセージ編集時に、新バージョンをどの親の下に付けるか（編集対象の親）。
    # None=アクティブパス末端を親とする通常送信。SequenceParent はその親→root を文脈に
    # 再生成（第二階層以降の編集）、RootParent は文脈なしで第一階層に作成（第一階層の編集）。
    parent: ParentRef | None = None
    # 学習者が選んだ画面の表示言語。質問の言語を決められないときの回答の言語に使う
    display_locale: str | None = None


class TraceRecorder(Protocol):
    """回答までの流れの記録（トレース）を、保存した会話の ID と結びつけて書き出す

    記録そのものはエンジンが答え終えたときに受け取る。begin から complete までが 1 回の質問。
    """

    def begin(self) -> None:
        """この質問の記録を受け取る準備をする"""
        ...

    def complete(self, *, thread_id: ThreadId, sequence_id: SequenceId) -> None:
        """受け取った記録に、保存した会話の ID を足して書き出す"""
        ...


class ChatUseCase:
    """LLM チャットストリーミングユースケース（認可チェック・宿題検出なし）

    matsuolab/quri の ChatUseCase からの簡略移植。
    削除したもの: user_sub 認可、homework_detector、course membership enforcement。
    TODO: マルチユーザー対応復帰時に認可チェーンを再実装する。
    """

    def __init__(
        self,
        repository: ThreadRepository,
        engine: ChatEngine,
        scope_resolver: ScopeResolver,
        trace_recorder: TraceRecorder | None = None,
    ):
        """
        Args:
            trace_recorder: 質問ごとに回答までの流れを書き出すときに渡す（QURI_TRACE=1）
        """
        self._repository = repository
        self._engine = engine
        self._scope_resolver = scope_resolver
        self._trace_recorder = trace_recorder

    async def resolve_scope(self, scope: Scope | None) -> ResolvedScope | None:
        """スコープ slug を人間が読める名前に解決する"""
        return await self._scope_resolver.resolve_scope(scope)

    async def execute(
        self,
        input_data: ChatInput,
        *,
        assistant_message_id: MessageId,
    ) -> AsyncIterator[ChatEvent]:
        """チャットストリーミングを実行する。

        イベント順序は ThreadConfirmed → delta* → StreamCompleted。
        delta はリアルタイム配信し、DB保存はストリーミング完了後に行う。

        Args:
            input_data: チャット入力データ（resolved_scopeを含む）
            assistant_message_id: SSE start.messageIdからDBまで貫通させるassistant UUID

        Yields:
            ChatEvent: ThreadConfirmed → delta* → StreamCompleted

        Raises:
            ThreadNotFoundError: thread_idが存在しない、または``SequenceParent``の親が
                不在・別スレッドの場合。HTTP 404はpresentationの事前検証が返し、
                ここは非HTTP呼び出し元への防御となる。永続化前なので部分保存は起きない。
        """
        # 1. スレッド取得または新規作成
        thread: Thread
        if input_data.thread_id is None:
            title = self._generate_title(input_data.message)
            scope = input_data.resolved_scope.to_scope() if input_data.resolved_scope else None
            thread = await self._repository.create_thread(
                user_sub=input_data.user_sub,
                title=title,
                scope=scope,
            )
            history: tuple[Message, ...] = ()
        else:
            found = await self._repository.get_thread_by_external_id(
                input_data.thread_id, user_sub=input_data.user_sub
            )
            if found is None:
                raise ThreadNotFoundError(input_data.thread_id)
            thread = found
            history = await self._build_history(thread, input_data)

        # 2. ThreadConfirmed イベントを先行配信
        yield ThreadConfirmed(thread_id=thread.id)

        # 3. LLM ストリーミング応答を ChatEvent へ再構成しつつ集約（chat-core の共有 reducer）
        reducer = ChatStreamReducer()
        if self._trace_recorder is not None:
            self._trace_recorder.begin()
        async for event in reducer.reduce(
            self._engine.stream_response(
                input_data.message,
                history,
                resolved_scope=input_data.resolved_scope,
                response_locale=input_data.display_locale,
            )
        ):
            yield event

        # 4. ストリーミング完了後に DB 永続化（app 固有のトランザクション）
        now = datetime.now(UTC)
        # SQLite は gen_random_uuid 非対応のため全メッセージ事前採番
        user_message = Message(
            id=MessageId(value=uuid4()),
            role=MessageRole.USER,
            content=input_data.message,
            sent_at=now,
            references=input_data.references,
        )
        assistant_message = Message(
            id=assistant_message_id,
            role=MessageRole.ASSISTANT,
            content=reducer.full_response,
            sent_at=now,
            citations=reducer.citations,
        )
        sequence = await self._repository.add_sequence_with_messages(
            thread_external_id=thread.id,
            messages=(user_message, assistant_message),
            trace=reducer.build_trace(),
            parent=input_data.parent,
        )
        if self._trace_recorder is not None:
            self._trace_recorder.complete(thread_id=thread.id, sequence_id=sequence.id)
        try:
            if sequence.sibling_ids is None:
                raise ValueError("Saved sequence is missing sibling metadata")

            # 5. 完了イベント。作成した sequence の分岐メタデータを載せ、クライアントが
            # スレッド詳細を取り直さずに編集・バージョン切替を始められるようにする。
            completed = StreamCompleted(
                message_id=sequence.messages[1].id,
                sequence_id=sequence.id,
                citations=reducer.citations,
                parent_sequence_id=sequence.parent_sequence_id,
                sibling_sequence_ids=sequence.sibling_ids,
            )
        except Exception as exc:
            raise PersistenceResultUnconfirmedError(
                "Saved chat sequence could not be represented as a completion event"
            ) from exc
        yield completed

    def _generate_title(self, message: str, max_length: int = 50) -> str:
        """メッセージからスレッドタイトルを生成する"""
        if len(message) <= max_length:
            return message
        return message[:max_length] + "..."

    async def _build_history(self, thread: Thread, input_data: ChatInput) -> tuple[Message, ...]:
        """今回の応答生成に使う履歴を組み立てる。

        通常送信は表示中のアクティブパス。編集（parent 指定）は「編集対象の親→root」で組む。
        アクティブパスで組むと、編集で置き換えるはずの往復まで文脈に含めてしまう。
        """
        if isinstance(input_data.parent, SequenceParent):
            ancestors = await self._repository.get_ancestor_path(
                thread.id, input_data.parent.sequence_id, input_data.user_sub
            )
            if ancestors is None:
                raise ThreadNotFoundError(thread.id)
            return self._extract_history_from_sequences(ancestors)
        if isinstance(input_data.parent, RootParent):
            return ()
        return self._extract_history_from_sequences(thread.sequences)

    def _extract_history_from_sequences(
        self, sequences: tuple[Sequence, ...]
    ) -> tuple[Message, ...]:
        """sequence 列の全メッセージを sent_at 昇順で1本の履歴に平坦化する"""
        messages: list[Message] = []
        for sequence in sequences:
            messages.extend(sequence.messages)
        return tuple(sorted(messages, key=lambda m: m.sent_at))
