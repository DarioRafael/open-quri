"""SqliteThreadRepository - SQLite による ThreadRepository 実装"""

import asyncio
import json
import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from threading import Lock
from typing import Any, TypeVar, override
from uuid import UUID, uuid4

from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.entities.sequence import Sequence
from quri_chat_core.domain.entities.thread import Thread
from quri_chat_core.domain.errors import (
    CorruptMessageDataError,
    CorruptTraceDataError,
    MessageNotFoundError,
    ThreadCreationFailedError,
    ThreadNotFoundError,
)
from quri_chat_core.domain.thread_repository import ThreadRepository
from quri_chat_core.domain.thread_summary import ThreadSummary
from quri_chat_core.domain.trace.trace import Trace
from quri_chat_core.domain.trace.trace_id import TraceId
from quri_chat_core.domain.trace.trace_step import ThoughtStep, ToolCallStep
from quri_chat_core.domain.trace.trace_step import TraceStep as DomainTraceStep
from quri_chat_core.domain.trace.trace_step_id import TraceStepId
from quri_chat_core.domain.value_objects.context_reference import (
    ContextReference,
    MaterialReference,
    ProbingResultReference,
)
from quri_chat_core.domain.value_objects.message_feedback_type import MessageFeedbackType
from quri_chat_core.domain.value_objects.message_id import MessageId
from quri_chat_core.domain.value_objects.message_role import MessageRole
from quri_chat_core.domain.value_objects.parent_ref import (
    ParentRef,
    SequenceParent,
)
from quri_chat_core.domain.value_objects.scope import CourseScope, LectureScope, Scope
from quri_chat_core.domain.value_objects.sequence_id import SequenceId
from quri_chat_core.domain.value_objects.sequence_type import SequenceType
from quri_chat_core.domain.value_objects.source_document import SourceDocument
from quri_chat_core.domain.value_objects.thread_id import ThreadId
from quri_chat_core.domain.value_objects.user_id import UserId

Result = TypeVar("Result")

# ──────────────────────────────────────────────────────
# Datetime helpers
# ──────────────────────────────────────────────────────


def _now_str() -> str:
    return datetime.now(UTC).isoformat()


def _parse_dt(s: str) -> datetime:
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


# ──────────────────────────────────────────────────────
# Scope JSON helpers
# ──────────────────────────────────────────────────────


def _scope_to_json(scope: Scope | None) -> str | None:
    if scope is None:
        return None
    if isinstance(scope, CourseScope):
        return json.dumps({"type": "course", "course_slug": scope.course_slug})
    return json.dumps(
        {
            "type": "lecture",
            "course_slug": scope.course_slug,
            "lecture_slug": scope.lecture_slug,
        }
    )


def _json_to_scope(s: str | None) -> Scope | None:
    if s is None:
        return None
    data = json.loads(s)
    if data.get("type") == "course":
        return CourseScope(course_slug=data["course_slug"])
    if data.get("type") == "lecture":
        return LectureScope(course_slug=data["course_slug"], lecture_slug=data["lecture_slug"])
    return None


# ──────────────────────────────────────────────────────
# Citations / References JSON helpers
# ──────────────────────────────────────────────────────


def _citations_to_json(citations: tuple[SourceDocument, ...]) -> str | None:
    """SourceDocument タプルを JSON 文字列に変換する。

    安定したフィールドのみ永続化する: source_type, media_type, title, excerpt,
    material_id, page_number, document_locale。document_type / source_uri は永続化せず、読み取り時は
    SourceDocument のデフォルト（file / 空文字）に戻る（matsuolab/quri #683 と同方針）。
    """
    if not citations:
        return None
    return json.dumps(
        [
            {
                "source_type": c.source_type,
                "media_type": c.media_type,
                "title": c.title,
                "excerpt": c.excerpt,
                "material_id": str(c.material_id),
                "page_number": c.page_number,
                "document_locale": c.document_locale,
            }
            for c in citations
        ]
    )


def _json_to_citations(s: str | None, message_id: UUID) -> tuple[SourceDocument, ...]:
    """JSON 文字列を SourceDocument タプルへ復元する。

    document_type / source_uri は永続化されていないため SourceDocument のデフォルト値
    （file / 空文字）に戻る。旧形式に document_type / source_uri が含まれていても無視する。
    """
    if s is None:
        return ()
    try:
        data = json.loads(s)
        return tuple(
            SourceDocument(
                source_type=item["source_type"],
                media_type=item["media_type"],
                title=item["title"],
                excerpt=item["excerpt"],
                material_id=UUID(item["material_id"]),
                page_number=item.get("page_number"),
                document_locale=item.get("document_locale"),
            )
            for item in data
        )
    except (KeyError, TypeError, ValueError) as e:
        raise CorruptMessageDataError(
            MessageId(value=message_id), f"citations JSON のパースに失敗: {e}"
        ) from e


def _references_to_json(references: tuple[ContextReference, ...]) -> str | None:
    if not references:
        return None
    rows: list[dict[str, Any]] = []
    for ref in references:
        if isinstance(ref, MaterialReference):
            rows.append({"type": "material", "material_id": str(ref.material_id)})
        else:
            rows.append(
                {
                    "type": "probing_result",
                    "probing_result_id": str(ref.probing_result_id),
                }
            )
    return json.dumps(rows)


def _json_to_references(s: str | None) -> tuple[ContextReference, ...]:
    if s is None:
        return ()
    data = json.loads(s)
    refs: list[ContextReference] = []
    for item in data:
        if item.get("type") == "material":
            refs.append(MaterialReference(material_id=UUID(item["material_id"])))
        elif item.get("type") == "probing_result":
            refs.append(ProbingResultReference(probing_result_id=UUID(item["probing_result_id"])))
    return tuple(refs)


# ──────────────────────────────────────────────────────
# Trace JSON helpers (matsuolab/quri の infra/repositories/thread_repository.py と同形式)
# ──────────────────────────────────────────────────────


def _trace_to_json(trace: Trace | None) -> str | None:
    if trace is None:
        return None
    steps: list[dict[str, Any]] = []
    for step in trace.steps:
        if isinstance(step, ThoughtStep):
            steps.append({"type": "thought", "id": str(step.id.value), "content": step.content})
        elif isinstance(step, ToolCallStep):
            steps.append(
                {
                    "type": "tool_call",
                    "id": str(step.id.value),
                    "tool_call_id": step.tool_call_id,
                    "tool_name": step.tool_name,
                    "input": step.input,
                    "output": step.output,
                }
            )
    return json.dumps(steps)


def _json_to_trace(s: str | None, sequence_id: UUID) -> Trace | None:
    if s is None:
        return None
    try:
        data = json.loads(s)
        steps: list[DomainTraceStep] = []
        for item in data:
            step_type = item["type"]
            step_id = TraceStepId(value=UUID(item["id"]))
            if step_type == "thought":
                steps.append(ThoughtStep(id=step_id, content=item["content"]))
            elif step_type == "tool_call":
                steps.append(
                    ToolCallStep(
                        id=step_id,
                        tool_call_id=item["tool_call_id"],
                        tool_name=item["tool_name"],
                        input=item.get("input", {}),
                        output=item.get("output", {}),
                    )
                )
            else:
                raise CorruptTraceDataError(
                    SequenceId(value=sequence_id), f"未知の trace step type: {step_type!r}"
                )
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise CorruptTraceDataError(
            SequenceId(value=sequence_id), f"trace_steps JSON のパースに失敗: {e}"
        ) from e
    if not steps:
        return None
    return Trace(id=TraceId(value=sequence_id), steps=tuple(steps))


# ──────────────────────────────────────────────────────
# Repository implementation
# ──────────────────────────────────────────────────────


class SqliteThreadRepository(ThreadRepository):
    """ThreadRepository Protocol の SQLite 実装。

    単一ユーザー向けのため user_sub は受け取るが無視する。
    TODO: マルチユーザー対応復帰時に user_sub チェーンを再実装する。
    """

    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn
        self._connection_lock = Lock()

    async def _run(self, operation: Callable[..., Result], *args: Any) -> Result:
        return await asyncio.to_thread(self._run_locked, operation, *args)

    def _run_locked(self, operation: Callable[..., Result], *args: Any) -> Result:
        with self._connection_lock:
            return operation(*args)

    # ──────────────────────────────────────────────────────
    # ThreadRepository Protocol メソッド (async → to_thread)
    # ──────────────────────────────────────────────────────

    @override
    async def create_thread(
        self, user_sub: UserId, title: str, scope: Scope | None = None
    ) -> Thread:
        return await self._run(self._create_thread_sync, title, scope)

    @override
    async def get_thread_by_external_id(
        self, external_id: ThreadId, user_sub: UserId
    ) -> Thread | None:
        return await self._run(self._get_thread_sync, external_id.value)

    @override
    async def list_threads_by_user(
        self, user_sub: UserId, limit: int | None = None
    ) -> tuple[ThreadSummary, ...]:
        return await self._run(self._list_threads_sync, limit)

    @override
    async def add_sequence_with_messages(
        self,
        thread_external_id: ThreadId,
        messages: tuple[Message, ...],
        trace: Trace | None = None,
        parent: ParentRef | None = None,
    ) -> Sequence:
        return await self._run(
            self._add_sequence_sync,
            thread_external_id.value,
            messages,
            trace,
            parent,
        )

    @override
    async def get_ancestor_path(
        self, thread_external_id: ThreadId, sequence_id: SequenceId, user_sub: UserId
    ) -> tuple[Sequence, ...] | None:
        return await self._run(
            self._get_ancestor_path_sync, thread_external_id.value, sequence_id.value
        )

    @override
    async def set_active_sequence(
        self, thread_external_id: ThreadId, sequence_id: SequenceId, user_sub: UserId
    ) -> None:
        return await self._run(
            self._set_active_sequence_sync, thread_external_id.value, sequence_id.value
        )

    @override
    async def update_thread_scope(
        self, external_id: ThreadId, user_sub: UserId, scope: Scope | None
    ) -> None:
        return await self.update_thread(external_id, user_sub, scope=scope, update_scope=True)

    @override
    async def update_thread(
        self,
        external_id: ThreadId,
        user_sub: UserId,
        *,
        scope: Scope | None = None,
        update_scope: bool = False,
        title: str | None = None,
    ) -> None:
        return await self._run(
            self._update_thread_sync,
            external_id.value,
            scope,
            update_scope,
            title,
        )

    @override
    async def get_message_owned_by(
        self, message_external_id: MessageId, user_sub: UserId
    ) -> Message | None:
        return await self._run(self._get_message_sync, message_external_id.value)

    @override
    async def save_message(self, message: Message, user_sub: UserId) -> None:
        return await self._run(self._save_message_sync, message)

    # ──────────────────────────────────────────────────────
    # User settings (Protocol 外 — presentation から直接呼び出し)
    # ──────────────────────────────────────────────────────

    async def get_display_locale(self) -> str:
        """display_locale を返す（デフォルト 'ja'）"""
        return await self._run(self._get_display_locale_sync)

    async def set_display_locale(self, locale: str) -> None:
        return await self._run(self._set_display_locale_sync, locale)

    # ──────────────────────────────────────────────────────
    # Sync implementation
    # ──────────────────────────────────────────────────────

    def _create_thread_sync(self, title: str, scope: Scope | None) -> Thread:
        now = _now_str()
        external_id = str(uuid4())
        self._conn.execute(
            "INSERT INTO threads (external_id, title, scope, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (external_id, title, _scope_to_json(scope), now, now),
        )
        self._conn.commit()
        return Thread(
            id=ThreadId(value=UUID(external_id)),
            title=title,
            scope=scope,
            started_at=_parse_dt(now),
            last_message_at=None,
            sequences=(),
        )

    def _get_thread_sync(self, external_id: UUID) -> Thread | None:
        thread_row = self._conn.execute(
            "SELECT id, external_id, title, scope, created_at, current_leaf_sequence_id "
            "FROM threads WHERE external_id = ?",
            (str(external_id),),
        ).fetchone()
        if thread_row is None:
            return None

        thread_internal_id = thread_row["id"]
        current_leaf_internal = thread_row["current_leaf_sequence_id"]

        if current_leaf_internal is None:
            return Thread(
                id=ThreadId(value=UUID(thread_row["external_id"])),
                title=thread_row["title"],
                scope=_json_to_scope(thread_row["scope"]),
                started_at=_parse_dt(thread_row["created_at"]),
                last_message_at=None,
                sequences=(),
                current_leaf_sequence_id=None,
            )

        # スレッド内の全 sequence を created_at, id 昇順で取得（兄弟順の安定基準）
        seq_rows = self._conn.execute(
            "SELECT id, external_id, parent_sequence_id, trace_steps "
            "FROM sequences WHERE thread_id = ? ORDER BY created_at ASC, id ASC",
            (thread_internal_id,),
        ).fetchall()
        seq_by_internal = {row["id"]: row for row in seq_rows}
        ext_by_internal = {row["id"]: UUID(row["external_id"]) for row in seq_rows}
        messages_by_seq = self._messages_by_sequence(thread_internal_id)

        last_message_at: datetime | None = None
        for msgs in messages_by_seq.values():
            for msg in msgs:
                if last_message_at is None or msg.sent_at > last_message_at:
                    last_message_at = msg.sent_at

        def _trace(internal_id: int) -> Trace | None:
            return _json_to_trace(
                seq_by_internal[internal_id]["trace_steps"], ext_by_internal[internal_id]
            )

        path_internal: list[int] = []
        node: int | None = current_leaf_internal
        while node is not None and node in seq_by_internal:
            path_internal.append(node)
            node = seq_by_internal[node]["parent_sequence_id"]
        path_internal.reverse()

        sibling_groups: dict[int | None, list[int]] = {}
        for row in seq_rows:
            sibling_groups.setdefault(row["parent_sequence_id"], []).append(row["id"])

        path_sequences: list[Sequence] = []
        for internal_id in path_internal:
            parent_internal = seq_by_internal[internal_id]["parent_sequence_id"]
            group = sibling_groups[parent_internal]
            parent_external = (
                ext_by_internal[parent_internal] if parent_internal is not None else None
            )
            path_sequences.append(
                Sequence(
                    id=SequenceId(value=ext_by_internal[internal_id]),
                    type=SequenceType.LEARNER_QUESTION,
                    messages=tuple(messages_by_seq.get(internal_id, [])),
                    trace=_trace(internal_id),
                    parent_sequence_id=(
                        SequenceId(value=parent_external) if parent_external is not None else None
                    ),
                    sibling_index=group.index(internal_id),
                    sibling_count=len(group),
                    sibling_ids=tuple(SequenceId(value=ext_by_internal[g]) for g in group),
                )
            )
        sequences = tuple(path_sequences)
        current_leaf_external = ext_by_internal.get(current_leaf_internal)

        return Thread(
            id=ThreadId(value=UUID(thread_row["external_id"])),
            title=thread_row["title"],
            scope=_json_to_scope(thread_row["scope"]),
            started_at=_parse_dt(thread_row["created_at"]),
            last_message_at=last_message_at,
            sequences=sequences,
            current_leaf_sequence_id=(
                SequenceId(value=current_leaf_external)
                if current_leaf_external is not None
                else None
            ),
        )

    def _get_ancestor_path_sync(
        self, thread_external_id: UUID, sequence_id: UUID
    ) -> tuple[Sequence, ...] | None:
        thread_row = self._conn.execute(
            "SELECT id FROM threads WHERE external_id = ?", (str(thread_external_id),)
        ).fetchone()
        if thread_row is None:
            return None
        thread_internal_id = thread_row["id"]

        seq_rows = self._conn.execute(
            "SELECT id, external_id, parent_sequence_id, trace_steps "
            "FROM sequences WHERE thread_id = ?",
            (thread_internal_id,),
        ).fetchall()
        seq_by_internal = {row["id"]: row for row in seq_rows}
        ext_by_internal = {row["id"]: UUID(row["external_id"]) for row in seq_rows}
        internal_by_ext = {UUID(row["external_id"]): row["id"] for row in seq_rows}

        start_internal = internal_by_ext.get(sequence_id)
        if start_internal is None:
            return None  # 存在しない / 別スレッド（存在隠蔽）

        messages_by_seq = self._messages_by_sequence(thread_internal_id)

        path_internal: list[int] = []
        node: int | None = start_internal
        while node is not None and node in seq_by_internal:
            path_internal.append(node)
            node = seq_by_internal[node]["parent_sequence_id"]
        path_internal.reverse()  # root 先頭

        return tuple(
            Sequence(
                id=SequenceId(value=ext_by_internal[internal_id]),
                type=SequenceType.LEARNER_QUESTION,
                messages=tuple(messages_by_seq.get(internal_id, [])),
                trace=_json_to_trace(
                    seq_by_internal[internal_id]["trace_steps"], ext_by_internal[internal_id]
                ),
                parent_sequence_id=(
                    SequenceId(
                        value=ext_by_internal[seq_by_internal[internal_id]["parent_sequence_id"]]
                    )
                    if seq_by_internal[internal_id]["parent_sequence_id"] is not None
                    else None
                ),
            )
            for internal_id in path_internal
        )

    def _set_active_sequence_sync(self, thread_external_id: UUID, sequence_id: UUID) -> None:
        with self._conn:  # BEGIN / COMMIT / ROLLBACK
            thread_row = self._conn.execute(
                "SELECT id FROM threads WHERE external_id = ?",
                (str(thread_external_id),),
            ).fetchone()
            if thread_row is None:
                raise ThreadNotFoundError(ThreadId(value=thread_external_id))
            thread_internal_id = thread_row["id"]

            seq_rows = self._conn.execute(
                "SELECT id, external_id, parent_sequence_id, active_child_sequence_id "
                "FROM sequences WHERE thread_id = ?",
                (thread_internal_id,),
            ).fetchall()
            seq_by_internal = {row["id"]: row for row in seq_rows}
            internal_by_ext = {UUID(row["external_id"]): row["id"] for row in seq_rows}

            target_internal = internal_by_ext.get(sequence_id)
            if target_internal is None:
                # 存在しない / 当該スレッドのツリー外（所有権・所属検証＝存在隠蔽）
                raise ThreadNotFoundError(ThreadId(value=thread_external_id))

            now = _now_str()
            # 上向き: target→root の経路で、各親の active_child を経路上の子に更新する
            child = target_internal
            parent = seq_by_internal[child]["parent_sequence_id"]
            while parent is not None and parent in seq_by_internal:
                self._conn.execute(
                    "UPDATE sequences SET active_child_sequence_id = ?, updated_at = ? WHERE id = ?",
                    (child, now, parent),
                )
                child = parent
                parent = seq_by_internal[parent]["parent_sequence_id"]

            # 下向き: target から active_child を末端まで辿る（target 以下は上の更新で変わらない）
            leaf = target_internal
            while True:
                next_child = seq_by_internal[leaf]["active_child_sequence_id"]
                if next_child is None or next_child not in seq_by_internal:
                    break
                leaf = next_child

            self._conn.execute(
                "UPDATE threads SET current_leaf_sequence_id = ?, updated_at = ? WHERE id = ?",
                (leaf, now, thread_internal_id),
            )

    def _list_threads_sync(self, limit: int | None) -> tuple[ThreadSummary, ...]:
        query = """
            SELECT t.external_id, t.title, t.scope, t.created_at,
                   COUNT(m.id) AS message_count, MAX(m.sent_at) AS last_message_at
            FROM threads t
            LEFT JOIN sequences s ON s.thread_id = t.id
            LEFT JOIN messages m ON m.sequence_id = s.id
            GROUP BY t.id
            ORDER BY COALESCE(MAX(m.sent_at), t.created_at) DESC
        """
        params: tuple[int, ...] = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)
        rows = self._conn.execute(query, params).fetchall()
        return tuple(
            ThreadSummary(
                external_id=UUID(row["external_id"]),
                title=row["title"],
                message_count=row["message_count"],
                last_message_at=_parse_dt(row["last_message_at"])
                if row["last_message_at"]
                else None,
                created_at=_parse_dt(row["created_at"]),
                scope=_json_to_scope(row["scope"]),
            )
            for row in rows
        )

    def _add_sequence_sync(
        self,
        thread_external_id: UUID,
        messages: tuple[Message, ...],
        trace: Trace | None,
        parent: ParentRef | None,
    ) -> Sequence:
        with self._conn:  # BEGIN / COMMIT / ROLLBACK
            thread_row = self._conn.execute(
                "SELECT id, current_leaf_sequence_id FROM threads WHERE external_id = ?",
                (str(thread_external_id),),
            ).fetchone()
            if thread_row is None:
                raise ThreadNotFoundError(ThreadId(value=thread_external_id))
            thread_internal_id = thread_row["id"]

            # 親がスレッドに属さない場合は存在隠蔽のため拒否する。
            parent_internal_id: int | None
            parent_external: UUID | None
            if isinstance(parent, SequenceParent):
                parent_row = self._conn.execute(
                    "SELECT id, external_id FROM sequences WHERE external_id = ? AND thread_id = ?",
                    (str(parent.sequence_id.value), thread_internal_id),
                ).fetchone()
                if parent_row is None:
                    raise ThreadNotFoundError(ThreadId(value=thread_external_id))
                parent_internal_id = parent_row["id"]
                parent_external = UUID(parent_row["external_id"])
            elif parent is None:
                parent_internal_id = thread_row["current_leaf_sequence_id"]
                parent_external = self._external_id_of_sequence(parent_internal_id)
            else:
                parent_internal_id = None
                parent_external = None

            # sequence 挿入（解決した親を parent_sequence_id に設定）
            seq_eid = str(uuid4())
            now = _now_str()
            self._conn.execute(
                "INSERT INTO sequences "
                "(external_id, thread_id, trace_steps, created_at, updated_at, parent_sequence_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (seq_eid, thread_internal_id, _trace_to_json(trace), now, now, parent_internal_id),
            )
            seq_row = self._conn.execute(
                "SELECT id FROM sequences WHERE external_id = ?", (seq_eid,)
            ).fetchone()
            if seq_row is None:
                raise ThreadCreationFailedError("sequence creation returned no result")
            seq_internal_id = seq_row["id"]

            # messages 挿入
            saved_messages: list[Message] = []
            for msg in messages:
                # UUID(int=0) はマジック値 → 新規採番（Protocol 互換）
                if msg.id.value == UUID(int=0):
                    m_eid = str(uuid4())
                else:
                    m_eid = str(msg.id.value)
                self._conn.execute(
                    "INSERT INTO messages "
                    "(external_id, sequence_id, role, content, citations, msg_references, sent_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        m_eid,
                        seq_internal_id,
                        msg.role.value,
                        msg.content,
                        _citations_to_json(msg.citations),
                        _references_to_json(msg.references),
                        msg.sent_at.isoformat(),
                    ),
                )
                saved_messages.append(
                    Message(
                        id=MessageId(value=UUID(m_eid)),
                        role=msg.role,
                        content=msg.content,
                        sent_at=msg.sent_at,
                        references=msg.references,
                        citations=msg.citations,
                    )
                )

            # 表示中の枝の末端（current_leaf）を新 sequence へ進める。
            last_at = saved_messages[-1].sent_at.isoformat() if saved_messages else None
            self._conn.execute(
                "UPDATE threads SET current_leaf_sequence_id = ?, updated_at = ? WHERE id = ?",
                (seq_internal_id, last_at if last_at is not None else now, thread_internal_id),
            )
            if parent_internal_id is not None:
                self._conn.execute(
                    "UPDATE sequences SET active_child_sequence_id = ?, updated_at = ? "
                    "WHERE id = ?",
                    (seq_internal_id, now, parent_internal_id),
                )

            # 兄弟（同じ親を持つ sequence）を同一トランザクション内で数え、read 経路と
            # 同じ並び（created_at, id 昇順）で戻り値に載せる。ストリーム完了時にこれを
            # SSE で配信し、クライアントが再取得なしでバージョン切替 UI を出せるようにする。
            sibling_rows = self._conn.execute(
                "SELECT id, external_id FROM sequences "
                "WHERE thread_id = ? AND parent_sequence_id IS ? "
                "ORDER BY created_at ASC, id ASC",
                (thread_internal_id, parent_internal_id),
            ).fetchall()
            sibling_ids = tuple(SequenceId(value=UUID(row["external_id"])) for row in sibling_rows)
            sibling_index = [row["id"] for row in sibling_rows].index(seq_internal_id)

        return Sequence(
            id=SequenceId(value=UUID(seq_eid)),
            type=SequenceType.LEARNER_QUESTION,
            messages=tuple(saved_messages),
            trace=trace,
            parent_sequence_id=SequenceId(value=parent_external)
            if parent_external is not None
            else None,
            sibling_index=sibling_index,
            sibling_count=len(sibling_ids),
            sibling_ids=sibling_ids,
        )

    def _external_id_of_sequence(self, internal_id: int | None) -> UUID | None:
        if internal_id is None:
            return None
        row = self._conn.execute(
            "SELECT external_id FROM sequences WHERE id = ?", (internal_id,)
        ).fetchone()
        return UUID(row["external_id"]) if row is not None else None

    def _messages_by_sequence(self, thread_internal_id: int) -> dict[int, list[Message]]:
        """スレッド内の全メッセージを sequence 内部 id ごとに sent_at 昇順で束ねる。"""
        rows = self._conn.execute(
            """
            SELECT m.sequence_id AS seq_id, m.external_id, m.role, m.content,
                   m.citations, m.msg_references, m.sent_at, m.feedback_type
            FROM messages m
            JOIN sequences s ON m.sequence_id = s.id
            WHERE s.thread_id = ?
            ORDER BY m.sent_at ASC
            """,
            (thread_internal_id,),
        ).fetchall()
        result: dict[int, list[Message]] = {}
        for row in rows:
            msg_uuid = UUID(row["external_id"])
            fb_raw = row["feedback_type"]
            msg = Message(
                id=MessageId(value=msg_uuid),
                role=MessageRole(row["role"]),
                content=row["content"],
                sent_at=_parse_dt(row["sent_at"]),
                references=_json_to_references(row["msg_references"]),
                citations=_json_to_citations(row["citations"], msg_uuid),
                feedback=MessageFeedbackType(fb_raw) if fb_raw else None,
            )
            result.setdefault(row["seq_id"], []).append(msg)
        return result

    def _update_thread_sync(
        self,
        external_id: UUID,
        scope: Scope | None,
        update_scope: bool,
        title: str | None,
    ) -> None:
        assignments: list[str] = []
        values: list[str | None] = []
        if update_scope:
            assignments.append("scope = ?")
            values.append(_scope_to_json(scope))
        if title is not None:
            assignments.append("title = ?")
            values.append(title)
        assignments.append("updated_at = ?")
        values.extend((_now_str(), str(external_id)))
        cursor = self._conn.execute(
            f"UPDATE threads SET {', '.join(assignments)} WHERE external_id = ?",
            values,
        )
        self._conn.commit()
        if cursor.rowcount == 0:
            raise ThreadNotFoundError(ThreadId(value=external_id))

    def _get_message_sync(self, message_external_id: UUID) -> Message | None:
        row = self._conn.execute(
            "SELECT external_id, role, content, sent_at, feedback_type "
            "FROM messages WHERE external_id = ?",
            (str(message_external_id),),
        ).fetchone()
        if row is None:
            return None
        fb_raw = row["feedback_type"]
        return Message(
            id=MessageId(value=UUID(row["external_id"])),
            role=MessageRole(row["role"]),
            content=row["content"],
            sent_at=_parse_dt(row["sent_at"]),
            feedback=MessageFeedbackType(fb_raw) if fb_raw else None,
        )

    def _save_message_sync(self, message: Message) -> None:
        cursor = self._conn.execute(
            "UPDATE messages SET feedback_type = ? WHERE external_id = ?",
            (
                message.feedback.value if message.feedback is not None else None,
                str(message.id.value),
            ),
        )
        self._conn.commit()
        if cursor.rowcount == 0:
            raise MessageNotFoundError(message.id)

    def _get_display_locale_sync(self) -> str:
        row = self._conn.execute("SELECT display_locale FROM user_settings WHERE id = 1").fetchone()
        return row["display_locale"] if row else "ja"

    def _set_display_locale_sync(self, locale: str) -> None:
        now = _now_str()
        self._conn.execute(
            "UPDATE user_settings SET display_locale = ?, updated_at = ? WHERE id = 1",
            (locale, now),
        )
        self._conn.commit()
