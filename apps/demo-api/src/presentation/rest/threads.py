"""スレッド API ルート"""

from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, status
from py_models import (
    ChatMessage,
    Citation,
    ContextReference,
    ContextReference1,
    ContextReference2,
    MessageFeedbackType,
    MessageRole,
    Scope,
    Scope1,
    Scope2,
    ThoughtTraceStep,
    ThreadDetail,
    ThreadListItem,
    ThreadListResponse,
    ToolCallTraceStep,
    TraceStep,
    UpdateThreadRequest,
)
from py_models.generated.models import CitationDocumentType, DisplayLocale, SourceType
from pydantic import AnyUrl
from quri_chat_core.domain.errors import ThreadNotFoundError
from quri_chat_core.domain.trace.trace_step import ThoughtStep as DomainThoughtStep
from quri_chat_core.domain.trace.trace_step import ToolCallStep as DomainToolCallStep
from quri_chat_core.domain.value_objects.context_reference import (
    ContextReference as DomainContextReference,
)
from quri_chat_core.domain.value_objects.context_reference import MaterialReference
from quri_chat_core.domain.value_objects.message_feedback_type import (
    MessageFeedbackType as DomainMessageFeedbackType,
)
from quri_chat_core.domain.value_objects.message_role import MessageRole as DomainMessageRole
from quri_chat_core.domain.value_objects.scope import CourseScope, LectureScope
from quri_chat_core.domain.value_objects.scope import Scope as DomainScope
from quri_chat_core.domain.value_objects.sequence_id import SequenceId
from quri_chat_core.domain.value_objects.thread_id import ThreadId

from src.presentation.rest.dependencies import SINGLE_USER, ThreadRepoDep

router = APIRouter(prefix="/v1/threads", tags=["chat"])


def _domain_scope_to_contract(scope: DomainScope | None) -> Scope | None:
    if scope is None:
        return None
    if isinstance(scope, CourseScope):
        return Scope(root=Scope1(type="course", course_slug=scope.course_slug))
    return Scope(
        root=Scope2(type="lecture", course_slug=scope.course_slug, lecture_slug=scope.lecture_slug)
    )


def _contract_scope_to_domain(scope: Scope | None) -> DomainScope | None:
    if scope is None:
        return None
    root = scope.root
    if isinstance(root, Scope1):
        return CourseScope(course_slug=root.course_slug)
    return LectureScope(course_slug=root.course_slug, lecture_slug=root.lecture_slug)


def _domain_reference_to_contract(ref: DomainContextReference) -> ContextReference:
    if isinstance(ref, MaterialReference):
        return ContextReference(
            root=ContextReference1(type="material", material_id=ref.material_id)
        )
    return ContextReference(
        root=ContextReference2(
            type="probing_result",
            probing_result_id=ref.probing_result_id,  # type: ignore[union-attr]
        )
    )


def _domain_feedback_to_contract(
    feedback: DomainMessageFeedbackType | None,
) -> MessageFeedbackType | None:
    return MessageFeedbackType(feedback.value) if feedback is not None else None


@router.get("")
async def list_threads(
    repo: ThreadRepoDep,
    limit: int | None = Query(default=None, ge=1, le=50),
) -> ThreadListResponse:
    """スレッド一覧を取得する（更新降順）"""
    summaries = await repo.list_threads_by_user(SINGLE_USER, limit=limit)
    return ThreadListResponse(
        threads=[
            ThreadListItem(
                id=s.external_id,
                title=s.title,
                message_count=s.message_count,
                last_message_at=s.last_message_at or s.created_at,
                created_at=s.created_at,
                scope=_domain_scope_to_contract(s.scope),
            )
            for s in summaries
        ]
    )


@router.get("/{thread_id}")
async def get_thread(thread_id: UUID, repo: ThreadRepoDep) -> ThreadDetail:
    """スレッド詳細を取得する"""
    thread = await repo.get_thread_by_external_id(ThreadId(value=thread_id), SINGLE_USER)
    if thread is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Thread not found: {thread_id}",
        )

    messages: list[ChatMessage] = []
    for sequence in thread.sequences:
        seq_trace_steps: list[TraceStep] = []
        if sequence.trace:
            for step in sequence.trace.steps:
                if isinstance(step, DomainThoughtStep):
                    seq_trace_steps.append(
                        TraceStep(root=ThoughtTraceStep(type="thought", content=step.content))
                    )
                elif isinstance(step, DomainToolCallStep):
                    seq_trace_steps.append(
                        TraceStep(
                            root=ToolCallTraceStep(
                                type="tool_call",
                                tool_call_id=step.tool_call_id,
                                tool_name=step.tool_name,
                                input=step.input,
                                output=step.output,
                            )
                        )
                    )
        sibling_ids = (
            [sibling.value for sibling in sequence.sibling_ids]
            if sequence.sibling_ids is not None
            else None
        )
        for message in sequence.messages:
            msg_trace_steps = (
                seq_trace_steps
                if message.role == DomainMessageRole.ASSISTANT and seq_trace_steps
                else []
            )
            messages.append(
                ChatMessage(
                    id=message.id.value,
                    role=MessageRole(message.role.value),
                    content=message.content,
                    citations=[
                        Citation(
                            source_type=SourceType(c.source_type),
                            media_type=c.media_type,
                            title=c.title,
                            excerpt=c.excerpt,
                            material_id=c.material_id,
                            document_type=CitationDocumentType(c.document_type),
                            external_url=AnyUrl(url) if (url := c.external_url()) else None,
                            page_number=c.page_number,
                            document_locale=(
                                DisplayLocale(c.document_locale) if c.document_locale else None
                            ),
                        )
                        for c in message.citations
                    ],
                    references=[_domain_reference_to_contract(r) for r in message.references],
                    trace_steps=msg_trace_steps,
                    sent_at=message.sent_at,
                    feedback=_domain_feedback_to_contract(message.feedback),
                    sequence_id=sequence.id.value,
                    parent_sequence_id=(
                        sequence.parent_sequence_id.value
                        if sequence.parent_sequence_id is not None
                        else None
                    ),
                    sibling_index=sequence.sibling_index,
                    sibling_count=sequence.sibling_count,
                    sibling_ids=sibling_ids,
                )
            )

    messages.sort(key=lambda m: m.sent_at)

    return ThreadDetail(
        id=thread.id.value,
        title=thread.title,
        messages=messages,
        current_leaf_sequence_id=(
            thread.current_leaf_sequence_id.value
            if thread.current_leaf_sequence_id is not None
            else None
        ),
        scope=_domain_scope_to_contract(thread.scope),
    )


@router.put(
    "/{thread_id}/sequences/{sequence_id}/active",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def set_active_sequence(
    thread_id: UUID,
    sequence_id: UUID,
    repo: ThreadRepoDep,
) -> None:
    """指定した sequence の枝を表示中のバージョンにする（冪等）"""
    try:
        await repo.set_active_sequence(
            ThreadId(value=thread_id), SequenceId(value=sequence_id), SINGLE_USER
        )
    except ThreadNotFoundError as e:
        # スレッド不在・sequence 不在・他スレッドの sequence を区別しない（存在隠蔽）
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e


@router.patch("/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def update_thread(
    thread_id: UUID,
    request: UpdateThreadRequest,
    repo: ThreadRepoDep,
) -> None:
    fields = request.model_fields_set
    if not fields or ("title" in fields and request.title is None):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="更新するフィールドを正しく指定してください",
        )
    title = request.title.strip() if request.title is not None else None
    if "title" in fields and not title:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="タイトルには空白以外の文字を指定してください",
        )
    try:
        await repo.update_thread(
            ThreadId(value=thread_id),
            SINGLE_USER,
            scope=_contract_scope_to_domain(request.scope),
            update_scope="scope" in fields,
            title=title,
        )
    except ThreadNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
