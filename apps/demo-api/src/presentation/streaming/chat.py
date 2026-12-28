"""チャットストリーミング API ルート（SSE）

matsuolab/quri の presentation/streaming/chat.py から認可チェック・course membership を除いた移植。
"""

from collections.abc import AsyncIterator
from uuid import uuid4

from fastapi import APIRouter, HTTPException, status
from py_models import (
    ChatRequest,
    ContextReference1,
    ContextReference2,
    Scope1,
    Scope2,
)
from py_models import RootParent as ContractRootParent
from py_models import SequenceParent as ContractSequenceParent
from quri_chat_core.application.chat_stream_event import ChatEvent
from quri_chat_core.domain.errors import ScopeResolutionError
from quri_chat_core.domain.value_objects.context_reference import (
    ContextReference as DomainContextReference,
)
from quri_chat_core.domain.value_objects.context_reference import (
    MaterialReference,
    ProbingResultReference,
)
from quri_chat_core.domain.value_objects.message_id import MessageId
from quri_chat_core.domain.value_objects.parent_ref import (
    ParentRef,
    RootParent,
    SequenceParent,
)
from quri_chat_core.domain.value_objects.scope import CourseScope, LectureScope
from quri_chat_core.domain.value_objects.scope import Scope as DomainScope
from quri_chat_core.domain.value_objects.sequence_id import SequenceId
from quri_chat_core.domain.value_objects.thread_id import ThreadId
from quri_chat_presentation_adapters.sse_chat_serializer import serialize_chat_stream
from starlette.responses import StreamingResponse

from src.application.chat import ChatInput
from src.presentation.rest.dependencies import SINGLE_USER, ChatUseCaseDep, ThreadRepoDep

router = APIRouter(tags=["chat"])


def _contract_scope_to_domain(scope: Scope1 | Scope2 | None) -> DomainScope | None:
    if scope is None:
        return None
    if isinstance(scope, Scope1):
        return CourseScope(course_slug=scope.course_slug)
    return LectureScope(course_slug=scope.course_slug, lecture_slug=scope.lecture_slug)


def _contract_reference_to_domain(
    ref: ContextReference1 | ContextReference2,
) -> DomainContextReference:
    if isinstance(ref, ContextReference1):
        return MaterialReference(material_id=ref.material_id)
    return ProbingResultReference(probing_result_id=ref.probing_result_id)


def _contract_parent_to_domain(
    parent: ContractRootParent | ContractSequenceParent | None,
) -> ParentRef | None:
    if parent is None:
        return None
    if isinstance(parent, ContractRootParent):
        return RootParent()
    return SequenceParent(sequence_id=SequenceId(value=parent.sequence_id))


@router.post("/v1/chat")
async def stream_chat(
    request: ChatRequest,
    use_case: ChatUseCaseDep,
    thread_repo: ThreadRepoDep,
) -> StreamingResponse:
    """チャットストリーミングを実行する（SSE）"""
    domain_scope = _contract_scope_to_domain(request.scope.root if request.scope else None)
    domain_references: tuple[DomainContextReference, ...] = ()
    if request.references:
        domain_references = tuple(
            _contract_reference_to_domain(ref.root) for ref in request.references
        )

    domain_parent = _contract_parent_to_domain(request.parent.root if request.parent else None)

    # {type: sequence} の編集は既存スレッドが前提。{type: root} は新規スレッドの初回送信と
    # 同一の操作のため thread_id が null でも指定できる（契約 ChatRequest.parent 参照）。
    if request.thread_id is None and isinstance(domain_parent, SequenceParent):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="parent {type: sequence} requires an existing thread_id.",
        )

    # scope + 既存 thread_id の同時指定チェック
    if request.thread_id is not None and domain_scope is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Cannot set scope on existing thread. Use PATCH /v1/threads/{id} to change scope."
            ),
        )

    # 既存スレッドの存在確認と parent の検証
    scope_to_resolve = domain_scope
    if request.thread_id is not None:
        thread = await thread_repo.get_thread_by_external_id(
            ThreadId(value=request.thread_id), user_sub=SINGLE_USER
        )
        if thread is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Thread not found: {request.thread_id}",
            )
        scope_to_resolve = thread.scope

        # StreamingResponse 返却後は HTTP 404 に変えられないため、親を事前検証する。
        if isinstance(domain_parent, SequenceParent):
            ancestors = await thread_repo.get_ancestor_path(
                thread.id, domain_parent.sequence_id, SINGLE_USER
            )
            if ancestors is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Sequence not found: {domain_parent.sequence_id.value}",
                )

    # スコープ解決（ストリーミング開始前）
    try:
        resolved_scope = await use_case.resolve_scope(scope_to_resolve)
    except ScopeResolutionError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e

    input_data = ChatInput(
        user_sub=SINGLE_USER,
        thread_id=ThreadId(value=request.thread_id) if request.thread_id else None,
        message=request.message,
        resolved_scope=resolved_scope,
        references=domain_references,
        parent=domain_parent,
        display_locale=await thread_repo.get_display_locale(),
    )

    # assistant メッセージ UUID を事前採番（SSE と DB を貫通）
    assistant_message_id = MessageId(value=uuid4())
    message_id = str(assistant_message_id.value)
    text_part_id = str(uuid4())

    events: AsyncIterator[ChatEvent] = use_case.execute(
        input_data, assistant_message_id=assistant_message_id
    )
    return StreamingResponse(
        serialize_chat_stream(
            events,
            message_id=message_id,
            text_part_id=text_part_id,
            request_token=str(request.request_token),
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )
