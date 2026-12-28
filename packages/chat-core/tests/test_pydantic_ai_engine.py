"""PydanticAIChatEngine のテスト"""

import json
import logging
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from pydantic_ai.capabilities import Capability
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import UsageLimits

from quri_chat_core.application.chat_engine_event import (
    FigureDrawing,
    TextDelta,
    TokenUsage,
    ToolCallStarted,
    ToolInputAvailable,
    ToolOutputAvailable,
)
from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.domain.value_objects.message_id import MessageId
from quri_chat_core.domain.value_objects.message_role import MessageRole
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope
from quri_chat_core.domain.value_objects.source_document import SourceDocument
from quri_chat_core.infrastructure.agent_factory import DEFAULT_USAGE_LIMITS
from quri_chat_core.infrastructure.agent_run_state import (
    AgentRunState,
    RetrievalTool,
    RetrievalToolFactory,
)
from quri_chat_core.infrastructure.figure_instructions import (
    FIGURE_INSTRUCTIONS,
    figure_capabilities,
)
from quri_chat_core.infrastructure.pydantic_ai_engine import (
    _ANSWER_BASIS_TOOL_NAME,
    _BASE_SYSTEM_PROMPT,
    _CITATION_MARKER_END,
    _CITATION_MARKER_START,
    _USER_VISIBLE_TOOLS,
    PydanticAIChatEngine,
)
from quri_chat_core.infrastructure.response_language import (
    response_language_instruction,
    response_language_reminder,
)
from tests.conftest import make_scripted_chat_model


def _make_block(**kwargs: object) -> RetrievedBlock:
    defaults: dict = {
        "material_id": UUID("11111111-1111-1111-1111-111111111111"),
        "block_id": UUID("22222222-2222-2222-2222-222222222222"),
        "content": "ニューラルネットワークの基礎知識",
        "title": "第1章",
        "retrieval_source": "vector",
        "score": 0.9,
        "course_slug": "ml-course",
        "lecture_slug": "nn-lecture",
        "visible": True,
        "source_uri": "s3://bucket/materials/lecture-01.pdf",
    }
    return RetrievedBlock(**(defaults | kwargs))


def _make_tool_factories(
    blocks: list[RetrievedBlock],
    call_tools: list[str],
) -> list[RetrievalToolFactory]:
    """指定されたツール名の tool_factory リストを返す"""
    from pydantic_ai import RunContext

    async def _keyword_search(ctx: RunContext[AgentRunState], query: str) -> str:  # noqa: ARG001 -- 引数名がツールのスキーマになる
        if blocks:
            ctx.deps.collected_blocks.extend(blocks)
            return "\n\n".join(f"[block_id:{b.block_id}]\n[{b.title}]\n{b.content}" for b in blocks)
        return "（関連する教材が見つかりませんでした）"

    _keyword_search.__name__ = "keyword_search"

    async def _vector_search(ctx: RunContext[AgentRunState], query: str) -> str:  # noqa: ARG001 -- 引数名がツールのスキーマになる
        if blocks:
            ctx.deps.collected_blocks.extend(blocks)
            return "\n\n".join(f"[block_id:{b.block_id}]\n[{b.title}]\n{b.content}" for b in blocks)
        return "（関連する教材が見つかりませんでした）"

    _vector_search.__name__ = "vector_search"

    tool_map: dict[str, RetrievalTool] = {
        "keyword_search": _keyword_search,
        "vector_search": _vector_search,
    }

    def make_factory(tool: RetrievalTool) -> RetrievalToolFactory:
        def factory(_scope: ResolvedScope | None) -> RetrievalTool:
            return tool

        return factory  # type: ignore[return-value]

    return [make_factory(tool_map[name]) for name in call_tools if name in tool_map]


def _make_engine(
    tool_factories: Sequence[RetrievalToolFactory] = (),
    call_tools: list[str] | None = None,
    result_text: str = "テストの回答です",
) -> PydanticAIChatEngine:
    """TestModel を注入した PydanticAIChatEngine を生成する。

    call_tools に tool 名のリストを指定すると、それらのツールを順に呼ぶ。
    """
    engine = PydanticAIChatEngine.__new__(PydanticAIChatEngine)
    engine._figures_enabled = False
    engine._model = TestModel(
        call_tools=call_tools or [],
        custom_output_text=result_text,
    )  # type: ignore[assignment]
    engine._tool_factories = tool_factories
    engine._run_limits = DEFAULT_USAGE_LIMITS
    engine._extra_tools = ()
    engine._visible_tools = _USER_VISIBLE_TOOLS
    engine._extra_instructions = None
    engine._capabilities = ()
    engine._trace_sink = None
    return engine


def _make_scripted_engine(
    blocks: list[RetrievedBlock],
    *,
    used_block_ids: list[UUID],
    answer_type: str = "grounded",
    result_text: str = "教材に基づく回答です。",
    search_tool_name: str = "keyword_search",
) -> PydanticAIChatEngine:
    """検索と回答根拠申告を行う scripted engine を作る。"""
    tool_factories = _make_tool_factories(blocks, [search_tool_name])
    engine = PydanticAIChatEngine.__new__(PydanticAIChatEngine)
    engine._figures_enabled = False
    engine._model = make_scripted_chat_model(
        search_tool_name=search_tool_name,
        answer_type=answer_type,
        used_block_ids=used_block_ids,
        result_text=result_text,
    )  # type: ignore[assignment]
    engine._tool_factories = tool_factories
    engine._run_limits = DEFAULT_USAGE_LIMITS
    engine._extra_tools = ()
    engine._visible_tools = _USER_VISIBLE_TOOLS
    engine._extra_instructions = None
    engine._capabilities = ()
    engine._trace_sink = None
    return engine


def _make_message(role: MessageRole, content: str) -> Message:
    return Message(
        id=MessageId(value=uuid4()),
        role=role,
        content=content,
        sent_at=datetime.now(UTC),
    )


def _sent_text(messages: list[ModelMessage]) -> str:
    """モデルへの要求で渡った文（質問・ツールの結果・読み込んだ capability の指示）。

    pydantic-ai 2.62 から、読み込んだ capability の指示は load_capability の結果ではなく、
    その後の要求の文として渡る。どこに入るかに依らず、モデルに渡ったことを確かめる。
    """
    return "\n".join(
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart | ToolReturnPart)
    )


def _instructions(capability: Capability[Any]) -> str:
    return "\n".join(str(part) for part in capability.get_instructions() or [])


class TestBuildSystemPrompt:
    """_build_system_prompt のユニットテスト"""

    def test_no_scope_returns_base_prompt(self) -> None:
        result = PydanticAIChatEngine._build_system_prompt(None)
        assert result == _BASE_SYSTEM_PROMPT

    def test_course_scope_appends_course_context(self) -> None:
        ctx = ResolvedScope(course_slug="intro-to-ml", course_name="機械学習入門")
        result = PydanticAIChatEngine._build_system_prompt(ctx)
        assert result.startswith(_BASE_SYSTEM_PROMPT)
        assert "コース『機械学習入門』" in result
        assert "講義『" not in result

    def test_lecture_scope_appends_course_and_lecture_context(self) -> None:
        ctx = ResolvedScope(
            course_slug="intro-to-ml",
            course_name="機械学習入門",
            lecture_slug="linear-regression",
            lecture_name="線形回帰",
        )
        result = PydanticAIChatEngine._build_system_prompt(ctx)
        assert result.startswith(_BASE_SYSTEM_PROMPT)
        assert "コース『機械学習入門』" in result
        assert "講義『線形回帰』" in result


class TestResponseLanguageInstruction:
    """質問の言語で答えるよう、毎回の指示に入れるかのテスト"""

    async def _instructions_sent(self, message: str, response_locale: str | None = None) -> str:
        sent: list[str] = []

        async def capture(  # pragma: no cover
            _messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str]:
            sent.append(info.instructions or "")
            yield "回答"

        engine = PydanticAIChatEngine(model=FunctionModel(stream_function=capture))
        async for _ in engine.stream_response(
            message, (), resolved_scope=None, response_locale=response_locale
        ):
            pass
        return sent[0]

    async def test_スペイン語の質問ではスペイン語で答える指示を渡す(self) -> None:
        instructions = await self._instructions_sent("¿Cómo detengo Codespaces?")
        assert response_language_instruction("es") in instructions

    async def test_言語を決められない質問では指示を足さない(self) -> None:
        instructions = await self._instructions_sent("uv run pytest")
        assert instructions == _BASE_SYSTEM_PROMPT

    async def test_言語を決められない質問は画面の表示言語で答える指示を渡す(self) -> None:
        instructions = await self._instructions_sent("uv run pytest", response_locale="es")
        assert response_language_instruction("es") in instructions

    async def test_質問の言語は画面の表示言語より優先する(self) -> None:
        instructions = await self._instructions_sent("What is LoRA?", response_locale="ja")
        assert response_language_instruction("en") in instructions

    async def _requests_after_tool(self, message: str) -> list[ModelRequest]:
        """ツールを 1 回呼んだあと回答するモデルで、モデルが受け取った最後のリクエストを順に返す"""
        last_requests: list[ModelRequest] = []

        async def stream_fn(  # pragma: no cover
            messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            last = messages[-1]
            assert isinstance(last, ModelRequest)
            last_requests.append(last)
            if not any(isinstance(part, ToolReturnPart) for part in last.parts):
                yield {
                    0: DeltaToolCall(
                        name=_ANSWER_BASIS_TOOL_NAME,
                        json_args=json.dumps(
                            {"answer_type": "general_knowledge", "used_block_ids": []}
                        ),
                        tool_call_id="call_basis",
                    )
                }
                return
            yield "Respuesta"

        engine = PydanticAIChatEngine(model=FunctionModel(stream_function=stream_fn))
        async for _ in engine.stream_response(message, (), resolved_scope=None):
            pass
        return last_requests

    @staticmethod
    def _user_texts(request: ModelRequest) -> list[str]:
        return [str(part.content) for part in request.parts if isinstance(part, UserPromptPart)]

    async def test_ツールの結果のすぐあとで回答の言語を思い出させる(self) -> None:
        first, after_tool = await self._requests_after_tool("¿Cómo detengo Codespaces?")
        assert response_language_reminder("es") not in self._user_texts(first)
        assert self._user_texts(after_tool)[-1] == response_language_reminder("es")

    async def test_言語を決められない質問では思い出させない(self) -> None:
        _, after_tool = await self._requests_after_tool("uv run pytest")
        assert self._user_texts(after_tool) == []


class TestFiguresEnabled:
    """図の指示を入れるかの引数（figures_enabled）のテスト"""

    async def _instructions_sent(self, engine: PydanticAIChatEngine) -> str:
        sent: list[str] = []

        async def capture(  # pragma: no cover
            _messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str]:
            sent.append(info.instructions or "")
            yield "回答"

        engine._model = FunctionModel(stream_function=capture)  # type: ignore[assignment]
        async for _ in engine.stream_response("質問", (), resolved_scope=None):
            pass
        return sent[0]

    async def test_既定では図の指示をモデルに渡さない(self) -> None:
        engine = PydanticAIChatEngine(model=TestModel())
        assert FIGURE_INSTRUCTIONS not in await self._instructions_sent(engine)

    async def test_有効にすると図の指示をモデルに渡す(self) -> None:
        engine = PydanticAIChatEngine(model=TestModel(), figures_enabled=True)
        assert FIGURE_INSTRUCTIONS in await self._instructions_sent(engine)

    async def _stream_with_review(self, answer: str, fixed: dict) -> list[object]:
        async def stream_answer(  # pragma: no cover
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            for i in range(0, len(answer), 5):
                yield answer[i : i + 5]

        def review(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tool = next(tool for tool in info.output_tools if tool.name.endswith("FigureFixed"))
            output = {"problems": ["くり返しがない"], "fixed_figure": json.dumps(fixed)}
            return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args=output)])

        engine = PydanticAIChatEngine(
            model=FunctionModel(function=review, stream_function=stream_answer),
            figures_enabled=True,
        )
        return [event async for event in engine.stream_response("質問", (), resolved_scope=None)]

    async def test_有効にすると回答の図を見直した図に差し替える(self) -> None:
        figure = {
            "kind": "steps",
            "caption": "割り当てと中心の更新をくり返す。",
            "items": [{"label": "割り当て"}, {"label": "中心の更新"}],
        }
        fixed = {**figure, "repeat": {"from": 0, "to": 1}}
        answer = f"手順です。\n\n```quri-figure\n{json.dumps(figure)}\n```\n\n以上です。"

        events = await self._stream_with_review(answer, fixed)

        text = "".join(event.content for event in events if isinstance(event, TextDelta))
        assert text == answer.replace(json.dumps(figure), json.dumps(fixed))

    async def test_続きの質問では直前のやりとりも見直しに渡す(self) -> None:
        figure = {"kind": "steps", "caption": "手順。", "items": [{"label": "a"}, {"label": "b"}]}
        answer = f"描き直しました。\n\n```quri-figure\n{json.dumps(figure)}\n```\n"
        previous_answer = "学習曲線です。\n\n```quri-figure\n{}\n```"
        history = (
            _make_message(MessageRole.USER, "学習曲線を図にして"),
            _make_message(MessageRole.ASSISTANT, previous_answer),
        )
        prompts: list[str] = []

        async def stream_answer(  # pragma: no cover
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            yield answer

        def review(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompts.extend(
                str(part.content)
                for message in messages
                for part in message.parts
                if isinstance(part, UserPromptPart)
            )
            tool = next(tool for tool in info.output_tools if tool.name.endswith("FigureCorrect"))
            return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args={})])

        engine = PydanticAIChatEngine(
            model=FunctionModel(function=review, stream_function=stream_answer),
            figures_enabled=True,
        )
        question = "さっきの図を対数の軸で描き直して"
        _ = [event async for event in engine.stream_response(question, history)]

        assert len(prompts) == 1
        assert "学習曲線を図にして" in prompts[0]
        assert previous_answer in prompts[0]
        assert question in prompts[0]

    async def test_有効にすると図を書いている間をクライアントに合図する(self) -> None:
        figure = {"kind": "steps", "caption": "手順。", "items": [{"label": "a"}, {"label": "b"}]}
        answer = f"手順です。\n```quri-figure\n{json.dumps(figure)}\n```\n以上です。"

        events = await self._stream_with_review(answer, figure)

        shown = [
            event
            for event in events
            if isinstance(event, FigureDrawing)
            or (isinstance(event, TextDelta) and "quri-figure" in event.content)
        ]
        # 書き始めの合図、終わりの合図、図のブロックの順に届く
        assert shown[:2] == [FigureDrawing(drawing=True), FigureDrawing(drawing=False)]
        assert isinstance(shown[2], TextDelta)

    @staticmethod
    def _loading_figure_model(
        loads: list[str], answer: str, sent: list[list[ModelMessage]], instructions: list[str]
    ) -> FunctionModel:
        """loads の図の種類を 1 つずつ読み込んでから answer を書くモデル（見直しには誤りなしと答える）"""

        async def stream_answer(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            sent.append(list(messages))
            instructions.append(info.instructions or "")
            loaded = sum(
                isinstance(part, ToolReturnPart) and part.tool_name == "load_capability"
                for message in messages
                for part in message.parts
            )
            if loaded < len(loads):
                yield {
                    0: DeltaToolCall(
                        name="load_capability",
                        json_args=json.dumps({"id": loads[loaded]}),
                        tool_call_id=f"call_load_{loaded}",
                    )
                }
                return
            yield answer

        def review(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            tool = next(tool for tool in info.output_tools if tool.name.endswith("FigureCorrect"))
            return ModelResponse(parts=[ToolCallPart(tool_name=tool.name, args={})])

        return FunctionModel(function=review, stream_function=stream_answer)

    @staticmethod
    def _loaded_kinds(messages: list[ModelMessage]) -> list[str]:
        """書き方がモデルに渡った図の種類"""
        sent = _sent_text(messages)
        return [
            capability.id
            for capability in figure_capabilities()
            if _instructions(capability) in sent
        ]

    async def test_図を描かない回答では図の種類の書き方を送らず一覧だけを送る(self) -> None:
        sent: list[list[ModelMessage]] = []
        instructions: list[str] = []
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model([], "文章で答えます。", sent, instructions),
            figures_enabled=True,
        )

        _ = [event async for event in engine.stream_response("質問", (), resolved_scope=None)]

        assert len(instructions) == 1
        assert "- figure-bars: " in instructions[0]
        assert self._loaded_kinds(sent[0]) == []
        for capability in figure_capabilities():
            for part in capability.get_instructions() or []:
                assert str(part) not in instructions[0]

    async def test_描くと決めた種類の書き方だけを読み込んで図を描く(self) -> None:
        figure = {"kind": "bars", "caption": "量を比べる。", "items": [{"label": "a", "value": 1}]}
        answer = f"比べます。\n\n```quri-figure\n{json.dumps(figure)}\n```\n"
        sent: list[list[ModelMessage]] = []
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model(["figure-bars"], answer, sent, []),
            figures_enabled=True,
        )

        events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        assert self._loaded_kinds(sent[-1]) == ["figure-bars"]
        text = "".join(event.content for event in events if isinstance(event, TextDelta))
        assert json.dumps(figure) in text

    async def test_図の種類の読み込みは渡した上限とは別に数える(self) -> None:
        # load_capability もツールの 1 回に数えられるので、図の分だけ上限を足す
        sent: list[list[ModelMessage]] = []
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model(
                ["figure-bars", "figure-tree"], "答えです。", sent, []
            ),
            figures_enabled=True,
            usage_limits=UsageLimits(request_limit=1, tool_calls_limit=0),
        )

        events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        assert any(isinstance(event, TokenUsage) for event in events)

    @staticmethod
    def _calling_tool_model(calls: int) -> FunctionModel:
        """図の種類は読み込まず、_make_slides を calls 回呼んでから答えるモデル"""

        async def stream(
            messages: list[ModelMessage],
            info: AgentInfo,  # noqa: ARG001 -- FunctionModel の呼び出しの形
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            called = sum(
                isinstance(part, ToolReturnPart) for message in messages for part in message.parts
            )
            if called < calls:
                yield {
                    0: DeltaToolCall(
                        name="_make_slides",
                        json_args=json.dumps({"title": "t", "brief": "b"}),
                        tool_call_id=f"call_{called}",
                    )
                }
                return
            yield "答えです。"

        return FunctionModel(stream_function=stream)

    async def test_図の種類を読み込まなければ_ほかのツールは渡した上限までしか呼べない(
        self,
    ) -> None:
        engine = PydanticAIChatEngine(
            model=self._calling_tool_model(calls=2),
            figures_enabled=True,
            extra_tools=[_make_slides],
            usage_limits=UsageLimits(request_limit=10, tool_calls_limit=1),
        )

        with pytest.raises(UsageLimitExceeded):
            _ = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

    async def test_図の種類を読み込まなければ_モデルへの要求は渡した上限までしかしない(
        self,
    ) -> None:
        engine = PydanticAIChatEngine(
            model=self._calling_tool_model(calls=2),
            figures_enabled=True,
            extra_tools=[_make_slides],
            usage_limits=UsageLimits(request_limit=2, tool_calls_limit=10),
        )

        with pytest.raises(UsageLimitExceeded):
            _ = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

    async def test_図以外のcapabilityの読み込みはほかのツールと同じく渡した上限で数える(
        self,
    ) -> None:
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model(["outline"], "答えです。", [], []),
            figures_enabled=True,
            capabilities=[
                Capability(id="outline", description="章立て", instructions="x", defer_loading=True)
            ],
            usage_limits=UsageLimits(request_limit=10, tool_calls_limit=0),
        )

        with pytest.raises(UsageLimitExceeded):
            _ = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

    @pytest.mark.parametrize("tool_calls_limit", [0, 10])
    async def test_3種類目の図の読み込みは断り_回答は文章で最後まで続ける(
        self, tool_calls_limit: int
    ) -> None:
        # 回答全体を失わないよう、図をあきらめさせる（読み込みの上限で UsageLimitExceeded にしない）
        sent: list[list[ModelMessage]] = []
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model(
                ["figure-bars", "figure-tree", "figure-steps"], "答えです。", sent, []
            ),
            figures_enabled=True,
            usage_limits=UsageLimits(request_limit=1, tool_calls_limit=tool_calls_limit),
        )

        events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        assert "".join(e.content for e in events if isinstance(e, TextDelta)) == "答えです。"
        returns = [
            part.content
            for message in sent[-1]
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == "load_capability"
        ]
        assert [isinstance(content, dict) for content in returns] == [True, True, False]
        assert "figure-steps" in str(returns[2])

    async def test_同じエンジンで続けて答えても_図の種類を読み込める(self) -> None:
        # 図の種類の capability はエンジンを作るときに 1 度だけ作り、回答ごとに使い回す
        sent: list[list[ModelMessage]] = []
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model(["figure-bars"], "答えです。", sent, []),
            figures_enabled=True,
        )

        for _ in range(2):
            sent.clear()
            _ = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]
            assert "How to write a `bars` figure" in _sent_text(sent[-1])

    async def test_同じ応答で図の種類を2つ読み込んでも_足すモデルへの要求は1回分(self) -> None:
        # 読み込みのために増えた応答は 1 回なので、ほかの処理に使える要求は渡した上限のまま
        def lookup(a: int) -> str:
            """値を調べる（テスト用のツール）"""
            return f"ok {a}"

        async def stream(
            messages: list[ModelMessage],
            info: AgentInfo,  # noqa: ARG001 -- FunctionModel の呼び出しの形
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            responses = sum(isinstance(message, ModelResponse) for message in messages)
            if responses == 0:
                yield {
                    0: DeltaToolCall(name="load_capability", json_args='{"id": "figure-bars"}'),
                    1: DeltaToolCall(name="load_capability", json_args='{"id": "figure-tree"}'),
                }
                return
            if responses == 1:
                yield {0: DeltaToolCall(name="lookup", json_args='{"a": 1}')}
                return
            yield "答えです。"

        engine = PydanticAIChatEngine(
            model=FunctionModel(stream_function=stream),
            figures_enabled=True,
            extra_tools=[lookup],
            usage_limits=UsageLimits(request_limit=1, tool_calls_limit=1),
        )

        with pytest.raises(UsageLimitExceeded):
            _ = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

    async def test_3種類目の図の読み込みを断ったことをログに残す(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model(
                ["figure-bars", "figure-tree", "figure-steps"], "答えです。", [], []
            ),
            figures_enabled=True,
        )

        with caplog.at_level(logging.INFO, logger="quri_chat_core"):
            _ = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        assert "図の種類の読み込み: outcome=over_limit, capability_id='figure-steps'" in (
            caplog.messages
        )

    async def test_一覧にないidの読み込みは断り_回答は文章で最後まで続ける(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # 再試行の上限（1 回）に頼らず、何度言い間違えても回答全体を失わない
        sent: list[list[ModelMessage]] = []
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model(
                ["keyword_search", "figure-pie", "keyword_search"], "答えです。", sent, []
            ),
            figures_enabled=True,
        )

        with caplog.at_level(logging.INFO, logger="quri_chat_core"):
            events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        assert "".join(e.content for e in events if isinstance(e, TextDelta)) == "答えです。"
        returns = [
            part.content
            for message in sent[-1]
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == "load_capability"
        ]
        assert len(returns) == 3
        assert all("not in the list of capabilities" in str(content) for content in returns)
        assert "capability の読み込み: outcome=unknown_id, capability_id='figure-pie'" in (
            caplog.messages
        )

    async def test_読み込んだ図の種類をもう一度読み込んでも_回答は最後まで続ける(self) -> None:
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model(
                ["figure-bars", "figure-bars", "figure-bars"], "答えです。", [], []
            ),
            figures_enabled=True,
        )

        events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        assert "".join(e.content for e in events if isinstance(e, TextDelta)) == "答えです。"

    async def test_図の種類を読み込む間も_図を準備していることを画面に知らせる(self) -> None:
        # 読み込みの往復の間は quri-figure のブロックがまだないので、本文が止まって見えないようにする
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model(["figure-bars"], "比べます。", [], []),
            figures_enabled=True,
        )

        events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        shown = [e for e in events if isinstance(e, FigureDrawing | TextDelta)]
        assert shown == [
            FigureDrawing(drawing=True),
            FigureDrawing(drawing=False),
            TextDelta(content="比べます。"),
        ]

    async def test_図以外のcapabilityの読み込みでは_図の準備を知らせない(self) -> None:
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model(["outline"], "答えです。", [], []),
            figures_enabled=True,
            capabilities=[
                Capability(id="outline", description="章立て", instructions="x", defer_loading=True)
            ],
        )

        events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        assert not [e for e in events if isinstance(e, FigureDrawing)]

    async def test_引数が誤っていて実行しなかった呼び出しは上限に数えない(self) -> None:
        executed: list[int] = []

        def lookup(a: int) -> str:
            """値を調べる（テスト用のツール）"""
            executed.append(a)
            return "ok"

        async def stream(
            messages: list[ModelMessage],
            info: AgentInfo,  # noqa: ARG001 -- FunctionModel の呼び出しの形
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            responses = sum(isinstance(message, ModelResponse) for message in messages)
            if responses < 2:
                arg = "invalid" if responses == 0 else 1
                yield {0: DeltaToolCall(name="lookup", json_args=json.dumps({"a": arg}))}
                return
            yield "答えです。"

        engine = PydanticAIChatEngine(
            model=FunctionModel(stream_function=stream),
            figures_enabled=True,
            extra_tools=[lookup],
            usage_limits=UsageLimits(request_limit=10, tool_calls_limit=1),
        )

        events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        assert executed == [1]
        assert "答えです。" in "".join(e.content for e in events if isinstance(e, TextDelta))

    async def test_読み込んでいない種類の図も形式に合わなければ外す(self) -> None:
        # 書き方を読み込んだかどうかに関わらず、形式で検査する
        figure = {"kind": "tree", "caption": "分類。", "root": {}}
        answer = f"分類です。\n\n```quri-figure\n{json.dumps(figure)}\n```\n"
        engine = PydanticAIChatEngine(
            model=self._loading_figure_model([], answer, [], []),
            figures_enabled=True,
        )

        events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        text = "".join(event.content for event in events if isinstance(event, TextDelta))
        assert "quri-figure" not in text
        assert text.startswith("分類です。")

    async def test_見直しで使ったトークンも回答の使用量に含める(self) -> None:
        figure = {"kind": "steps", "caption": "手順。", "items": [{"label": "a"}, {"label": "b"}]}
        without_figure = "手順です。"

        with_review = await self._stream_with_review(
            f"{without_figure}\n```quri-figure\n{json.dumps(figure)}\n```\n", figure
        )
        no_review = await self._stream_with_review(without_figure, figure)

        usage = next(event for event in with_review if isinstance(event, TokenUsage))
        baseline = next(event for event in no_review if isinstance(event, TokenUsage))
        # 見直しには質問・本文・図の JSON を渡すので、入力のトークンが増える
        assert usage.input_tokens > baseline.input_tokens + 20


class TestConvertHistory:
    """_convert_history のユニットテスト"""

    def test_user_message_becomes_model_request(self) -> None:
        engine = PydanticAIChatEngine.__new__(PydanticAIChatEngine)
        result = engine._convert_history((_make_message(MessageRole.USER, "こんにちは"),))
        assert len(result) == 1
        assert isinstance(result[0], ModelRequest)
        assert isinstance(result[0].parts[0], UserPromptPart)
        assert result[0].parts[0].content == "こんにちは"

    def test_assistant_message_becomes_model_response(self) -> None:
        engine = PydanticAIChatEngine.__new__(PydanticAIChatEngine)
        result = engine._convert_history((_make_message(MessageRole.ASSISTANT, "AIの回答"),))
        assert len(result) == 1
        assert isinstance(result[0], ModelResponse)
        assert isinstance(result[0].parts[0], TextPart)
        assert result[0].parts[0].content == "AIの回答"

    def test_mixed_history_order_preserved(self) -> None:
        engine = PydanticAIChatEngine.__new__(PydanticAIChatEngine)
        history = (
            _make_message(MessageRole.USER, "Q1"),
            _make_message(MessageRole.ASSISTANT, "A1"),
            _make_message(MessageRole.USER, "Q2"),
        )
        result = engine._convert_history(history)
        assert len(result) == 3
        assert isinstance(result[0], ModelRequest)
        assert isinstance(result[1], ModelResponse)
        assert isinstance(result[2], ModelRequest)

    def test_system_and_tool_messages_are_skipped(self) -> None:
        engine = PydanticAIChatEngine.__new__(PydanticAIChatEngine)
        history = (
            _make_message(MessageRole.SYSTEM, "system"),
            _make_message(MessageRole.TOOL, "tool_result"),
        )
        result = engine._convert_history(history)
        assert result == []


@pytest.mark.asyncio
class TestStreamResponseWithToolFactories:
    """stream_response の統合テスト（TestModel 使用）"""

    async def test_ac1_keyword_search_tool_is_called(self) -> None:
        """keyword_search ツールが呼ばれることを確認"""
        block_id = uuid4()
        blocks = [_make_block(block_id=block_id)]
        tool_factories = _make_tool_factories(blocks, ["keyword_search"])
        engine = _make_engine(
            tool_factories=tool_factories,
            call_tools=["keyword_search"],
        )

        events = [e async for e in engine.stream_response("NNとは？", (), resolved_scope=None)]

        tool_starts = [e for e in events if isinstance(e, ToolCallStarted)]
        assert len(tool_starts) >= 1
        assert tool_starts[0].tool_name == "keyword_search"

    async def test_ac1_vector_search_tool_is_called(self) -> None:
        """vector_search ツールが呼ばれることを確認"""
        block_id = uuid4()
        blocks = [_make_block(block_id=block_id)]
        tool_factories = _make_tool_factories(blocks, ["vector_search"])
        engine = _make_engine(
            tool_factories=tool_factories,
            call_tools=["vector_search"],
        )

        events = [e async for e in engine.stream_response("NNとは？", (), resolved_scope=None)]

        tool_starts = [e for e in events if isinstance(e, ToolCallStarted)]
        assert len(tool_starts) >= 1
        assert tool_starts[0].tool_name == "vector_search"

    async def test_ac2_scope_passed_to_tool_factories(self) -> None:
        """scope が tool factory に渡される"""
        from pydantic_ai import RunContext

        blocks = [_make_block()]
        scope = ResolvedScope(course_slug="ml-course", course_name="機械学習入門")

        async def _kw(ctx: RunContext[AgentRunState], query: str) -> str:  # noqa: ARG001 -- 引数名がツールのスキーマになる
            ctx.deps.collected_blocks.extend(blocks)
            return "result"

        _kw.__name__ = "keyword_search"

        factory_mock = MagicMock(return_value=_kw)
        engine = _make_engine(
            tool_factories=[factory_mock],  # type: ignore[list-item]
            call_tools=["keyword_search"],
        )

        async for _ in engine.stream_response("質問", (), resolved_scope=scope):
            pass

        factory_mock.assert_called_once_with(scope)

    async def test_ac4_empty_results_no_exception(self) -> None:
        """検索結果なし時のフォールバック — エラーにならず TextDelta が返る"""
        tool_factories = _make_tool_factories([], ["keyword_search"])
        engine = _make_engine(
            tool_factories=tool_factories,
            call_tools=["keyword_search"],
            result_text="教材に情報が見つかりませんでした",
        )

        deltas: list[str] = []
        async for event in engine.stream_response("質問", (), resolved_scope=None):
            if isinstance(event, TextDelta):
                deltas.append(event.content)

        assert len(deltas) > 0

    async def test_source_documents_yielded_after_text_deltas(self) -> None:
        """SourceDocument が TextDelta の後に yield される"""
        block_id = UUID("22222222-2222-2222-2222-222222222222")
        blocks = [_make_block(block_id=block_id)]
        engine = _make_scripted_engine(
            blocks,
            used_block_ids=[block_id],
            result_text="回答テキスト",
        )

        events: list[object] = []
        async for event in engine.stream_response("質問", (), resolved_scope=None):
            events.append(event)

        source_docs = [e for e in events if isinstance(e, SourceDocument)]
        assert len(source_docs) == 1
        assert source_docs[0].source_type == "material"
        assert source_docs[0].media_type == "application/pdf"
        assert source_docs[0].title == "第1章"
        assert source_docs[0].material_id == UUID("11111111-1111-1111-1111-111111111111")

        last_delta_idx = max(
            (i for i, e in enumerate(events) if isinstance(e, TextDelta)), default=-1
        )
        first_src_idx = min(
            (i for i, e in enumerate(events) if isinstance(e, SourceDocument)), default=999
        )
        assert last_delta_idx < first_src_idx

    async def test_引用元に教材の本文の言語を付ける(self) -> None:
        japanese_id = UUID("22222222-2222-2222-2222-222222222222")
        english_id = UUID("33333333-3333-3333-3333-333333333333")
        blocks = [
            _make_block(block_id=japanese_id, content="品質ゲートの段階0と段階1の違い"),
            _make_block(
                block_id=english_id,
                content="The quality gate runs the regression cases with the model.",
            ),
        ]
        engine = _make_scripted_engine(
            blocks, used_block_ids=[japanese_id, english_id], result_text="回答"
        )

        events = [event async for event in engine.stream_response("質問", (), resolved_scope=None)]

        source_docs = [event for event in events if isinstance(event, SourceDocument)]
        assert [doc.document_locale for doc in source_docs] == ["ja", "en"]

    async def test_only_declared_used_block_becomes_source_document(self) -> None:
        """回答根拠として申告された block だけが SourceDocument になる"""
        used_block_id = UUID("22222222-2222-2222-2222-222222222222")
        unused_block_id = UUID("33333333-3333-3333-3333-333333333333")
        blocks = [
            _make_block(block_id=used_block_id, title="回答に使った教材"),
            _make_block(block_id=unused_block_id, title="検索されたが使っていない教材"),
        ]
        engine = _make_scripted_engine(
            blocks,
            used_block_ids=[used_block_id],
            result_text="教材に基づく回答です。",
        )

        events = [event async for event in engine.stream_response("質問", (), resolved_scope=None)]

        source_docs = [event for event in events if isinstance(event, SourceDocument)]
        assert len(source_docs) == 1
        assert source_docs[0].title == "回答に使った教材"
        text = "".join(event.content for event in events if isinstance(event, TextDelta))
        assert "教材に基づく" in text

    async def test_general_knowledge_answer_yields_no_source_documents(self) -> None:
        """一般知識だけで回答した場合、教材の引用元を表示しない"""
        block_id = UUID("22222222-2222-2222-2222-222222222222")
        blocks = [_make_block(block_id=block_id)]
        engine = _make_scripted_engine(
            blocks,
            answer_type="general_knowledge",
            used_block_ids=[],
            result_text="教材では確認できませんでした。一般知識として説明します。",
        )

        events = [
            event async for event in engine.stream_response("教材外の質問", (), resolved_scope=None)
        ]

        assert [event for event in events if isinstance(event, SourceDocument)] == []
        text = "".join(event.content for event in events if isinstance(event, TextDelta))
        assert "教材では確認できませんでした" in text
        assert "一般知識" in text

    async def test_mixed_answer_cites_only_material_part(self) -> None:
        """教材と一般知識を組み合わせた回答では、教材部分に使った block だけを引用する"""
        material_block_id = UUID("22222222-2222-2222-2222-222222222222")
        unrelated_block_id = UUID("33333333-3333-3333-3333-333333333333")
        blocks = [
            _make_block(block_id=material_block_id, title="教材で確認した内容"),
            _make_block(block_id=unrelated_block_id, title="一般知識部分には使わない教材"),
        ]
        engine = _make_scripted_engine(
            blocks,
            answer_type="mixed",
            used_block_ids=[material_block_id],
            result_text="教材では前半だけ確認できます。一般知識として後半を補足します。",
        )

        events = [
            event
            async for event in engine.stream_response(
                "部分的に教材外の質問", (), resolved_scope=None
            )
        ]

        source_docs = [event for event in events if isinstance(event, SourceDocument)]
        assert len(source_docs) == 1
        assert source_docs[0].title == "教材で確認した内容"
        text = "".join(event.content for event in events if isinstance(event, TextDelta))
        assert "教材では" in text
        assert "一般知識" in text

    async def test_answer_basis_tool_event_is_not_user_visible(self) -> None:
        """回答根拠申告 tool は内部用なので UI 向け tool event に出さない"""
        block_id = UUID("22222222-2222-2222-2222-222222222222")
        blocks = [_make_block(block_id=block_id)]
        engine = _make_scripted_engine(
            blocks,
            used_block_ids=[block_id],
            result_text="回答です。",
        )

        events = [event async for event in engine.stream_response("質問", (), resolved_scope=None)]

        visible_tool_names = [
            event.tool_name
            for event in events
            if isinstance(event, (ToolCallStarted, ToolInputAvailable))
        ]
        assert _ANSWER_BASIS_TOOL_NAME not in visible_tool_names

    async def test_document_type_inferred_from_source_uri(self) -> None:
        """source_uri が HTTP(S) の block は document_type=link、それ以外は file になる（#683）"""
        link_block = _make_block(
            block_id=UUID("22222222-2222-2222-2222-222222222222"),
            source_uri="https://www.notion.so/page-id",
        )
        file_block = _make_block(
            block_id=UUID("33333333-3333-3333-3333-333333333333"),
            source_uri="s3://bucket/materials/lecture-01.pdf",
        )
        engine = _make_scripted_engine(
            [link_block, file_block],
            used_block_ids=[link_block.block_id, file_block.block_id],
        )

        source_docs = [
            e
            async for e in engine.stream_response("質問", (), resolved_scope=None)
            if isinstance(e, SourceDocument)
        ]

        by_uri = {d.source_uri: d for d in source_docs}
        link_doc = by_uri["https://www.notion.so/page-id"]
        file_doc = by_uri["s3://bucket/materials/lecture-01.pdf"]
        assert link_doc.document_type == "link"
        assert link_doc.external_url() == "https://www.notion.so/page-id"
        assert file_doc.document_type == "file"
        assert file_doc.external_url() is None

    async def test_duplicate_blocks_deduplicated_in_source_documents(self) -> None:
        """同一 block_id は SourceDocument で重複排除される"""
        block_id = UUID("22222222-2222-2222-2222-222222222222")
        blocks = [_make_block(block_id=block_id), _make_block(block_id=block_id)]
        engine = _make_scripted_engine(blocks, used_block_ids=[block_id])

        source_docs = [
            e
            async for e in engine.stream_response("質問", (), resolved_scope=None)
            if isinstance(e, SourceDocument)
        ]

        assert len(source_docs) == 1

    async def test_no_source_documents_without_tool_factories(self) -> None:
        """tool_factories が空の場合は SourceDocument が yield されない"""
        engine = _make_engine(tool_factories=(), call_tools=[])

        source_docs = [
            e
            async for e in engine.stream_response("質問", (), resolved_scope=None)
            if isinstance(e, SourceDocument)
        ]

        assert source_docs == []

    async def test_no_source_documents_without_answer_basis_declaration(self) -> None:
        """回答根拠申告がない場合は安全側として SourceDocument を yield しない"""
        block_id = UUID("22222222-2222-2222-2222-222222222222")
        blocks = [_make_block(block_id=block_id)]
        tool_factories = _make_tool_factories(blocks, ["keyword_search"])
        engine = _make_engine(
            tool_factories=tool_factories,
            call_tools=["keyword_search"],
        )

        source_docs = [
            e
            async for e in engine.stream_response("質問", (), resolved_scope=None)
            if isinstance(e, SourceDocument)
        ]

        assert source_docs == []

    async def test_invisible_material_excluded_from_source_documents(self) -> None:
        """visible=False の教材は SourceDocument として yield されない"""
        block_id = uuid4()
        blocks = [_make_block(block_id=block_id, visible=False)]
        engine = _make_scripted_engine(blocks, used_block_ids=[block_id])

        source_docs = [
            e
            async for e in engine.stream_response("質問", (), resolved_scope=None)
            if isinstance(e, SourceDocument)
        ]

        assert len(source_docs) == 0

    async def test_all_invisible_results_yield_no_source_documents(self) -> None:
        """全 RetrievedBlock が visible=False の場合、SourceDocument が1件も yield されない"""
        block_ids = [
            UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"),
            UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"),
        ]
        blocks = [_make_block(block_id=bid, visible=False) for bid in block_ids]
        engine = _make_scripted_engine(blocks, used_block_ids=block_ids)

        source_docs = [
            e
            async for e in engine.stream_response("質問", (), resolved_scope=None)
            if isinstance(e, SourceDocument)
        ]

        assert len(source_docs) == 0

    async def test_mixed_visibility_filters_correctly(self) -> None:
        """visible=True の結果のみ SourceDocument として yield される"""
        visible_id = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        invisible_id = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
        blocks = [
            _make_block(block_id=visible_id, title="公開教材", visible=True),
            _make_block(block_id=invisible_id, title="非公開教材", visible=False),
        ]
        engine = _make_scripted_engine(blocks, used_block_ids=[visible_id, invisible_id])

        source_docs = [
            e
            async for e in engine.stream_response("質問", (), resolved_scope=None)
            if isinstance(e, SourceDocument)
        ]

        assert len(source_docs) == 1
        assert source_docs[0].title == "公開教材"

    async def test_tool_events_emitted_when_tool_called(self) -> None:
        """ツール呼び出し時に ToolCallStarted, ToolInputAvailable, ToolOutputAvailable が yield される"""
        block_id = uuid4()
        blocks = [_make_block(block_id=block_id)]
        tool_factories = _make_tool_factories(blocks, ["keyword_search"])
        engine = _make_engine(
            tool_factories=tool_factories,
            call_tools=["keyword_search"],
        )

        events: list[object] = []
        async for event in engine.stream_response("NNとは？", (), resolved_scope=None):
            events.append(event)

        # ToolCallStarted が少なくとも1つ
        tool_starts = [e for e in events if isinstance(e, ToolCallStarted)]
        assert len(tool_starts) >= 1
        assert tool_starts[0].tool_name == "keyword_search"

        # ToolInputAvailable が少なくとも1つ
        tool_inputs = [e for e in events if isinstance(e, ToolInputAvailable)]
        assert len(tool_inputs) >= 1
        assert tool_inputs[0].tool_name == "keyword_search"
        assert "query" in tool_inputs[0].input

        # ToolOutputAvailable が少なくとも1つ
        tool_outputs = [e for e in events if isinstance(e, ToolOutputAvailable)]
        assert len(tool_outputs) >= 1

    async def test_no_tool_events_without_tool_factories(self) -> None:
        """tool_factories が空の場合は ToolCallStarted 等が yield されない"""
        engine = _make_engine(tool_factories=(), call_tools=[])

        events: list[object] = []
        async for event in engine.stream_response("質問", (), resolved_scope=None):
            events.append(event)

        tool_events = [
            e
            for e in events
            if isinstance(e, (ToolCallStarted, ToolInputAvailable, ToolOutputAvailable))
        ]
        assert tool_events == []

    async def test_tool_events_before_text_deltas(self) -> None:
        """ツールイベントは TextDelta より前に emit される"""
        block_id = uuid4()
        blocks = [_make_block(block_id=block_id)]
        tool_factories = _make_tool_factories(blocks, ["keyword_search"])
        engine = _make_engine(
            tool_factories=tool_factories,
            call_tools=["keyword_search"],
        )

        events: list[object] = []
        async for event in engine.stream_response("質問", (), resolved_scope=None):
            events.append(event)

        first_text_idx = next(
            (i for i, e in enumerate(events) if isinstance(e, TextDelta)), len(events)
        )
        last_tool_output_idx = max(
            (i for i, e in enumerate(events) if isinstance(e, ToolOutputAvailable)),
            default=-1,
        )
        assert last_tool_output_idx < first_text_idx

    async def test_text_streaming_via_text_part_delta(self) -> None:
        """TextPartDelta 経路でトークン単位の TextDelta が複数 emit される。

        TestModel は TextPartDelta を発行しないため FunctionModel の stream_function で代替する。
        末尾フォールバック（emitted_text_length < len(final_text)）ではなく
        TextPartDelta ハンドラ経由で emit されることを保護する。
        """
        chunks = ["こんに", "ちは、", "世界！"]

        async def streaming_text(  # pragma: no cover
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            for chunk in chunks:
                yield chunk

        engine = PydanticAIChatEngine(
            model=FunctionModel(stream_function=streaming_text), usage_limits=DEFAULT_USAGE_LIMITS
        )

        events: list[object] = []
        async for event in engine.stream_response("質問", (), resolved_scope=None):
            events.append(event)

        deltas = [e for e in events if isinstance(e, TextDelta)]

        # TextPartDelta 経路により複数の TextDelta が emit される
        assert len(deltas) >= 2

        # 結合すると元のテキストに一致する
        full_text = "".join(d.content for d in deltas)
        assert full_text == "".join(chunks)

    async def test_citation_marker_is_stripped_from_streamed_text(self) -> None:
        """gpt-5.6-luna 等が返す citation マーカーが TextPartDelta 経路で除去される(#1469)。

        マーカーは "\\ue200cite\\ue202<uuid>\\ue201" の形式で、複数の delta にまたがって届く。
        """
        marker = f"{_CITATION_MARKER_START}cite4b34ec44-4049-424f-87b0-16c4633cfb66{_CITATION_MARKER_END}"
        chunks = ["正則化について学びます。", marker, "続きの説明です。"]

        async def streaming_text(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            for chunk in chunks:
                yield chunk

        engine = PydanticAIChatEngine(
            model=FunctionModel(stream_function=streaming_text), usage_limits=DEFAULT_USAGE_LIMITS
        )

        events = [event async for event in engine.stream_response("質問", (), resolved_scope=None)]

        full_text = "".join(e.content for e in events if isinstance(e, TextDelta))
        assert full_text == "正則化について学びます。続きの説明です。"
        assert "cite" not in full_text
        assert "4b34ec44-4049-424f-87b0-16c4633cfb66" not in full_text
        assert _CITATION_MARKER_START not in full_text
        assert _CITATION_MARKER_END not in full_text

    async def test_citation_marker_split_across_many_deltas_is_stripped(self) -> None:
        """citation マーカーが 1 文字ずつ別の delta として届いても除去される。"""
        marker = (
            f"{_CITATION_MARKER_START}cite26324dff-fd95-4417-bbd7-02cd71f014d6"
            f"{_CITATION_MARKER_END}"
        )
        chunks = ["過学習対策として", *marker, "ドロップアウトを扱います。"]

        async def streaming_text(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            for chunk in chunks:
                yield chunk

        engine = PydanticAIChatEngine(
            model=FunctionModel(stream_function=streaming_text), usage_limits=DEFAULT_USAGE_LIMITS
        )

        events = [event async for event in engine.stream_response("質問", (), resolved_scope=None)]

        full_text = "".join(e.content for e in events if isinstance(e, TextDelta))
        assert full_text == "過学習対策としてドロップアウトを扱います。"
        assert "cite" not in full_text

    async def test_citation_marker_is_stripped_via_fallback_path(self) -> None:
        """TextPartDelta を発行しないモデル(TestModel)経由でもマーカーが除去される。

        末尾フォールバック（emitted_text_length < len(final_text)）経路の回帰を保護する。
        """
        marker = f"{_CITATION_MARKER_START}citedeadbeef-dead-beef-dead-beefdeadbeef{_CITATION_MARKER_END}"
        engine = _make_engine(result_text=f"テストの回答です{marker}。")

        events = [event async for event in engine.stream_response("質問", (), resolved_scope=None)]

        full_text = "".join(e.content for e in events if isinstance(e, TextDelta))
        assert full_text == "テストの回答です。"
        assert "cite" not in full_text

    async def test_text_without_citation_marker_is_unaffected(self) -> None:
        """マーカーを含まない通常の応答(従来モデル相当)はそのまま emit される(回帰なし)。"""
        chunks = ["こんにちは、", "citation の話ではありません。"]

        async def streaming_text(
            _messages: list[ModelMessage], _info: AgentInfo
        ) -> AsyncIterator[str]:
            for chunk in chunks:
                yield chunk

        engine = PydanticAIChatEngine(
            model=FunctionModel(stream_function=streaming_text), usage_limits=DEFAULT_USAGE_LIMITS
        )

        events = [event async for event in engine.stream_response("質問", (), resolved_scope=None)]

        full_text = "".join(e.content for e in events if isinstance(e, TextDelta))
        assert full_text == "".join(chunks)


@pytest.mark.asyncio
class TestTokenUsage:
    """トークン使用量イベントのテスト（呼び出し側のレート制限・コスト集計用）"""

    async def test_usage_yielded_once_after_all_other_events(self) -> None:
        """TokenUsage が1回だけ、他の全イベントの後に yield される"""
        block_id = uuid4()
        blocks = [_make_block(block_id=block_id)]
        tool_factories = _make_tool_factories(blocks, ["keyword_search"])
        engine = _make_engine(
            tool_factories=tool_factories,
            call_tools=["keyword_search"],
        )

        events = [e async for e in engine.stream_response("NNとは？", (), resolved_scope=None)]

        usage_events = [e for e in events if isinstance(e, TokenUsage)]
        assert len(usage_events) == 1
        assert usage_events[0] is events[-1]
        assert usage_events[0].input_tokens > 0
        assert usage_events[0].output_tokens > 0

    async def test_usage_yielded_without_tool_factories(self) -> None:
        """tool_factories が空でも TokenUsage は yield される"""
        engine = _make_engine(result_text="テストの回答です")

        events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        usage_events = [e for e in events if isinstance(e, TokenUsage)]
        assert len(usage_events) == 1
        assert usage_events[0].input_tokens > 0
        assert usage_events[0].output_tokens > 0


async def _make_slides(title: str, brief: str) -> str:  # noqa: ARG001 -- 引数名がツールのスキーマになる
    """スライドを作る（テスト用のツール）"""
    return "スライドを作りました"


class TestExtraToolsAndInstructions:
    """検索以外のツール（デスクトップ版のスライドのツールなど）と、追加の指示"""

    async def test_extra_tool_is_offered_and_its_steps_are_shown_when_visible(self) -> None:
        engine = PydanticAIChatEngine(
            model=TestModel(call_tools=["_make_slides"]),
            extra_tools=[_make_slides],
            visible_tool_names=["_make_slides"],
        )

        events = [e async for e in engine.stream_response("作って", (), resolved_scope=None)]

        starts = [e for e in events if isinstance(e, ToolCallStarted)]
        outputs = [e for e in events if isinstance(e, ToolOutputAvailable)]
        assert [e.tool_name for e in starts] == ["_make_slides"]
        assert outputs[0].output == {"result": "スライドを作りました"}

    async def test_extra_tool_steps_are_hidden_unless_listed_as_visible(self) -> None:
        engine = PydanticAIChatEngine(
            model=TestModel(call_tools=["_make_slides"]),
            extra_tools=[_make_slides],
        )

        events = [e async for e in engine.stream_response("作って", (), resolved_scope=None)]

        assert not [e for e in events if isinstance(e, ToolCallStarted)]

    async def test_extra_instructions_are_added_after_the_base_prompt(self) -> None:
        seen: list[str | None] = []

        async def stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:  # noqa: ARG001 -- FunctionModel の呼び出しの形
            seen.append(info.instructions)
            yield "はい"

        engine = PydanticAIChatEngine(
            model=FunctionModel(stream_function=stream),
            extra_instructions="スライドを作るときは、先に構成を確かめる。",
        )

        async for _ in engine.stream_response("質問", (), resolved_scope=None):
            pass

        assert seen[0] is not None
        assert seen[0].startswith(_BASE_SYSTEM_PROMPT)
        assert seen[0].endswith("スライドを作るときは、先に構成を確かめる。")


class TestCapabilities:
    """使うときだけ読み込む capability（デスクトップ版の図の種類の書き方など）"""

    async def test_読み込むまでは一覧の1行だけを渡し_読み込むと指示を渡す(self) -> None:
        sent: list[tuple[str, list[ModelMessage]]] = []

        async def stream(
            messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            sent.append((info.instructions or "", list(messages)))
            if len(sent) == 1:
                yield {0: DeltaToolCall(name="load_capability", json_args='{"id": "outline"}')}
                return
            yield "はい"

        engine = PydanticAIChatEngine(
            model=FunctionModel(stream_function=stream),
            capabilities=[
                Capability(
                    id="outline",
                    description="章立ての書き方",
                    instructions="章は 3〜4 個にする。",
                    defer_loading=True,
                )
            ],
        )

        async for _ in engine.stream_response("質問", (), resolved_scope=None):
            pass

        first_instructions, _ = sent[0]
        assert "- outline: 章立ての書き方" in first_instructions
        assert "章は 3〜4 個にする。" not in first_instructions
        _, last_messages = sent[-1]
        assert "章は 3〜4 個にする。" in _sent_text(last_messages)

    async def test_読み込みは画面にツールの動きとして出さない(self) -> None:
        async def stream(
            messages: list[ModelMessage],
            info: AgentInfo,  # noqa: ARG001 -- FunctionModel の呼び出しの形
        ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
            if len(messages) == 1:
                yield {0: DeltaToolCall(name="load_capability", json_args='{"id": "outline"}')}
                return
            yield "はい"

        engine = PydanticAIChatEngine(
            model=FunctionModel(stream_function=stream),
            capabilities=[
                Capability(id="outline", description="章立て", instructions="x", defer_loading=True)
            ],
        )

        events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        assert not [e for e in events if isinstance(e, ToolCallStarted | ToolInputAvailable)]


class TestFigureKindsEnabled:
    """回答には図を書かせず、図の種類の書き方だけを読み込めるようにする（デスクトップ版のスライド）"""

    async def test_図の種類の一覧だけを渡し_回答の図の指示は渡さない(self) -> None:
        instructions: list[str] = []
        engine = PydanticAIChatEngine(
            model=TestFiguresEnabled._loading_figure_model([], "答えです。", [], instructions),
            figure_kinds_enabled=True,
        )

        _ = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        assert "- figure-bars: " in instructions[0]
        assert FIGURE_INSTRUCTIONS not in instructions[0]

    async def test_図の種類の読み込みは渡した上限とは別の枠で数える(self) -> None:
        engine = PydanticAIChatEngine(
            model=TestFiguresEnabled._loading_figure_model(
                ["figure-bars", "figure-tree", "figure-steps"], "答えです。", [], []
            ),
            figure_kinds_enabled=True,
            usage_limits=UsageLimits(request_limit=1, tool_calls_limit=0),
        )

        events = [e async for e in engine.stream_response("質問", (), resolved_scope=None)]

        assert "".join(e.content for e in events if isinstance(e, TextDelta)) == "答えです。"
