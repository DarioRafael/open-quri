"""回答の言語を決めるロジックのテスト

教材と検索結果は日本語なので、モデルに任せると質問と違う言語（日本語）で答えることがある。
質問の言語をコードで判定し、その言語で答えるよう毎回の指示に入れる。
"""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.value_objects.message_id import MessageId
from quri_chat_core.domain.value_objects.message_role import MessageRole
from quri_chat_core.infrastructure.response_language import (
    resolve_response_language,
    response_language_instruction,
)


def _message(role: MessageRole, content: str) -> Message:
    return Message(
        id=MessageId(uuid4()),
        role=role,
        content=content,
        sent_at=datetime(2026, 12, 22, tzinfo=UTC),
    )


class TestResolveResponseLanguage:
    @pytest.mark.parametrize(
        ("message", "expected"),
        [
            ("第8回の品質ゲートの段階0と段階1の違いは？", "ja"),
            ("LoRA では何を固定して、何を学習する？", "ja"),
            ("Codespaces を停止する方法は？", "ja"),
            ("In lecture 8, what is the difference between stage 0 and stage 1?", "en"),
            ("How do I stop Codespaces?", "en"),
            ("En la clase 8, ¿qué diferencia hay entre la etapa 0 y la etapa 1?", "es"),
            ("¿Cómo detengo Codespaces?", "es"),
            ("Dans le cours 8, quelle est la différence entre l'étape 0 et l'étape 1 ?", "fr"),
            ("ما الفرق بين المرحلة 0 والمرحلة 1 في المحاضرة 8؟", "ar"),
            ("कक्षा 8 में चरण 0 और चरण 1 में क्या अंतर है?", "hi"),
        ],
    )
    def test_質問の文字と単語から言語を判定する(self, message: str, expected: str) -> None:
        assert resolve_response_language(message, ()) == expected

    def test_スペイン語と英語が混ざった質問は文の骨組みの言語にする(self) -> None:
        assert resolve_response_language("¿Cómo hago el deploy del modelo en AWS?", ()) == "es"

    def test_教材の日本語の用語を引用した質問は引用した側の言語にしない(self) -> None:
        assert resolve_response_language("¿Qué significa 退行ケース en la clase 8?", ()) == "es"
        assert resolve_response_language("What does 退行ケース mean in lecture 8?", ()) == "en"

    def test_手がかりのない短い質問は前の質問の言語にする(self) -> None:
        history = (
            _message(MessageRole.USER, "¿Qué se congela en LoRA?"),
            _message(MessageRole.ASSISTANT, "En LoRA se congelan los pesos originales."),
        )
        assert resolve_response_language("LoRA?", history) == "es"

    def test_前の回答の言語ではなく前の質問の言語を使う(self) -> None:
        history = (
            _message(MessageRole.USER, "¿Qué se congela en LoRA?"),
            _message(MessageRole.ASSISTANT, "LoRA では元の重みを固定します。"),
        )
        assert resolve_response_language("LoRA?", history) == "es"

    def test_どこにも手がかりがなければ決めない(self) -> None:
        assert resolve_response_language("uv run pytest", ()) is None
        assert resolve_response_language("```python\nprint(1)\n```", ()) is None

    def test_手がかりがなければ画面の表示言語にする(self) -> None:
        assert resolve_response_language("uv run pytest", (), fallback="es") == "es"

    def test_質問から判定できれば画面の表示言語より質問の言語を優先する(self) -> None:
        assert resolve_response_language("What is LoRA?", (), fallback="es") == "en"

    def test_前の質問の言語も画面の表示言語より優先する(self) -> None:
        history = (_message(MessageRole.USER, "What is LoRA?"),)
        assert resolve_response_language("LoRA?", history, fallback="es") == "en"

    def test_対応していない表示言語は使わない(self) -> None:
        assert resolve_response_language("uv run pytest", (), fallback="ko") is None


class TestResponseLanguageInstruction:
    def test_質問の言語で回答全体を書くよう指示する(self) -> None:
        instruction = response_language_instruction("es")
        assert "Spanish" in instruction
        assert "whole answer" in instruction

    def test_教材が日本語でも訳して答えるよう指示する(self) -> None:
        assert "Japanese" in response_language_instruction("en")

    def test_ほかの言語や文字を混ぜないよう指示する(self) -> None:
        assert "Do not mix in words or characters from any other language" in (
            response_language_instruction("es")
        )
