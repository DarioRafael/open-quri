"""1 回の回答を書く言語を決め、その言語で答えるようモデルへの指示にする。

教材と検索結果は日本語なので、システムプロンプトの言語の規則だけでは、日本語以外で聞いても
日本語で答えることが多い（英語・スペイン語の質問の約半分以上）。言語の判定をモデルに任せず、
質問の文字と単語からコードで決めて、毎回の指示に明示する。
判定できる言語は、画面の言語（packages/contracts/locales/locales.json）と同じ 6 つ。
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.models import ModelRequestContext

from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.value_objects.message_role import MessageRole

ResponseLanguage = Literal["ja", "en", "es", "fr", "ar", "hi"]

_LANGUAGE_NAMES: dict[ResponseLanguage, str] = {
    "ja": "Japanese (日本語)",
    "en": "English",
    "es": "Spanish (español)",
    "fr": "French (français)",
    "ar": "Arabic (العربية)",
    "hi": "Hindi (हिन्दी)",
}

# コード・URL は言語の手がかりにならないので、判定の前に除く
_CODE_OR_URL = re.compile(r"```.*?```|`[^`]*`|https?://\S+", re.DOTALL)
_JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uff66-\uff9f]")
_ARABIC = re.compile(r"[\u0600-\u06ff]")
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_LATIN_WORD = re.compile(r"[a-zà-ÿœ']+")

# 3 言語で共通の語（de, la, que, en など）は入れない。どれか 1 つの言語にだけ現れる機能語にする
_FUNCTION_WORDS: dict[ResponseLanguage, frozenset[str]] = {
    "en": frozenset(
        "the and of to is in for with what how which when where why do does did can should "
        "i my you your are was this that it on there".split()
    ),
    "es": frozenset(
        "el los las del al qué cómo cuál cuáles cuándo dónde cuánto cuántos cuántas por para "
        "con una uno es está están son hay hago puedo y o pero lo mi mis también entre sobre "
        "hasta".split()
    ),
    "fr": frozenset(
        "le les des du et est une un pour avec dans sur je quelle quel quels quelles comment "
        "pourquoi où c'est l'étape qu'est-ce ce cette".split()
    ),
}
_ACCENTS: dict[ResponseLanguage, str] = {"es": "ñ¿¡áíóú", "fr": "èêàçùâîôœë"}

# 日本語の文字が、ラテン文字の文の中の引用（教材の用語など）にすぎないと見なす比
_QUOTED_TERM_RATIO = 2


def _latin_language(text: str) -> ResponseLanguage | None:
    words = _LATIN_WORD.findall(text)
    scores: dict[ResponseLanguage, int] = {
        lang: sum(word in vocab for word in words) for lang, vocab in _FUNCTION_WORDS.items()
    }
    for lang, accents in _ACCENTS.items():
        scores[lang] += sum(text.count(ch) for ch in accents)
    best = max(scores, key=lambda lang: scores[lang])
    ranked = sorted(scores.values(), reverse=True)
    if ranked[0] == 0 or ranked[0] == ranked[1]:
        return None
    return best


def _detect(text: str) -> ResponseLanguage | None:
    plain = _CODE_OR_URL.sub(" ", text)
    if len(_ARABIC.findall(plain)) >= 3:
        return "ar"
    if len(_DEVANAGARI.findall(plain)) >= 3:
        return "hi"
    lowered = plain.lower()
    japanese_chars = len(_JAPANESE.findall(plain))
    latin_letters = sum(len(word) for word in _LATIN_WORD.findall(lowered))
    latin = _latin_language(lowered)
    if latin is not None and latin_letters > _QUOTED_TERM_RATIO * japanese_chars:
        return latin
    if japanese_chars >= 2:
        return "ja"
    return latin


def detect_text_language(text: str) -> ResponseLanguage | None:
    """教材の本文などの言語を返す。決められないときは None。"""
    return _detect(text)


def resolve_response_language(
    message: str, history: Sequence[Message], *, fallback: str | None = None
) -> ResponseLanguage | None:
    """回答を書く言語を返す。決められないときは None（システムプロンプトの規則に任せる）。

    優先順位: 質問の言語 → 直前の学習者の質問の言語 → 画面の表示言語（fallback）。
    「LoRA?」のように手がかりのない短い質問は、直前の学習者の質問の言語を引き継ぐ。
    前の回答は日本語に流れていることがあるので、手がかりにしない。
    学習者が書いた言葉を優先し、画面の表示言語は最後の手がかりにする
    （日本語の画面で英語の質問をした人には英語で答える）。
    """
    language = _detect(message)
    if language is not None:
        return language
    for earlier in reversed(history):
        if earlier.role is MessageRole.USER:
            language = _detect(earlier.content)
            if language is not None:
                return language
    if fallback in _LANGUAGE_NAMES:
        return cast(ResponseLanguage, fallback)
    return None


def response_language_instruction(language: ResponseLanguage) -> str:
    """その言語で回答全体を書くよう、モデルへの指示文を返す。"""
    name = _LANGUAGE_NAMES[language]
    return (
        f"Response language for this turn: {name}. The student wrote in {name}. "
        f"Write the whole answer in {name}, even though the course materials and the search "
        "results are in Japanese: translate what you take from them. Keep Japanese only for "
        "names the student must find in the materials (material titles, UI labels, commands), "
        f"and add a {name} translation in parentheses the first time each one appears. "
        "Do not mix in words or characters from any other language or writing system."
    )


def response_language_reminder(language: ResponseLanguage) -> str:
    """ツールの結果（日本語）を読んだ直後に、回答の言語を思い出させる短い一文を返す。"""
    name = _LANGUAGE_NAMES[language]
    return (
        f"Reminder: the results above may be in Japanese, "
        f"but write your answer to the student in {name}."
    )


@dataclass
class ResponseLanguageReminder(AbstractCapability[Any]):
    """ツールの結果を返すリクエストの最後に、回答の言語を思い出させる一文を足す。

    最初の指示だけでは、長い日本語の検索結果を読んだあとに日本語へ流れることがある。
    モデルが最後に読む位置に置く。送るリクエストにだけ足し、会話の履歴には残さない。
    """

    language: ResponseLanguage

    async def before_model_request(
        self,
        ctx: RunContext[Any],  # noqa: ARG002 -- フックの呼び出しの形
        request_context: ModelRequestContext,
    ) -> ModelRequestContext:
        messages = request_context.messages
        last = messages[-1] if messages else None
        if not isinstance(last, ModelRequest) or not any(
            isinstance(part, ToolReturnPart) for part in last.parts
        ):
            return request_context
        reminded = replace(
            last,
            parts=[*last.parts, UserPromptPart(content=response_language_reminder(self.language))],
        )
        return replace(request_context, messages=[*messages[:-1], reminded])
