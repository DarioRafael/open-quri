"""言語をまたぐ教材検索 - 用語集によるクエリ拡張とハイブリッド検索

教材は日本語で書かれているため、英語やスペイン語の質問からエージェントが作る検索クエリ
（"puerta de calidad" など）は、キーワード検索では教材の「品質ゲート」に一致しない。
ここでは次の二つで、質問の言語によらず同じ教材が見つかるようにする。

- `Glossary`: 教材の用語の対訳表（日本語・スペイン語・英語）で、クエリ中の用語を
  教材の日本語の用語に置き換える。「clase 8」「lecture 8」は教材の表記「第8回」に直す。
  辞書を引くだけなので、モデルを呼ばず、毎回同じ結果になる。
- `HybridRetriever`: キーワード検索とベクトル検索を両方実行し、
  Reciprocal Rank Fusion（順位の逆数の和）で一つの結果にまとめる。
  エージェントがどちらの検索ツールを選んでも、両方の長所が効く。

どちらも `Retriever` Protocol（`quri_chat_core.retriever`）だけに依存し、検索の実装には依存しない。
"""

import asyncio
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from quri_chat_core.domain.retrieval import RetrievedBlock
from quri_chat_core.retriever import Retriever

# キーワード検索のトークン上限（matsuolab/quri の keyword_search と同じ）
_MAX_KEYWORD_TOKENS = 8

_JAPANESE_RUN = re.compile(r"[\u3040-\u30ff\u3400-\u9fff々ー]{2,}")
_JAPANESE_CHAR = re.compile(r"[\u3040-\u30ff\u3400-\u9fff々ー]")
_LATIN_WORD = re.compile(r"[a-z0-9][a-z0-9_.]*")
# 「clase 8」「lecture 8」「8ª clase」などを回の番号として読む
_LECTURE_NUMBER = re.compile(
    r"\b(?:clase|leccion|lecture|session|sesion|class|dia|day)\s*(\d{1,2})\b"
    r"|\b(\d{1,2})\s*(?:a|o|th|st|nd|rd)?\s*(?:clase|leccion|lecture|sesion|session)\b"
)

# 検索の手がかりにならない機能語（スペイン語・英語）。語彙に含まれていても残さない
_STOP_WORDS = frozenset(
    """a al algo como con cual cuales cuando de del el ella en entre es esta este esto hay la las lo los me mi para
    pero por que se si sin sobre su sus te tu un una uno y o u ya hacer hace hago puedo debo tengo
    the an and or of to in on for with is are was be do does did how what which when where why who can i my
    you your it this that from at by as if should would there they them their many much more most made make
    use using used out about into than then also just only some any all each other such these those has have had
    not no yes get got go going need want watch know see show tell give take its we our us will been being
    very well way new one two three first last per via between after before during over under up down still
    definition define mean meaning happen explain difference different same""".split()
)


def _fold(text: str) -> str:
    """小文字にし、アクセントを外す（regresión → regresion）"""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _stem(word: str) -> str:
    """複数形を単数形にそろえる粗い規則。用語集とクエリの両方に同じ規則を使う。

    servidores / servidor → servidor、cases / case → case
    """
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) > 4 and word.endswith("e") and word[-2] in "rlnd":
        word = word[:-1]
    return word


def _words(text: str) -> list[str]:
    return [_stem(w) for w in _LATIN_WORD.findall(_fold(text))]


_STOP_STEMS = _STOP_WORDS | {_stem(w) for w in _STOP_WORDS}


@dataclass(frozen=True)
class QueryExpansion:
    """クエリを教材の言葉に直した結果"""

    original: str
    japanese_terms: tuple[str, ...]
    kept_tokens: tuple[str, ...]

    def keyword_query(self) -> str:
        """キーワード検索用: 回の表記と日本語の用語を先に、教材に出てくる英字の語を後に並べる"""
        tokens = [f'"{t}"' if " " in t else t for t in (*self.japanese_terms, *self.kept_tokens)]
        return " ".join(tokens[:_MAX_KEYWORD_TOKENS]) or self.original

    def vector_query(self) -> str:
        """ベクトル検索用: 元の文の意味を残し、元の文にない日本語の用語だけを括弧で足す"""
        added = [term for term in self.japanese_terms if term not in self.original]
        if not added:
            return self.original
        return f"{self.original} ({' '.join(added)})"


class Glossary:
    """教材の用語の対訳表（1 行 = 日本語・スペイン語・英語の 3 列のタブ区切り）

    各列は `|` 区切りで別名を並べられ、日本語の列の先頭が検索に使う用語になる。
    `#` で始まる行と空行は読み飛ばす。
    """

    def __init__(self, entries: Iterable[tuple[str, Iterable[str]]], vocabulary: frozenset[str]):
        """
        Args:
            entries: （教材の日本語の用語, その別名（スペイン語・英語））の並び
            vocabulary: 教材に出てくる英字の語。用語集にない語のうち、これに含まれるものだけ
                キーワード検索に残す（"MLflow" や "git" は残し、"comando" は捨てる）
        """
        self._aliases: dict[tuple[str, ...], str] = {}
        for japanese, aliases in entries:
            for alias in aliases:
                key = tuple(_words(alias))
                if key:
                    self._aliases.setdefault(key, japanese)
        self._max_words = max((len(k) for k in self._aliases), default=1)
        self._vocabulary = vocabulary

    @classmethod
    def from_tsv(cls, path: Path | str, *, vocabulary: frozenset[str] = frozenset()) -> "Glossary":
        entries: list[tuple[str, list[str]]] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            columns = (line.split("\t") + ["", "", ""])[:3]
            japanese = columns[0].split("|")[0].strip()
            aliases = [a.strip() for column in columns[1:] for a in column.split("|") if a.strip()]
            if japanese:
                entries.append((japanese, aliases))
        return cls(entries, vocabulary)

    @staticmethod
    def vocabulary_from_texts(texts: Iterable[str]) -> frozenset[str]:
        """日本語の本文に混ざって出てくる英字の語（コマンド名・製品名など）を集める。

        英語だけの文（論文の引用など）は一般的な英単語ばかりで、残すと検索を乱すので数えない。
        """
        vocabulary: set[str] = set()
        for text in texts:
            if len(_JAPANESE_CHAR.findall(text)) <= 0.3 * len(text):
                continue
            vocabulary.update(
                w for w in _words(text) if len(w) >= 3 and not w.isdigit() and w not in _STOP_STEMS
            )
        return frozenset(vocabulary)

    def expand(self, query: str) -> QueryExpansion:
        terms: list[str] = [
            f"第{int(m.group(1) or m.group(2))}回" for m in _LECTURE_NUMBER.finditer(_fold(query))
        ]
        kept: list[str] = []
        words = _words(query)
        i = 0
        while i < len(words):
            for n in range(min(self._max_words, len(words) - i), 0, -1):
                japanese = self._aliases.get(tuple(words[i : i + n]))
                if japanese:
                    terms.append(japanese)
                    i += n
                    break
            else:
                word = words[i]
                if word not in _STOP_STEMS and not re.fullmatch(r"\d{1,2}", word):
                    if word in self._vocabulary or re.search(r"[0-9_.]", word):
                        kept.append(word)
                i += 1
        terms += _JAPANESE_RUN.findall(query)
        return QueryExpansion(
            original=query,
            japanese_terms=tuple(dict.fromkeys(terms)),
            kept_tokens=tuple(dict.fromkeys(kept)),
        )


class HybridRetriever:
    """キーワード検索とベクトル検索を Reciprocal Rank Fusion で一つにまとめる Retriever

    RRF: ブロック d のスコア = Σ_検索 1 / (k + 順位(d))。どちらの検索でも上位にあるブロックが先頭になる。
    スコアの尺度が違う検索（一致数とコサイン類似度）でも、順位だけを使うので調整がいらない。
    """

    def __init__(
        self,
        keyword: Retriever,
        vector: Retriever,
        glossary: Glossary | None,
        *,
        top_k: int = 5,
        rrf_k: int = 60,
    ):
        self._keyword = keyword
        self._vector = vector
        self._glossary = glossary
        self._top_k = top_k
        self._rrf_k = rrf_k

    async def search(
        self,
        query: str,
        course_slug: str | None = None,
        lecture_slug: str | None = None,
    ) -> list[RetrievedBlock]:
        if self._glossary is not None:
            expansion = self._glossary.expand(query)
            keyword_query, vector_query = expansion.keyword_query(), expansion.vector_query()
        else:
            keyword_query = vector_query = query
        keyword_results, vector_results = await asyncio.gather(
            self._keyword.search(keyword_query, course_slug, lecture_slug),
            self._vector.search(vector_query, course_slug, lecture_slug),
        )
        scores: dict[object, float] = {}
        blocks: dict[object, RetrievedBlock] = {}
        for results in (keyword_results, vector_results):
            for rank, block in enumerate(results, start=1):
                scores[block.block_id] = scores.get(block.block_id, 0.0) + 1 / (self._rrf_k + rank)
                blocks.setdefault(block.block_id, block)
        ranked = sorted(scores, key=lambda block_id: scores[block_id], reverse=True)
        return [blocks[block_id] for block_id in ranked[: self._top_k]]
