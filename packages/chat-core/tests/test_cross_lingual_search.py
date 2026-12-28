"""言語をまたぐ教材検索（用語集によるクエリ拡張とハイブリッド検索）のテスト"""

from pathlib import Path
from uuid import UUID, uuid4

import pytest

from quri_chat_core.cross_lingual_search import Glossary, HybridRetriever
from quri_chat_core.domain.retrieval import RetrievedBlock

_TSV = """# ja\tes\ten
品質ゲート|ゲート\tpuerta de calidad|gate\tquality gate|gate
退行|退行ケース\tregresión|caso de regresión\tregression|regression case
ブランチ\trama\tbranch
サーバー\tservidor\tserver
起動\tiniciar|levantar\tstart|launch
LLM採点\tjuez LLM\tLLM as a judge
"""


@pytest.fixture
def glossary(tmp_path: Path) -> Glossary:
    path = tmp_path / "glossary.tsv"
    path.write_text(_TSV, encoding="utf-8")
    return Glossary.from_tsv(path, vocabulary=frozenset({"mlflow", "git"}))


class TestGlossaryExpand:
    def test_スペイン語の用語を教材の日本語の用語に置き換える(self, glossary: Glossary) -> None:
        expansion = glossary.expand("¿Qué es la puerta de calidad?")

        assert expansion.japanese_terms == ("品質ゲート",)

    def test_英語の複数語の用語も一つの日本語の用語になる(self, glossary: Glossary) -> None:
        expansion = glossary.expand("What should I watch out for when using an LLM as a judge?")

        assert expansion.japanese_terms == ("LLM採点",)

    def test_アクセントの有無と複数形を区別しない(self, glossary: Glossary) -> None:
        expansion = glossary.expand("casos de regresion y servidores")

        assert expansion.japanese_terms == ("退行", "サーバー")

    def test_回の番号を教材の表記に直す(self, glossary: Glossary) -> None:
        assert glossary.expand("servidor de la clase 8").japanese_terms[0] == "第8回"
        assert glossary.expand("lecture 7 branch").japanese_terms[0] == "第7回"

    def test_教材に出てくる英字の語は残し_それ以外の語は捨てる(self, glossary: Glossary) -> None:
        expansion = glossary.expand("comando para levantar el servidor de MLflow")

        assert expansion.japanese_terms == ("起動", "サーバー")
        assert expansion.kept_tokens == ("mlflow",)

    def test_クエリ中の日本語はそのまま残す(self, glossary: Glossary) -> None:
        expansion = glossary.expand("¿Qué es 退行ケース?")

        assert "退行ケース" in expansion.japanese_terms

    def test_キーワード検索用のクエリは回と用語を先に並べ_8語までにする(
        self, glossary: Glossary
    ) -> None:
        expansion = glossary.expand("git rama clase 8 puerta de calidad")

        assert expansion.keyword_query() == "第8回 ブランチ 品質ゲート git"

    def test_ベクトル検索用のクエリは元の文に日本語の用語を足す(self, glossary: Glossary) -> None:
        expansion = glossary.expand("¿Cómo inicio el servidor?")

        assert expansion.vector_query() == "¿Cómo inicio el servidor? (サーバー)"

    def test_日本語の質問ではベクトル検索用のクエリに同じ用語を重ねない(
        self, glossary: Glossary
    ) -> None:
        assert glossary.expand("パーセプトロン").vector_query() == "パーセプトロン"
        assert glossary.expand("退行ケース branch").vector_query() == "退行ケース branch (ブランチ)"

    def test_用語が見つからなければ元のクエリをそのまま使う(self, glossary: Glossary) -> None:
        expansion = glossary.expand("hola")

        assert expansion.keyword_query() == "hola"
        assert expansion.vector_query() == "hola"

    def test_語彙は日本語の本文に混ざる英字の語だけを集める(self) -> None:
        vocabulary = Glossary.vocabulary_from_texts(
            [
                "MLflow サーバーを起動する",
                "uv run pytest でテストを実行する",
                "All English text only",
            ]
        )

        assert {"mlflow", "run", "pytest"} <= vocabulary
        assert "english" not in vocabulary


def _block(block_id: UUID, source: str = "keyword") -> RetrievedBlock:
    return RetrievedBlock(
        block_id=block_id,
        content="本文",
        retrieval_source=source,  # type: ignore[arg-type]
        title="教材",
        material_id=UUID("11111111-1111-1111-1111-111111111111"),
        visible=True,
        source_uri="x.pdf",
        score=1.0,
    )


class _FakeRetriever:
    def __init__(self, blocks: list[RetrievedBlock]):
        self.blocks = blocks
        self.calls: list[tuple[str, str | None, str | None]] = []

    async def search(
        self, query: str, course_slug: str | None = None, lecture_slug: str | None = None
    ) -> list[RetrievedBlock]:
        self.calls.append((query, course_slug, lecture_slug))
        return self.blocks


class TestHybridRetriever:
    async def test_両方の検索に上位で出たブロックが先頭になる(self, glossary: Glossary) -> None:
        a, b, c = uuid4(), uuid4(), uuid4()
        keyword = _FakeRetriever([_block(a), _block(b)])
        vector = _FakeRetriever([_block(b, "vector"), _block(c, "vector")])
        retriever = HybridRetriever(keyword, vector, glossary, top_k=5)

        results = await retriever.search("rama")

        assert [r.block_id for r in results][0] == b
        assert {r.block_id for r in results} == {a, b, c}

    async def test_それぞれの検索に拡張したクエリとスコープを渡す(self, glossary: Glossary) -> None:
        keyword = _FakeRetriever([])
        vector = _FakeRetriever([])
        retriever = HybridRetriever(keyword, vector, glossary)

        await retriever.search("rama de la clase 8", course_slug="c", lecture_slug="l")

        assert keyword.calls == [("第8回 ブランチ", "c", "l")]
        assert vector.calls == [("rama de la clase 8 (第8回 ブランチ)", "c", "l")]

    async def test_top_k_件までに絞る(self, glossary: Glossary) -> None:
        keyword = _FakeRetriever([_block(uuid4()) for _ in range(4)])
        vector = _FakeRetriever([_block(uuid4(), "vector") for _ in range(4)])
        retriever = HybridRetriever(keyword, vector, glossary, top_k=3)

        assert len(await retriever.search("rama")) == 3

    async def test_用語集がなくても両方の検索を統合する(self) -> None:
        a, b = uuid4(), uuid4()
        keyword = _FakeRetriever([_block(a)])
        vector = _FakeRetriever([_block(b, "vector")])
        retriever = HybridRetriever(keyword, vector, None)

        results = await retriever.search("rama")

        assert keyword.calls[0][0] == "rama"
        assert {r.block_id for r in results} == {a, b}
