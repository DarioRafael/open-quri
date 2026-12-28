"""共有フィクスチャ: フェイク埋め込みとテスト用教材索引、API テスト用フィクスチャ"""

import json
import sqlite3
import zlib
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from quri_chat_core.application.chat_engine_event import SourceDocument as EngineSourceDocument
from quri_chat_core.application.chat_engine_event import TextDelta
from quri_chat_core.domain.entities.message import Message
from quri_chat_core.domain.value_objects.resolved_scope import ResolvedScope

from src.config import AgentSettings
from src.infrastructure.index_builder import build_index
from src.infrastructure.index_db import EmbeddingModel, connect_index
from src.main import create_app

FAKE_EMBEDDING_DIMENSIONS = 32
FAKE_EMBEDDING_MODEL = EmbeddingModel(name="fake-trigram", dimensions=FAKE_EMBEDDING_DIMENSIONS)

NN_TEXT = (
    "ニューラルネットワークは脳の神経回路を模した計算モデルである。"
    "パーセプトロンは最も単純なニューラルネットワークである。"
    "学習には gradient descent と呼ばれる最適化手法を用いる。"
    "誤差逆伝播法は勾配を効率的に計算するアルゴリズムである。"
    "活性化関数にはシグモイド関数や ReLU が使われる。"
    "多層パーセプトロンは隠れ層を持つことで非線形な問題を解ける。"
    "重みの初期化は学習の収束速度に大きく影響する。"
    "学習率の設定が大きすぎると発散し、小さすぎると収束が遅くなる。"
    "過学習を防ぐために正則化やドロップアウトが用いられる。"
    "ミニバッチ学習は計算効率と収束の安定性のバランスを取る手法である。"
    "損失関数には回帰なら二乗誤差、分類なら交差エントロピーを使うことが多い。"
    "検証データでの性能を監視して早期終了を行うことも一般的である。"
)

CNN_TEXT = (
    "畳み込みニューラルネットワークは画像認識で高い性能を発揮する。"
    "畳み込み層はフィルタを用いて画像の局所的な特徴を抽出する。"
    "プーリング層は特徴マップを縮小して計算量を減らす。"
    "画像認識のベンチマークとして ImageNet がよく使われる。"
)

PROB_TEXT = (
    "確率論は不確実性を数学的に扱う学問である。"
    "ベイズの定理は事前確率と尤度から事後確率を計算する。"
    "条件付き確率は事象 A が起きたという条件の下での事象 B の確率である。"
)

HIDDEN_TEXT = "非公開ドラフト教材のテキストである。シークレットキーワードを含む。"

MANIFEST = {
    "courses": [
        {
            "slug": "ml-basics",
            "title": "機械学習入門",
            "lectures": [
                {
                    "slug": "nn",
                    "title": "ニューラルネットワーク",
                    "materials": [
                        {
                            "title": "NN 講義ノート",
                            "file": "nn.txt",
                            "google_drive_file_id": "1ud1Qqea58a_dstGbiPvdOSFh90n2x0IU",
                        },
                        {"title": "非公開ドラフト", "file": "draft.txt", "visible": False},
                    ],
                },
                {
                    "slug": "cv",
                    "title": "画像認識",
                    "materials": [{"title": "CNN 講義ノート", "file": "cnn.txt"}],
                },
            ],
        },
        {
            "slug": "stats",
            "title": "統計学",
            "lectures": [
                {
                    "slug": "prob",
                    "title": "確率論",
                    "materials": [{"title": "確率論講義ノート", "file": "prob.txt"}],
                }
            ],
        },
    ]
}


class FakeEmbedder:
    """文字トライグラムのハッシュに基づく決定論的なフェイク埋め込み。

    共通する部分文字列が多いテキストほどコサイン類似度が高くなるため、
    実際の埋め込みなしで「意味的に近い順」の検証ができる。
    model を渡すと、そのモデルの名前と次元数で埋め込んだことにする（索引の照合のテスト用）。
    """

    def __init__(self, model: EmbeddingModel = FAKE_EMBEDDING_MODEL):
        self.model = model

    async def embed(self, text: str) -> list[float]:
        return self._vector(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def _vector(self, text: str) -> list[float]:
        dimensions = self.model.dimensions
        vec = [0.0] * dimensions
        for i in range(max(len(text) - 2, 1)):
            trigram = text[i : i + 3]
            vec[zlib.crc32(trigram.encode("utf-8")) % dimensions] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]


class FakeChatEngine:
    """テスト用フェイクチャットエンジン。

    決定論的にテキストを返す。citations はオプションで注入できる。
    """

    def __init__(
        self,
        response_text: str = "テスト応答です。",
        citations: list[EngineSourceDocument] | None = None,
    ):
        self._response_text = response_text
        self._citations = citations or []
        # 呼び出しごとに受け取った画面の表示言語（response_locale）
        self.response_locales: list[str | None] = []

    async def stream_response(
        self,
        message: str,  # noqa: ARG002
        history: tuple[Message, ...],  # noqa: ARG002
        resolved_scope: ResolvedScope | None = None,  # noqa: ARG002
        *,
        response_locale: str | None = None,
    ) -> AsyncIterator:
        self.response_locales.append(response_locale)
        yield TextDelta(content=self._response_text)
        for citation in self._citations:
            yield citation


def write_fixture_materials(materials_dir: Path) -> None:
    """テスト用教材ディレクトリ（manifest.json + .txt）を書き出す"""
    materials_dir.mkdir(parents=True, exist_ok=True)
    (materials_dir / "manifest.json").write_text(
        json.dumps(MANIFEST, ensure_ascii=False), encoding="utf-8"
    )
    (materials_dir / "nn.txt").write_text(NN_TEXT, encoding="utf-8")
    (materials_dir / "draft.txt").write_text(HIDDEN_TEXT, encoding="utf-8")
    (materials_dir / "cnn.txt").write_text(CNN_TEXT, encoding="utf-8")
    (materials_dir / "prob.txt").write_text(PROB_TEXT, encoding="utf-8")


@pytest.fixture
def materials_dir(tmp_path: Path) -> Path:
    path = tmp_path / "materials"
    write_fixture_materials(path)
    return path


@pytest.fixture
async def index_path(materials_dir: Path, tmp_path: Path) -> Path:
    path = tmp_path / "index.sqlite"
    await build_index(materials_dir, path, FakeEmbedder())
    return path


@pytest.fixture
async def index_conn(index_path: Path) -> AsyncIterator[sqlite3.Connection]:
    conn = connect_index(index_path)
    yield conn
    conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# API テスト用フィクスチャ
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def chat_db_path(tmp_path: Path) -> Path:
    """チャット DB 用一時パス"""
    return tmp_path / "chat.sqlite"


@pytest.fixture
def agent_settings(index_path: Path, chat_db_path: Path, tmp_path: Path) -> AgentSettings:
    """テスト用設定（fake API キー + model 名、テスト用 index.sqlite）"""
    return AgentSettings(
        openai_api_key="sk-fake-test-key",
        answer_agent_model_name="gpt-4o-mini",
        index_db_path=str(index_path),
        chat_db_path=str(chat_db_path),
        materials_dir=str(tmp_path / "materials"),
        public_base_url="http://testserver",
        cors_origins="http://localhost:5173",
    )


@pytest.fixture
def fake_engine() -> FakeChatEngine:
    """デフォルトのフェイクチャットエンジン"""
    return FakeChatEngine()


@pytest.fixture
def agent_app(
    agent_settings: AgentSettings,
    fake_engine: FakeChatEngine,
    index_conn: sqlite3.Connection,
) -> FastAPI:
    """テスト用 FastAPI アプリ（フェイクエンジン + テスト索引 DB）"""
    return create_app(agent_settings, chat_engine=fake_engine, index_conn=index_conn)


@pytest.fixture
async def client(agent_app: FastAPI) -> AsyncIterator[AsyncClient]:
    """テスト用 HTTP クライアント"""
    async with AsyncClient(
        transport=ASGITransport(app=agent_app), base_url="http://testserver"
    ) as c:
        yield c


def parse_sse_events(body: str) -> list[dict]:
    """SSE レスポンスボディをイベントのリストにパースする"""
    import json as _json

    events = []
    for chunk in body.split("\n\n"):
        chunk = chunk.strip()
        if not chunk.startswith("data: "):
            continue
        payload = chunk[len("data: ") :]
        if payload == "[DONE]":
            continue
        events.append(_json.loads(payload))
    return events
