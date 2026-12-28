"""ユーザー設定 API のテスト"""

from uuid import uuid4

from httpx import AsyncClient

from tests.conftest import FakeChatEngine


class TestGetUserSettings:
    """GET /v1/users/me/settings"""

    async def test_デフォルトのdisplay_localeはjaである(self, client: AsyncClient) -> None:
        response = await client.get("/v1/users/me/settings")
        assert response.status_code == 200
        data = response.json()
        assert data["display_locale"] == "ja"


class TestPatchUserSettings:
    """PATCH /v1/users/me/settings"""

    async def test_display_localeを変更できる(self, client: AsyncClient) -> None:
        response = await client.patch("/v1/users/me/settings", json={"display_locale": "en"})
        assert response.status_code == 204

    async def test_変更後にGETするとenになる(self, client: AsyncClient) -> None:
        await client.patch("/v1/users/me/settings", json={"display_locale": "en"})
        response = await client.get("/v1/users/me/settings")
        assert response.status_code == 200
        assert response.json()["display_locale"] == "en"

    async def test_jaに戻せる(self, client: AsyncClient) -> None:
        await client.patch("/v1/users/me/settings", json={"display_locale": "en"})
        await client.patch("/v1/users/me/settings", json={"display_locale": "ja"})
        response = await client.get("/v1/users/me/settings")
        assert response.json()["display_locale"] == "ja"

    async def test_スペイン語に変更できる(self, client: AsyncClient) -> None:
        await client.patch("/v1/users/me/settings", json={"display_locale": "es"})
        response = await client.get("/v1/users/me/settings")
        assert response.json()["display_locale"] == "es"

    async def test_demo_apiが対応していない言語コードは422になる(self, client: AsyncClient) -> None:
        # demo-api は learning-app に辞書がある 6 言語のみ対応（available-locales が返す集合の外）
        response = await client.patch("/v1/users/me/settings", json={"display_locale": "ko"})
        assert response.status_code == 422

    async def test_未対応の言語コードでは設定が変更されない(self, client: AsyncClient) -> None:
        await client.patch("/v1/users/me/settings", json={"display_locale": "ko"})
        response = await client.get("/v1/users/me/settings")
        assert response.json()["display_locale"] == "ja"

    async def test_パターンに違反する言語コードは422になる(self, client: AsyncClient) -> None:
        response = await client.patch("/v1/users/me/settings", json={"display_locale": "EN"})
        assert response.status_code == 422


class TestListMyAvailableLocales:
    """GET /v1/users/me/available-locales"""

    async def test_対応言語一覧が昇順で返る(self, client: AsyncClient) -> None:
        response = await client.get("/v1/users/me/available-locales")
        assert response.status_code == 200
        assert response.json() == {"locales": ["ar", "en", "es", "fr", "hi", "ja"]}


class TestPutUsersMe:
    """PUT /v1/users/me"""

    async def test_200とexternal_idが返る(self, client: AsyncClient) -> None:
        response = await client.put("/v1/users/me")
        assert response.status_code == 200
        assert response.json() == {"external_id": "00000000-0000-0000-0000-000000000001"}

    async def test_冪等である(self, client: AsyncClient) -> None:
        r1 = await client.put("/v1/users/me")
        r2 = await client.put("/v1/users/me")
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r1.json() == r2.json()


class TestDisplayLocaleReachesChat:
    """画面の表示言語をチャットに渡す（質問の言語を決められないときの回答の言語）"""

    async def test_チャットに画面の表示言語を渡す(
        self, client: AsyncClient, fake_engine: FakeChatEngine
    ) -> None:
        await client.patch("/v1/users/me/settings", json={"display_locale": "es"})

        response = await client.post(
            "/v1/chat", json={"message": "uv run pytest", "request_token": str(uuid4())}
        )

        assert response.status_code == 200
        assert fake_engine.response_locales == ["es"]

    async def test_表示言語を変えていなければjaを渡す(
        self, client: AsyncClient, fake_engine: FakeChatEngine
    ) -> None:
        await client.post("/v1/chat", json={"message": "LoRA?", "request_token": str(uuid4())})

        assert fake_engine.response_locales == ["ja"]
