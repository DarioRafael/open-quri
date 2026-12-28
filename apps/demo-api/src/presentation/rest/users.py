"""ユーザー管理 API ルート"""

from fastapi import APIRouter, HTTPException, Response, status
from py_models import (
    AvailableLocalesResponse,
    CourseWithLectures,
    DisplayLocale,
    EnsureCurrentUserResponse,
    UpdateUserSettingsRequest,
    UserSettings,
)

from src.presentation.rest.dependencies import CatalogServiceDep, ThreadRepoDep

router = APIRouter(prefix="/v1/users", tags=["users"])

# open-quri のローカル demo-api は認証なしの単一ユーザーのため、固定 UUID を返す
# (quri 本体の users.external_id に相当する概念が存在しないための demo 用ダミー値)
DEMO_USER_EXTERNAL_ID = "00000000-0000-0000-0000-000000000001"

# open-quri の demo-api はコース登録を持たない単一ユーザーのため、
# quri 本体のようなコース対応言語の和集合ではなく、learning-app に画面の辞書がある
# 6 言語 (apps/learning-app/src/i18n/locales/*.json) を固定の対応言語集合とする。
# 教材が日本語だけでも、チャットは表示言語で答え、検索は言語をまたいで教材を探す
DEMO_AVAILABLE_LOCALES: frozenset[str] = frozenset({"ar", "en", "es", "fr", "hi", "ja"})


@router.put("/me", response_model=EnsureCurrentUserResponse)
async def ensure_current_user() -> EnsureCurrentUserResponse:
    """現在のユーザーの存在を保証する（open-quri: 単一ユーザーのため冪等 no-op）"""
    return EnsureCurrentUserResponse(external_id=DEMO_USER_EXTERNAL_ID)


@router.get("/me/settings", response_model=UserSettings)
async def get_my_user_settings(thread_repo: ThreadRepoDep) -> UserSettings:
    """ユーザー設定を取得する"""
    locale = await thread_repo.get_display_locale()
    return UserSettings(display_locale=DisplayLocale(locale))


@router.patch("/me/settings", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
async def update_my_user_settings(
    request: UpdateUserSettingsRequest,
    thread_repo: ThreadRepoDep,
) -> Response:
    """ユーザー設定を更新する"""
    if request.display_locale.root not in DEMO_AVAILABLE_LOCALES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported display_locale: {request.display_locale.root}",
        )
    await thread_repo.set_display_locale(request.display_locale.root)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/me/available-locales", response_model=AvailableLocalesResponse)
async def list_my_available_locales() -> AvailableLocalesResponse:
    """対応言語一覧を取得する（open-quri: demo が持つ教材言語の固定集合）"""
    return AvailableLocalesResponse(
        locales=[DisplayLocale(locale) for locale in sorted(DEMO_AVAILABLE_LOCALES)]
    )


@router.get("/me/courses")
async def list_my_courses(catalog: CatalogServiceDep) -> list[CourseWithLectures]:
    """受講中のコース一覧を返す（open-quri: index.sqlite に登録されている全コース）"""
    return await catalog.get_courses()
