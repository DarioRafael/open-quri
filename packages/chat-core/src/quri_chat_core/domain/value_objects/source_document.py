"""SourceDocument 値オブジェクト

エンジンが教材検索ツールを呼び出した場合に返す参照元教材の情報。
Message.citations の永続化対象でもある domain value object。
"""

from dataclasses import dataclass
from typing import Literal
from uuid import UUID

DocumentTypeLiteral = Literal["file", "link"]


def is_external_link_uri(source_uri: str) -> bool:
    """ブラウザの別タブで開ける外部リンク URL かを判定する。

    HTTP(S) スキームのみを外部リンクとみなす。FileDocument の source_uri（s3:// 等）や
    HTTP(S) 以外のスキームは False になる。

    LinkDocument / FileDocument の推定（streaming 経路）と、AC4（非 HTTP(S) の
    LinkDocument を引用元から除外する）の判定基準を 1 箇所に集約するための共有関数。
    """
    return source_uri.startswith(("http://", "https://"))


@dataclass(frozen=True)
class SourceDocument:
    """参照元教材ドキュメント

    エンジンが教材検索ツール（keyword_search / vector_search）を呼び出した場合、
    TextDelta ストリーム完了後に yield される。
    Message.citations の永続化対象でもある。

    NOTE: document_type / source_uri は streaming 経路で in-memory に保持する値。
    永続化（thread JSONB）には保存せず、履歴取得時は material_id から最新の materials を
    都度参照することで citation 表示を常に最新化している（#678）。
    """

    source_type: str
    media_type: str
    title: str
    excerpt: str
    material_id: UUID
    document_type: DocumentTypeLiteral = "file"
    source_uri: str = ""
    page_number: int | None = None
    # 引用した教材の本文の言語（ja / en など）。学習者の言語と違うときに画面で示す。判定できなければ None
    document_locale: str | None = None

    def is_external_link(self) -> bool:
        """HTTP(S) で開ける LinkDocument の引用元かを判定する。

        AC4: 非 HTTP(S) スキーマの LinkDocument は引用元として表示しないため、
        この判定で False になる引用は API レスポンスから除外する。
        """
        return self.document_type == "link" and is_external_link_uri(self.source_uri)

    def external_url(self) -> str | None:
        """LinkDocument の外部 URL を返す。HTTP(S) でない場合や FileDocument の場合は None。"""
        return self.source_uri if self.is_external_link() else None
