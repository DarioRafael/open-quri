"""AgentSettings - アプリケーション設定"""

from typing import Literal

from pydantic_settings import BaseSettings

# チャット応答と質問の埋め込みに使う API の提供元。索引を作るときにも同じ値を使う
LlmProviderName = Literal["openai", "gemini"]

# separate: keyword_search と vector_search を別々の検索として使う（matsuolab/quri と同じ）
# hybrid: どちらのツールでも、用語集で教材の日本語に直したクエリでキーワード検索（idf 重み付け）と
#         ベクトル検索の両方を実行し、順位を統合して返す（日本語以外の質問でも教材が見つかるように）
SearchMode = Literal["separate", "hybrid"]


class AgentSettings(BaseSettings):
    """アプリケーション設定"""

    llm_provider: LlmProviderName = "openai"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    answer_agent_model_name: str = ""
    index_db_path: str = "data/index.sqlite"
    chat_db_path: str = "data/chat.sqlite"
    materials_dir: str = "data/materials"
    public_base_url: str = "http://localhost:8001"
    cors_origins: str = "http://localhost:5173"
    # 1 にすると、質問ごとに回答までの流れをターミナルと quri_trace_file（JSONL）に書き出す
    quri_trace: bool = False
    quri_trace_file: str = "data/traces.jsonl"
    search_mode: SearchMode = "separate"
    # 教材の用語の対訳表（日本語・スペイン語・英語のタブ区切り）。search_mode=hybrid のときに使う。空なら使わない
    glossary_path: str = ""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    def require_api_key(self) -> str:
        """LLM_PROVIDER に対応する API キーを返す。

        Raises:
            RuntimeError: そのキーが未設定の場合（設定方法を案内する）
        """
        match self.llm_provider:
            case "openai":
                api_key, env_name, placeholder = self.openai_api_key, "OPENAI_API_KEY", "openai"
            case "gemini":
                api_key, env_name, placeholder = self.gemini_api_key, "GEMINI_API_KEY", "gemini"
        if not api_key:
            raise RuntimeError(
                f"{env_name} が設定されていません（LLM_PROVIDER={self.llm_provider}）。\n"
                ".env ファイルに以下を設定してください:\n"
                f"  {env_name}=<your-{placeholder}-api-key>"
            )
        return api_key
