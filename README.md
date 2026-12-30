# open-quri

## Final Assignment Work

AIE2026 final assignment **PJTg01 — Multilingual Learning Experience on Quri**. Theme: *no language should be a
second-class language*. The course materials are in Japanese; this fork makes Quri answer learners in their own
language, find the right Japanese slide from a question in another language, and show where each citation comes from.
Spanish is the language studied in depth; the same code works for the six UI languages (ja, en, es, fr, ar, hi).

**What changed** (each item has its own commits and tests, on branch `feat/response-language`)

| # | Change | Where |
|---|---|---|
| 1 | Detect the language of the question in code and tell the model to answer in it, even when the search results are Japanese | `packages/chat-core/.../response_language.py` |
| 2 | Repeat a one-line language reminder right after each tool result (the last thing the model reads) | same file, `ResponseLanguageReminder` |
| 3 | Cross-language search: a ja/es/en glossary rewrites query terms into the course's Japanese, keyword search is weighted by IDF, and keyword + vector results are merged with Reciprocal Rank Fusion (`SEARCH_MODE=hybrid`) | `packages/chat-core/.../cross_lingual_search.py`, `apps/demo-api` |
| 4 | Display language in all six UI languages; when a message gives no clue (e.g. only a command), the chat answers in the learner's display language | `apps/demo-api`, `chat-core` |
| 5 | Citations carry the language of the cited material and the UI shows a `JA` label (tooltip "Material in Japanese", localized) when it differs from the display language | `chat-core`, `chat-presentation-adapters`, `learning-app` |

**How to run it**

- *Without an API key*: `pnpm install` then `pnpm dev:mock` (MSW mock mode). Ask about "backpropagation": the sample
  answer cites materials in English and French, so with the UI in Japanese the cards show `EN` and `FR`.
- *With a real model*: follow [起動](#起動) below (a free Gemini key is enough) and, in `apps/demo-api/.env`, also set
  `SEARCH_MODE=hybrid` and `GLOSSARY_PATH=glossary/ja_es_en.tsv`. Then `pnpm dev` and open http://localhost:5173.
  Without these two lines the search stays exactly as in matsuolab/quri
  (details: [apps/demo-api/README.md](apps/demo-api/README.md#言語をまたぐ検索)).
- *Switch the language*: user menu (bottom left) → Settings → Language → 日本語 / English / Español / Français /
  العربية / हिन्दी. The choice is saved on the server. The chat answers in the language you write in; the display
  language is used only when your message gives no clue (for example, a pasted command).

**Results** — 20 course questions written in Japanese, English and Spanish (60 answers), `gemini-3.5-flash-lite`,
graded by hand against the slide that holds the answer. *Usable* = correct **and** written in the language of the
question.

| Usable answers | Japanese | English | Spanish |
|---|---|---|---|
| Original open-quri | 16 / 20 | 1 / 20 | 8 / 20 |
| This fork | 18 / 20 | 18 / 20 | 17 / 20 |

- Exact McNemar test, original → fork: Spanish 11 better / 2 worse (p = 0.022); English 18 / 1 (p = 0.0001).
- Mean input tokens per answer 15,952 → 8,698: about **−39 % cost per answer** (USD 0.0056 → 0.0034 with
  Gemini 3.5 Flash-Lite; USD 0.0010 → 0.0006 with Amazon Nova Lite). For 200,000 learners × 30 questions a year:
  about USD 20,000 (Gemini) or USD 3,600 (Nova Lite).
- **Direct vs. through English.** The same 20 Spanish questions answered directly in Spanish, or answered in English
  and then machine-translated to Spanish: same accuracy (17 vs 18 correct), but the English pivot is 33 % slower,
  27 % more expensive, mixes "Lecture / Lección / Conferencia" for *clase*, and leaves English labels in 4 of 20
  answers. Answering directly gives the same content, faster, cheaper and in consistent Spanish.

**Targets** (set from the Japanese baseline and the references below; results on the 20 tuning questions / the 20 new questions)

| Target | Why | Result |
|---|---|---|
| 100 % of answers in the language of the question | A wrong-language answer is unusable; response-language errors are a known failure of cross-lingual RAG ([XRAG, 2025](https://arxiv.org/abs/2505.10089)) | 60 / 60 and 60 / 60 ✅ (original: 33 / 60 and 33 / 60) |
| Usable answers in English and Spanish ≥ the Japanese baseline (16 / 20 = 80 %) | Parity: a learner should not get worse help because of their language | en 90 % / 90 % ✅, es 85 % ✅ / 75 % ❌ |
| Right slide retrieved for Spanish within 2 questions of Japanese | Cross-lingual retrieval is the main error source in bilingual RAG ([Cross-Lingual Cost, 2025](https://arxiv.org/abs/2507.07543)) | es 10 vs ja 15, es 12 vs ja 17 ❌ |
| Median latency ≤ 10 s, p95 ≤ 15 s | 10 s is the limit for keeping the user's attention ([Nielsen](https://www.nngroup.com/articles/response-times-3-important-limits/)) | median ≤ 6.5 s, p95 ≤ 13.6 s ✅ |
| Cost per answer not higher than the original | Quri serves ~200,000 learners a year; multilingual support must not raise the bill | −39 % ✅ |
| Citation shows the material's language whenever it differs from the UI | The learner must know a source is in another language before opening it | unit tests + screenshots in ja / en / es ✅ |

Two targets are not met for Spanish. Retrieval: the glossary only covers 168 terms and the agent still writes many
search queries in Spanish (in one case only the word "レベル", without the lecture number). On the new questions, two
Spanish answers took the homework of lecture 8 for lectures 1 and 3; lectures 1 and 2 are titled 第一回 / 第二回
(kanji numerals), while the glossary rewrites "clase 1" as 第1回, so keyword search misses them. Next steps: map
lecture numbers to both spellings, grow the glossary from more lectures, let the agent query in Japanese and in the
question's language at once, and test a multilingual embedding model; then measure again on questions not used
before.

**Questions not used for tuning.** 20 new questions on other topics (MCP, LoRA memory, temperature, hallucination,
rubrics, course rules…), written after the glossary was built and never used to tune anything:

| Usable answers, new questions | Japanese | English | Spanish |
|---|---|---|---|
| Original open-quri | 15 / 20 | 3 / 20 | 4 / 20 |
| This fork | 19 / 20 | 18 / 20 | 15 / 20 |

McNemar, original → fork: Spanish 12 better / 1 worse (p = 0.003), English 15 / 0 (p = 0.00006), all 60 answers
31 / 1 (p < 0.0001). Mean input tokens per Spanish answer 13,885 → 8,760. One original Spanish answer came back in
Portuguese.

**Limitations.** Twenty questions per language is a small sample: differences of one or two answers are noise.
The small model still slips a stray Korean or Chinese character into about 1 in 20 answers; the extra instruction did
not remove it. The evaluation questions, traces and the course index are not in this repository because they are
derived from confidential course materials.

**What I would like you to evaluate**

1. Whether answering *directly* in the learner's language (instead of through English) is the right design for Quri.
2. The measurement: same questions in three languages, hand grading, McNemar tests, a held-out set, and the cost model.
3. That every change is small, tested, and off by default where it changes behaviour (`SEARCH_MODE`), so it can be
   merged into Quri step by step.

---

学習支援サービス Quri の一部を、オープンソースとして公開するリポジトリです。AI × 教育の実験的なアイディアを、誰でも手元で試せる状態にすることを目指します。

ライセンスは [Apache License 2.0](LICENSE) です。

## いま動かせるもの

1. **モックモード**: 受講者向け SPA **learning-app** を MSW のモックだけで単体起動。バックエンド・LLM の API キー・認証（Auth0）はいずれも不要
2. **RAG agent モード**: 単体で動く RAG agent（`apps/demo-api`）に learning-app を接続し、教材のローカル検索つきチャットを体験。必要なのは各自の OpenAI API キー、または Gemini API キー（Google AI Studio の無料枠でよい）のどちらか 1 つのみ

```
apps/
  learning-app/     # 受講者向け React SPA
  demo-api/         # 単体で動く RAG agent（FastAPI + sqlite ローカル検索）
  desktop/          # デスクトップアプリの試作（検証用。製品のコードではない）
packages/
  ui/                          # @quri/ui            共有 UI コンポーネント
  material-viewer/             # @quri/material-viewer 教材ビューア（PDF / ipynb）
  auth-react/                  # @quri/auth-react    ログイン（useAuth()。Auth0 / 汎用 OIDC）
  contracts/                   # @quri/contracts     受講者向け API 契約
  eslint-config/               # @quri/eslint-config ESLint の共通設定
  chat-core/                   # quri-chat-core      chat ドメイン + RAG チャットエンジン（Python）
  chat-presentation-adapters/  # quri-chat-presentation-adapters chat のイベントを SSE の形式に変換する（Python）
  primitives/                  # quri-primitives     ドメインの基本型（Python）
  ruff-config/                 # quri-ruff-config    ruff の共通設定（Python）
  ast-grep-rules/              # quri-ast-grep-rules ESLint と ruff にない自作の lint ルール（ast-grep・Python）
```

## 必要なもの

- Node.js 24（`.nvmrc` 参照）
- pnpm 10（`packageManager` でピン留め済み）
- （demo-api モードのみ）[uv](https://docs.astral.sh/uv/) 0.12.10 以降と、OpenAI API キーか Gemini API キーのどちらか

## 起動

```bash
pnpm install
pnpm dev            # http://localhost:5173
```

`pnpm dev` は demo-api の前提（uv / `LLM_PROVIDER` に対応する API キー / ANSWER_AGENT_MODEL_NAME / 教材索引）が揃っていれば **demo-api + learning-app を同時起動**し、揃っていなければ案内を表示して **MSW モックモード**で起動します。設定は demo-api 自身の設定の読み込みで確かめるので、`apps/demo-api/.env` はサーバと同じ書き方（行末コメントなど）で読まれます。モックモードを明示するには `pnpm dev:mock` を使います。

demo-api モードのセットアップ（環境変数・教材索引の作り方・教材の差し替え）は [`apps/demo-api/README.md`](apps/demo-api/README.md) を参照してください。

### Gemini（無料枠）で動かす

OpenAI のキーがなくても、Google AI Studio の無料枠の Gemini API キーだけで demo-api モードを動かせます。
`apps/demo-api/.env` に次を書き、Gemini の埋め込みで作った教材索引を `apps/demo-api/data/index.sqlite` に置いてから
`pnpm dev` を実行します。

```bash
# apps/demo-api/.env
LLM_PROVIDER=gemini
GEMINI_API_KEY=...                            # 環境変数で渡しているなら書かなくてよい
ANSWER_AGENT_MODEL_NAME=gemini-3.5-flash-lite
```

1 つの質問で Gemini を複数回呼ぶため、無料枠の 1 分あたりの上限にすぐ達します。チャットに
「AIの応答を生成できませんでした。しばらくしてからもう一度お試しください。」と出たら、1 分ほど待ってから送り直してください。
索引の作り方と、上限に達したときの詳しい対処は [`apps/demo-api/README.md` の「Gemini（無料枠）で動かす」](apps/demo-api/README.md#gemini無料枠で動かす)を参照してください。

> [!NOTE]
> 教材は同梱していません。`apps/demo-api/README.md` の手順で索引（`index.sqlite`）を生成するか、
> 配布された `index.sqlite` と教材ファイルを受け取った場合は `apps/demo-api/README.md` の
> 「配布された教材索引（index.sqlite）を使う」に従って配置してください。

`pnpm dev` で起動した demo-api は、`apps/demo-api/src` と `packages/chat-core/src` のファイルを保存すると自動で再起動します（数秒）。

## GitHub Codespaces で動かす

手元に Node.js・pnpm・uv を入れずに、ブラウザだけで demo-api と learning-app を動かせます。Codespace を作ると、`.devcontainer/` の設定で Node.js 24・pnpm 10・uv と依存が入ります。

Codespace を作ってから最初の質問を送るまで、**約 5 分** かかります（2-core のマシン、プリビルドなしで実測）。

| 区間 | 時間 |
|------|------|
| 作成から、ブラウザで VS Code が開くまで | 約 2 分 |
| 教材索引を置いて展開するまで | 約 1 分 |
| `pnpm dev` を実行してから、ブラウザで learning-app が開けるまで | 約 2 分 |

実測には `.md` 1 件の小さな教材索引を使いました。配布される索引や教材ファイルが大きいときは、アップロードの分だけ長くなります。

### 1. API キーを Codespaces のシークレットに登録する

API キーはコードやファイルに書かず、Codespaces のシークレットとして渡します。Codespace を作る **前に** 登録してください（作った後に登録したときは、Codespace の停止と再開が要ります）。

1. GitHub の [Settings → Codespaces](https://github.com/settings/codespaces) の「Secrets」で「New secret」を押す
2. 次の 2 つを登録し、それぞれ「Repository access」でこのリポジトリを選ぶ

| 名前 | 値 |
|------|-----|
| `OPENAI_API_KEY` | OpenAI API キー |
| `ANSWER_AGENT_MODEL_NAME` | 応答に使うモデル名（例: `gpt-5.6-luna`） |

リポジトリの「Code → Codespaces → … → New with options」から作る場合は、作成画面の「Recommended secrets」でも入力できます。

### 2. Codespace を作る

リポジトリの「Code → Codespaces → Create codespace on main」を押します。ブラウザに VS Code が開き、続けて依存のインストールが走ります。ターミナルにプロンプトが戻るまで待ってください。

### 3. 教材索引と教材ファイルを置く

配布された `data/` ディレクトリを、左のエクスプローラーの `apps/demo-api/` にドラッグ＆ドロップします。置き終えると次の形になります（`apps/demo-api/data/` は `.gitignore` 済みで、コミットされません）。

```
apps/demo-api/data/
├── index.sqlite
└── materials/
```

zip で配られた場合は、zip を `apps/demo-api/` にドロップしてから、ターミナルで展開します。

```bash
cd apps/demo-api && python -m zipfile -e data.zip . && cd -
```

### 4. 起動する

```bash
pnpm dev
```

`learning-app は https://<codespace 名>-5173.app.github.dev で開きます` と表示され、ブラウザの新しいタブで learning-app が開きます。開かないときは、下のパネルの「ポート」タブで 5173 の地球儀のアイコンを押します。

- ブラウザが開くのは learning-app（5173）だけです。API と教材ファイルは learning-app の dev サーバーが demo-api（8001）へ中継するので、どちらのポートも「プライベート」のままで動きます。公開に変える必要はありません
- この中継は、ブラウザで開いた Codespace で使う前提です。VS Code のデスクトップ版から Codespace につないだ場合は動きません

### 5. システムプロンプトを書き換える

システムプロンプトは `pydantic_ai_engine.py` の `_ANSWER_RULES` です。`pnpm dev` を動かしているのとは別のターミナルで、次のコマンドを実行するとエディターで開きます（ターミナルは、パネルの「＋」で増やせます）。

```bash
code packages/chat-core/src/quri_chat_core/infrastructure/pydantic_ai_engine.py
```

`_ANSWER_RULES = (` の下に、1 行ずつ `"...\n"` の形で指示が並んでいます。たとえば 1 行目の下に次の 1 行を足すと、回答の最後に確認の問題がつくようになります。

```python
_ANSWER_RULES = (
    "You are an educational assistant. Answer students' questions carefully.\n"
    "Always end your answer with one short quiz question to check the student's understanding.\n"
    ...
```

保存すると demo-api が自動で再起動し（ターミナルに `Reloading...` と出ます）、次の質問から新しいプロンプトで答えます。learning-app の再読み込みや `pnpm dev` のやり直しは要りません。

### 6. 回答までの流れ（トレース）を読む

Codespaces では `QURI_TRACE=1` にしてあり、質問を送るたびに、`pnpm dev` のターミナルに `--- trace ---` から `--- end trace ---` までのまとまりが出ます。AI が呼んだ検索のツールと返ったチャンク、AI が根拠として申告したチャンクと、アプリが引用から外したチャンクとその理由が読めます。

同じ中身は `apps/demo-api/data/traces.jsonl` に 1 回の質問につき 1 行で残ります。システムプロンプトを書き換えると `[versions]` の `prompt=` の値が変わるので、書き換えの前後の回答を見比べられます。読み方と `jq` での集計の例は [`apps/demo-api/README.md`](apps/demo-api/README.md) の「トレースを読む」を参照してください。

### うまくいかないとき

| 症状 | 対処 |
|------|------|
| `pnpm dev` が「MSW モックモードで起動します」と表示する | 表示された不足を解消して `pnpm dev` をやり直す。シークレットを Codespace を作った後に登録したときは、Codespace を停止して再開する。急ぐときは `apps/demo-api/.env` に `OPENAI_API_KEY=...` と `ANSWER_AGENT_MODEL_NAME=...` を書いてもよい（`.gitignore` 済み） |
| `Port 5173 is already in use` で止まる | 前の `pnpm dev` が残っている。そのターミナルが残っていれば Ctrl+C で止める。見つからなければ、下の「残った `pnpm dev` を止める」の手順で止めてからやり直す |
| 質問を送るとエラーになる | ターミナルの demo-api のログを見る。API キーの誤りやモデル名の誤りが多い。モデルによっては動かないことがあるので、まず `ANSWER_AGENT_MODEL_NAME` を既定の `gpt-5.6-luna` にして試す |
| 教材を開くと 404 になる | `apps/demo-api/data/materials/` のファイル名が索引と一致しているか確かめる（[`apps/demo-api/README.md`](apps/demo-api/README.md) を参照） |
| 「教材索引のスキーマバージョンが一致しません」で起動しない | このリポジトリの版に合う `index.sqlite` を配布元から取り直す |

#### 残った `pnpm dev` を止める

learning-app（5173）と demo-api（8001）で待っているプロセスを探し、その pid を止めます（`pkill -f "vite --port 5173"` では、プロセスのコマンド名が一致せず止まりません）。

```bash
ss -ltnp | grep -E ':(5173|8001) '
# LISTEN ... 127.0.0.1:5173 ... users:(("node",pid=1234,fd=23))
kill 1234   # 表示された pid に置き換える
```

## 動作確認用のサンプル教材（モックモード）

MSW モックモードで教材ビューア（PDF / Jupyter Notebook）を手元で確認するには、**任意の** PDF / ipynb を以下の名前で配置してください。モックハンドラがこれらを教材の中身として参照します。

| 配置先 | 用途 |
|--------|------|
| `apps/learning-app/public/sample_portrait.pdf` | 縦向きの PDF 教材 |
| `apps/learning-app/public/sample_landscape.pdf` | 横向きの PDF 教材（講義スライド等） |
| `apps/learning-app/public/sample_notebook.ipynb` | 演習ノートブック |

権利保護のためサンプル教材はリポジトリに同梱していません。これらのパスは `.gitignore` で除外済みなので、配置したファイルがコミットされることはありません。未配置の場合は教材ビューアがファイルを読み込めず 404 になりますが、それ以外の機能は問題なく動作します。

## テスト / Lint

```bash
pnpm test           # 各ワークスペースの単体テスト
pnpm lint           # TypeScript の各パッケージの ESLint
pnpm format         # Prettier
```

Python のパッケージ（`packages/` と `apps/` の下で `pyproject.toml` を持つもの）は、ルートの `pyproject.toml` で 1 つの [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) にまとめ、外部の依存の版を ルートの `uv.lock` 1 つで固定しています。テストと lint は、パッケージのディレクトリで流します。

```bash
cd packages/chat-core
uv sync --all-extras   # このパッケージとそれが使う依存だけを、ルートの .venv に入れる
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

- `.venv` はルートの 1 つを共有します。別のパッケージのディレクトリで `uv sync` すると、そのパッケージの依存に入れ替わります。すべてのパッケージの依存を入れるには、ルートで `uv sync --all-packages --all-extras` を流します
- 依存を足したり上げたりしたら、`uv lock` でルートの `uv.lock` を更新します。パッケージ間の依存は `tool.uv.sources` の `workspace = true` で指します

ESLint と ruff にない自作のルール（Python の複数行コメントの禁止など）は、PR で追加した行だけを検査します。使い方は [`packages/ast-grep-rules/README.md`](packages/ast-grep-rules/README.md) を参照してください。

## 貢献・脆弱性の報告

- 現在、メンテナー以外からの Pull Request は受け付けていません。提案やバグ報告は Issue で受け付けています。詳しくは [CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。
- 脆弱性は公開の Issue には書かず、[SECURITY.md](SECURITY.md) の手順で非公開で報告してください。

## 開発上の注意

- このリポジトリは一般公開されています。**秘密情報（API キー・トークン・本番のホスト名やバケット名など）は一切コミットしないでください。**
- API 契約は受講者向けの必要最小限のみを公開します。非公開エンドポイントの形状を持ち込まないでください。
- 教材のドキュメント（多言語教材）の契約の意味は [多言語教材の公開契約](docs/multilingual-materials-contract.md) を参照してください。
- Claude Code / Codex の共通設定を変更する場合は、[AI agent 設定の SSOT](docs/agent-configuration.md)を参照してください。

## ライセンス

[Apache License 2.0](LICENSE) で公開しています。著作権表示は [NOTICE](NOTICE) を参照してください。
