# GEMINI.md

このプロジェクトは、Claude Code (AnthropicのCLIツール) のリクエストを他のLLMプロバイダー（OpenRouter, DeepSeek, Gemini, Ollama等）にルーティングするためのプロキシサーバー **Claude Code Router (CCR)** です。

## プロジェクト概要

Claude Code Routerは、Claude CodeのAPIリクエストを傍受し、設定されたルーティングルールに従って適切なモデルやプロバイダーへ変換・転送します。これにより、AnthropicアカウントなしでClaude Codeを利用したり、特定のタスク（思考タスク、背景タスクなど）に最適なモデルを使い分けることが可能になります。

### 主要なコンポーネント

- **cli (`packages/cli`)**: `ccr` コマンドを提供するエントリポイント。サーバーの起動・停止、設定管理、UIの起動などを行います。
- **server (`packages/server`)**: ルーティング、エージェント（画像処理等）、ストリーム処理（SSE）を管理するFastifyサーバー。
- **core (`packages/core` / `@musistudio/llms`)**: LLM APIの変換ロジック、トランスフォーマー、トークナイザー、共通サービスを含むコアライブラリ。
- **shared (`packages/shared`)**: プリセット管理、定数、共通ユーティリティ。
- **ui (`packages/ui`)**: 設定やログを確認・編集するためのWebインターフェース（React + Vite）。

## 技術スタック

- **Runtime**: Node.js (>= 20)
- **Language**: TypeScript
- **Server Framework**: Fastify
- **Frontend**: React, Vite, Tailwind CSS
- **Bundling**: esbuild (CLI/Server), Vite (UI)
- **Package Manager**: pnpm (Monorepo)

## ビルドと実行

### セットアップ
```bash
pnpm install
```

### ビルド
全パッケージの一括ビルド：
```bash
pnpm build
```
個別のビルド：
```bash
pnpm build:cli
pnpm build:server
pnpm build:ui
pnpm build:core
```

### 開発用コマンド
```bash
pnpm dev:cli      # CLIの開発 (ts-node)
pnpm dev:server   # サーバーの開発 (ts-node)
pnpm dev:ui       # UIの開発 (Vite)
pnpm dev:core     # コアライブラリの開発
```

### 実行
ビルド後、`ccr` コマンドが利用可能になります。
```bash
# サーバーの起動
./dist/cli.js start  # または pnpm install -g 後に ccr start

# Claude Codeの実行 (Router経由)
ccr code
```

## 開発規約

- **TypeScript**: すべてのコードはTypeScriptで記述し、厳格な型定義を推奨します。
- **Monorepo**: パッケージ間の依存関係は `pnpm workspace` を通じて管理されます。
- **コメント**: コード内のコメントは**英語**で記述してください。
- **ドキュメント**: 新機能の追加時は `docs` ディレクトリ内のDocusaurusプロジェクトを更新してください。
- **テスト**: 現在、プロジェクト内に明示的なテストコードは確認されていません。新機能追加時はテストの導入を検討してください。

## ルーティングと設定

- **設定ファイル**: `~/.claude-code-router/config.json`
- **ルーティングの種類**:
  - `default`: 標準タスク
  - `think`: 思考重視タスク（Plan Mode）
  - `background`: 軽量タスク
  - `longContext`: 長文コンテキスト処理
  - `webSearch`: Web検索タスク
  - `image`: 画像解析タスク
- **サポートされている主要な推論モデル (AWS Bedrock)**:
  - `DeepSeek V3 / R1`: `<think>` タグの自動パースと `reasoningContent` に対応。
  - `Moonshot AI Kimi k2 Thinking`: 特殊なツール呼び出しタグ (`<|tool_call_begin|>`) と思考プロセスの抽出に対応。
- **トランスフォーマー**: プロバイダー間のAPI差異（メッセージ構造、ツール定義等）を吸収するためのプラグイン機構。
- **エージェント**: 特定の機能を拡張するためのモジュール（例：画像処理用エージェント）。

## ログ
- サーバーログ: `~/.claude-code-router/logs/ccr-*.log` (pino)
- アプリケーションログ: `~/.claude-code-router/claude-code-router.log`
