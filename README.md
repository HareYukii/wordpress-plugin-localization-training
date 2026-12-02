# WP-review

## 日本語

WordPress プラグインのセキュリティレビューでは、まず「どのファイルの、どの関数から読むか」を決める必要があります。WP-review では、その判断を支援し、候補に挙げた関数を調べる理由まで説明できるよう、言語モデル Qwen3.8-27B を学習・評価しています。

1. **読む場所を絞る。** プラグインのソースコードからファイルを優先順に並べ、上位 3 ファイルの中から、確認すべき関数を合計で最大 5 件提示します。
2. **判断の根拠を示す。** 対象の関数と関連コードを読み、セキュリティ上の問題が見られるかを判定します。担当者が元のコードと照合できるように、判断に使った処理を説明します。

第 1 段階の最終評価では、既知の問題を含むプラグイン 52 バージョンのうち 24 バージョンで、レビュー候補に既知の問題箇所が少なくとも 1 件入りました。

学習スクリプトは第 1 段階が `train.py`、第 2 段階が `train_v2.py` です。学習手順は `docs/training.md` と `tasks/plan.md` に、各段階の評価結果は `results/` にあります。

## English

When reviewing a WordPress plugin for security issues, which file and function should a reviewer read first? WP-review trains and evaluates Qwen3.8-27B, a language model, to help reviewers choose where to start and explain why a function warrants a closer look.

1. **Choose where to look.** The model ranks files in the plugin’s source code and suggests up to five functions in total from the three highest-ranked files.
2. **Explain the assessment.** Given a function and the surrounding code, the model assesses whether the code shows a security issue. It describes the behavior behind its judgment so a reviewer can check the reasoning against the source.

In the final evaluation of the first stage, the shortlist included at least one known issue in 24 of the 52 plugin versions evaluated. Each version contained a known issue.

The training scripts are `train.py` for the first stage and `train_v2.py` for the second. Training instructions are in `docs/training.md` and `tasks/plan.md`. Evaluation results for both stages are in `results/`.
