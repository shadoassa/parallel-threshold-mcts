# src/origin/ 読み進めガイド

## ファイル一覧と読む順

### 1. `lib_output.h` / `lib_output.cpp` — ユーティリティ
- **役割**: `std::vector` 等の `cout` 出力オーバーロード, `Timer` クラス (時刻・経過時間計測)
- **入出力**: なし (ヘッダライブラリ)

---

### 2. `gen_prob_review.py` — 問題インスタンス生成
- **役割**: ランダムなMINMAXゲーム木を生成し, 問題ファイルとして保存
- **入力**: `-d`(深さ), `-k`(分岐数), `-p`(子生成確率), `-v`(根の真の評価値), `-t`(閾値θ)
- **出力**: `prob.txt` 形式のファイル (ノードごとに id / depth / is_leaf / type / true_mu / parent / children を記載)
- **備考**: 根はMAX, 以降偶数深さMAX / 奇数深さMINで交互. 根の評価値≥θなら答えは "win"

---

### 3. `experiment.cpp` — アルゴリズム本体 (メインファイル)

クラス定義の流れに沿って読む:

| 読む順 | クラス / 関数 | 役割 |
|---|---|---|
| 1 | `Problem` / `Tree_Prob` | 問題ファイルを読み込み, 木構造を保持 |
| 2 | `Tree_Alg` | アルゴリズムが使う統計情報付き木 (`N`, `mu_hat`, `d_value`, `Z`, `sub_weight`) |
| 3 | `calc_d_value()` | 推定 d-value の再帰計算 (win/lose で処理が対称) |
| 4 | `calc_Z()` | 停止判定用統計量 Z の再帰計算 |
| 5 | `calc_weight()` | 最適サンプリング比率 w* の計算 |
| 6 | `Oracle` | 葉ノードのサンプリング・選択回数の管理 |
| 7 | 各 `Alg_*` クラス | アルゴリズム実装 (下表) |
| 8 | `main()` | 引数解析 → 問題読込 → 実験ループ → 結果書き出し |

**CLIオプション**:
- `-p` 問題ファイル, `-d` δ (例: `1e-4`), `-a` アルゴリズム名, `-i` 試行回数
- `-o` 出力ファイル, `-e` 実験タイプ (1: 選択割合収束 / 2: 停止時刻)

**出力** (テキストファイル):
- 実験1: 各ステップでの選択割合誤差の平均・標準偏差
- 実験2: 停止時刻の平均・分散・標準偏差, 正解率

**実装アルゴリズム一覧**:

| クラス名 | 名前 | 特徴 |
|---|---|---|
| `Alg_Dtracking` | D-Tracking | 強制探索期間あり. 次腕: argmax(t・w* - N) |
| `Alg_WN_Dtracking` | Ratio-based D-Tracking (RD-Tracking) | 次腕: argmax(w*/N). **提案手法** |
| `Alg_Ctracking` | C-Tracking | 重みを累積してトラッキング. ε下限補正あり |
| `Alg_RandomTracking` | Random-Tracking | w* に比例した確率でサンプリング |
| `Alg_Ptracking` | P-Tracking | ベータ分布でトンプソンサンプリング的に重みを決定 |
| `Alg_UGapE` | UGapE-MCTS | UCB/LCBを木に再帰適用, B値最小の腕を選択 |
| `Alg_LUCBmicro` | LUCB-micro | LUCB-microの木版. UCB単調非増加・LCB単調非減少の制約あり |
| `Alg_RoundRobin` | Round Robin | ラウンドロビンで均等にサンプリング (ベースライン) |

---

### 4. `make_cmd_randomtree.py` — 問題生成コマンドの作成
- **役割**: `gen_prob_review.py` を 500回呼ぶシェルコマンドを生成
- **入力**: なし (スクリプト内に設定値を直書き)
- **出力**: stdout にシェルコマンド列 (`> tmp.sh` にリダイレクトして使用)

---

### 5. `make_cmd_randomtree2.py` — 実験実行コマンドの作成
- **役割**: `experiment` バイナリを各 (問題, δ, アルゴリズム) の組み合わせで呼ぶコマンドを生成
- **入力**: なし
- **出力**: stdout にシェルコマンド列 (`nohup ./experiment ... &`)

---

### 6. `delay_exec.py` — 並列実行制御
- **役割**: `tmp.sh` を読み込み, 最大100プロセスの並列実行を管理
- **入力**: `tmp.sh`
- **出力**: サブプロセスとして `experiment` を並列起動

---

### 7. `calc_average_randomtree.py` — 結果集約
- **役割**: 各 (アルゴリズム, δ, 問題) の結果ファイルから停止時刻平均を集計し, 下界との比率を出力
- **入力**: `../exp_randomtree/result_*.txt`, `randomtree/d-value.txt`
- **出力**: stdout に各アルゴリズムの比率リスト

---

### 8. `graph_randomtree.py` — 可視化
- **役割**: 集計結果を折れ線グラフとして描画
- **入力**: スクリプト内にハードコードされた数値データ
- **出力**: `fig_randomtree.png`

---

## ワークフロー全体像

```
make_cmd_randomtree.py
        |
        v tmp.sh
sh tmp.sh  (gen_prob_review.py x500)
        |
        v ../prob_randomtree/prob_*.txt
make_cmd_randomtree2.py
        |
        v tmp.sh
delay_exec.py  (experiment x多数, 並列)
        |
        v ../exp_randomtree/result_*.txt
calc_average_randomtree.py
        |
        v stdout (数値)
graph_randomtree.py
        |
        v fig_randomtree.png
```

## 優先度の高い読み進めルート

先行研究の提案手法を理解する最短経路:

1. `Tree_Alg::calc_d_value()`
2. `calc_weight()`
3. `Alg_WN_Dtracking::run()`
