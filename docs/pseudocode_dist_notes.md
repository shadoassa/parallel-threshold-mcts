# 擬似コード (pseudocode_dist.tex) の補足メモ

本文から外した補足と, 実装に関する注記をまとめる. 節番号と行番号は `pseudocode_dist.tex` のもの.

## 1. 根ノード (Algorithm A)

### K=1 で原論文 Algorithm 1 と一致する理由

virtual loss と打ち切り (Algorithm B) は併用しないとする.

1. **順序**: $\tau-F<1$ のときだけ発行するので, 3--6 行目は DRAW を 1 個出し, その完了 (9 行目) まで次を出さない. したがって 11 行目の判定は, Algorithm 1 と同じく 1 サンプルごとに 1 回である.
2. **要約の鮮度**: 9 行目を満たした時点で, $\mathcal{S}_{s_0}$ はすべての葉の現在の状態を Combine した値に等しい. 打ち切りがなければ, 葉からの UPDATE が順序を保って根まで届く. 打ち切りがあっても virtual loss がなければ, 打ち切ったノードの要約は以前に送った値と同じで, その値は過去の DRAW の完了までに親へ届いている.
3. **選択と停止**: $\mathcal{S}_{s_0}$ が最新なので, 5 行目は Eq. (11) と同じ葉を選び (5 節), 11 行目の $Z^m_{s_0}$ は $Z_{s_0}(t)$ に等しい.

ここでの $\beta(t,\delta)$ と $t$ の数え方は origin 実装のものである.

### virtual loss と打ち切りを併用する場合

上の 2 が成り立たない. 打ち切ったノードが「以前に送った値」は vl=true の UPDATE で, まだ上を伝わっている途中かもしれない. 根へ直接送る完了通知がこれを追い越すと, 根は古い要約で次の葉を選ぶ.

シミュレータでの確認 (2026-12-15, K=1, 乱択木, 深さごとに 300 試行). 逐次参照と葉の系列が食い違った試行数を示す.

| 伝送遅延 / サンプル時間 | 併用なし, vl のみ, 打ち切りのみ | 併用 (深さ 3 / 深さ 4) |
|---|---|---|
| 0.3 | 0 | 0 / 0 |
| 1.5, 3, 10 | 0 | 195 / 233 |

- 答えは全試行で一致した. $\tau$ の変化量は測っていない.
- 実機の MPI では確認していない.
- `test_dist` は遅延が小さいため, この食い違いを検出しない.
- 修正案 (未実装): 完了通知を根へ直送せず, 親を順にたどって中継する.

### 1 行目の待機中

UPDATE の受信処理は 8 行目と同じである. この期間は停止判定をしない.

### K>1 の場合

- 3--6 行目を繰り返す間, $\mathcal{S}_{s_0}$ は変わらない. そのため一度に発行する DRAW は, 強制探索の閾値をまたぐ場合を除き同じ葉になる. 初期化の直後に K 個を出すときに顕著である.
- $t$ は未完了の DRAW を含むが, $Z^m_{s_0}$ には届いた結果だけが反映される.
- 停止時の $\tau$ は未完了の DRAW (最大 K-1 個) を含む.

## 2. 通信層と実行環境

- ノード $s$ はプロセス数を $P$ としてランク $s \bmod P$ に置く (根はランク 0). 同じランク内はローカルキュー, ランク間は MPI の非同期通信で送る.
- メッセージは試行 ID を持ち, 古い試行のものは捨て, 新しい試行のものは保留する.
- STOP は他のメッセージより先に処理し, 実行中のサンプリングと未処理のメッセージは捨てる.
- 完了通知は, フラグ `tok` を立てた UPDATE である.
- 全ノードの初期の要約は問題から決定的に計算できるので, 試行開始時の通信はない.
- 乱数は (seed, 試行, $\ell$, $n_\ell$) で決まり, 到着順に依存しない.
- MPI なしで動作を確認するシミュレータが `dist_sim.h` にある.
- K の既定値は $P$, virtual loss と打ち切りの既定値は無効である.

## 3. 記号と実装の対応

断りがなければ `src/proposed/dist_node.h` の名前である.

| 本資料 | 実装 |
|---|---|
| $\theta$ | `Problem::theta` |
| $\delta$ | `delta_coef` $\times 10^{\texttt{delta\_exp}}$ |
| $\beta(t,\delta)$ | `beta()` |
| K, virtual loss, 打ち切り | `cfg.K`, `cfg.vl`, `cfg.cutoff` |
| $\tau$, $F$ | `issued`, `completed` |
| $\tau-F$, $t$ | `inflight`, `issued_main` |
| Algorithm A の 1 行目の期間 | `in_init`, `next_init` |
| Algorithm A | `fill()`, `root_event()` |
| Algorithm B | `on_update()` |
| Algorithm C | `on_draw()`, `complete_sample()` |
| $N_\ell$, $n_\ell$, $n_\ell\hat{\mu}_\ell$ | `leafN`, `leafNreal`, `leafRsum` |
| $\mathcal{S}_s$, $\mathcal{S}_c$, $\mathcal{S}^{\mathrm{sent}}_s$ | `cur`, `childS`, `last_sent` |
| $V_s$, $\underline{N}_s$, $\underline{\ell}_s$ | `Summary::mu`, `minN`, `argminLeaf` (`dist_msg.h`) |
| $d^m_s$, $Z^m_s$, $\mathrm{RD}^m_s$, $I^m_s$ | `Summary::d`, `Z`, `RD`, `I` (`dist_msg.h`) |
| 葉の要約, Combine | `leaf_summary()`, `combine()` (`dist_msg.h`) |

## 4. 擬似コードから省いた処理

- `fill()` には $d^m_{s_0}=0$ のとき $\underline{\ell}_{s_0}$ を引く分岐があるが, 根の答え $m$ に対する $d^m_{s_0}$ は常に正なので到達しない (5 節).
- DRAW の `mode` (強制探索か通常か) は受信側で使われない.
- 要約の `n_seen` (サンプル済みの葉の数) は, 打ち切りの一致判定にだけ影響する.
- ノードごとの受信数などの計測用カウンタ.
