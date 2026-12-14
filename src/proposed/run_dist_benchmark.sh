#!/bin/bash
# ノード分散型の検証・ベンチマーク.
# 使用法: ./run_dist_benchmark.sh [prob_file] [itr] [delta] [delay_us]
#   1) test_dist (受け入れ基準 a, b)  2) MPI版 K=1 の選択葉系列が逐次参照と一致するか
#   3) np=1,2,4,8 (K=np) x {なし, vl, vl+cutoff} の壁時計時間・tau・メッセージ数
PROB="${1:-prob.txt}"; ITR="${2:-40}"; DELTA="${3:-1e-1}"; DELAY="${4:-500}"
cd "$(cd "$(dirname "$0")" && pwd)" || exit 1
make dist >/dev/null || { echo "build failed"; exit 1; }
OUT="$(mktemp -d)"

echo "== (a)(b) test_dist =="; ./test_dist 10 10 | tail -3

echo "== K=1 MPI trace vs reference =="
./ref_trace -p "$PROB" -d "$DELTA" -i 20 --seed 12345 -o "$OUT/ref.txt"
for NP in 1 2 4; do
  mpirun --oversubscribe -np $NP ./experiment_dist -p "$PROB" -d "$DELTA" -i 20 --K 1 --seed 12345 \
    --trace "$OUT/tr.txt" -o "$OUT/r.txt" --silent
  cmp -s "$OUT/ref.txt" "$OUT/tr.txt" && echo "np=$NP identical" || echo "np=$NP DIFFER"
done

echo "== benchmark (delay ${DELAY}us/sample, itr $ITR) =="
echo "np K vl cutoff | correct tau_avg wall_per_trial msgs_total msgs_root msgs_maxrank"
run() {
  mpirun --oversubscribe -np "$1" ./experiment_dist -p "$PROB" -d "$DELTA" -i "$ITR" -o "$OUT/r.txt" \
    --silent --K "$2" --delay-us "$DELAY" --seed 777 $3
  echo "$1 $2 [$3] | $(grep -E 'correct_count|tau_avg|wall_sec_per_trial|msgs_per_trial_total|msgs_per_trial_root|msgs_per_trial_max' "$OUT/r.txt" | awk '{printf "%s ", $2}')"
}
run 1 1 ""
for NP in 2 4 8; do for FL in "" "--vl" "--vl --cutoff"; do run $NP $NP "$FL"; done; done
echo "(一時ファイル: $OUT)"
