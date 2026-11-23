// ref_trace.cpp: 逐次参照実装の選択葉系列を出力する (MPI版 --trace 出力との diff 用)
//   c++ -std=c++20 -O2 ref_trace.cpp -o ref_trace
//   ./ref_trace -p prob.txt -d 1e-1 -i 50 --seed 12345 -o ref_trace.txt
#include "dist_args.h"
#include "ref_seq.h"

int main(int argc, char **argv) {
  DistArgs a;
  if (!a.parse(argc, argv)) return 1;
  Problem P;
  if (!P.read_probfile(a.probfile)) { std::cerr << "cannot read " << a.probfile << "\n"; return 1; }
  if (a.theta > 0) P.theta = a.theta;
  std::ofstream tf(a.outfile);
  for (int t = 0; t < a.itr; t++) {
    RefResult R = ref_run(P, a.seed, t, a.delta_coef, a.delta_exp);
    tf << t;
    for (int l : R.trace) tf << " " << l;
    tf << "\n";
  }
  return 0;
}
