// sim_dist.cpp: 離散事象シミュレータによる論理時間の測定 (MPI不使用)
//   c++ -std=c++20 -O2 sim_dist.cpp -o sim_dist
//   ./sim_dist -p prob.txt -d 1e-1 -i 200 --simP 4 --K 4 --vl --cutoff --hop 0.1 --cost 0.01
// 1サンプル=時間1, --hop: ランク間伝送遅延, --cost: メッセージ1件の処理コスト (ランク内直列).
#include <cstdio>
#include "dist_args.h"
#include "dist_sim.h"

int main(int argc, char **argv) {
  DistArgs a;
  if (!a.parse(argc, argv)) return 1;
  Problem P;
  if (!P.read_probfile(a.probfile)) { std::cerr << "cannot read " << a.probfile << "\n"; return 1; }
  if (a.theta > 0) P.theta = a.theta;
  Config c = a.config(a.simP);
  SimParams sp; sp.P = a.simP; sp.sample = 1.0; sp.hop = a.hop; sp.cost = a.cost;
  Sim sim(P, c, sp);
  double s_tau = 0, s_tau2 = 0, s_t = 0; int correct = 0;
  for (int tr = 0; tr < a.itr; tr++) {
    TrialResult r = sim.run(tr);
    if (!r.done) { std::cerr << "trial " << tr << " did not finish\n"; return 2; }
    correct += (r.win == P.is_win);
    s_tau += r.tau; s_tau2 += (double)r.tau * r.tau; s_t += sim.stop_time;
  }
  double n = a.itr, tau_avg = s_tau / n;
  long root_h = 0, upd_sent = 0, cut = 0, tok = 0, cw = 0, cl = 0;
  for (int i = 0; i < P.N_size; i++) {
    const NodeStat &st = sim.ns.stat[i];
    if (i == 0) root_h = st.handled;
    if (!P.nodes[i].is_leaf) { upd_sent += st.sent; cut += st.cut; tok += st.tokens; cw += st.cut_if_win; cl += st.cut_if_lose; }
  }
  long maxr = 0; for (long m : sim.rank_msgs) maxr = std::max(maxr, m);
  std::printf("sim P=%d K=%d vl=%d cutoff=%d hop=%g cost=%g itr=%d\n", sp.P, c.K, (int)c.vl, (int)c.cutoff, sp.hop, sp.cost, a.itr);
  std::printf("correct=%d/%d tau_avg=%.2f tau_std=%.2f logical_time_avg=%.2f\n", correct, a.itr, tau_avg,
              std::sqrt(std::max(0.0, s_tau2 / n - tau_avg * tau_avg)), s_t / n);
  std::printf("msgs/trial total=%.1f root_handled=%.1f max_rank=%.1f internal_sent=%.1f cut=%.1f tokens=%.1f cut_if_win_only=%.1f cut_if_lose_only=%.1f\n",
              sim.total_msgs / n, root_h / n, maxr / n, upd_sent / n, cut / n, tok / n, cw / n, cl / n);
  return 0;
}
