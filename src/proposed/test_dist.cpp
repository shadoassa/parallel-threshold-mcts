// test_dist.cpp: 受け入れ基準 (a)(b) の検証 (MPI不使用)
//   (a) K=1 の分散版 (シミュレータ) の選択葉の系列が中央集約の逐次参照と完全一致
//   (b) ランダムな状態で, 局所集約した根の (d, Z, RD の argmax) が中央集約と一致
//   g++/mpic++ -std=c++20 -O2 test_dist.cpp -o test_dist
#include <cstdio>
#include "dist_sim.h"
#include "ref_seq.h"

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; std::printf("FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static void test_b(int n_trees, int n_states) {
  long checked = 0, win_cnt = 0;
  for (int ti = 0; ti < n_trees; ti++) {
    Problem P;
    P.make_random(1000 + ti, 3 + ti % 3, 3 + ti % 2, 0.8);
    std::mt19937_64 g(77 + ti);
    std::uniform_real_distribution<double> U(0, 1);
    int L = P.L_size;
    for (int si = 0; si < n_states; si++) {
      std::vector<int> N(L), nreal(L);
      std::vector<double> rsum(L);
      for (int l = 0; l < L; l++) {
        nreal[l] = 1 + (int)(g() % 30);
        N[l] = nreal[l] + (int)(g() % 4);  // vl 分だけ N >= nreal
        int k = 0;
        for (int j = 0; j < nreal[l]; j++) k += U(g) < (U(g) < 0.5 ? 0.3 + 0.4 * U(g) : U(g));
        rsum[l] = k;
      }
      RefState S;
      ref_compute(P, N, nreal, rsum, S);
      // 局所集約 (葉要約 -> combine を下から)
      std::vector<Summary> cur(P.N_size);
      for (int i = P.N_size - 1; i >= 0; i--) {
        const PNode &nd = P.nodes[i];
        if (nd.is_leaf) cur[i] = leaf_summary(nd.leaf_idx, N[nd.leaf_idx], nreal[nd.leaf_idx], rsum[nd.leaf_idx], P.theta);
        else { std::vector<const Summary *> cs; for (int c : nd.child) cs.push_back(&cur[c]); cur[i] = combine(nd.is_max, cs); }
      }
      int m = S.mu[0] >= P.theta ? WIN : LOSE;
      win_cnt += (m == WIN);
      double rel = std::fabs(cur[0].mu - S.mu[0]);
      CHECK(rel < 1e-12, "mu mismatch tree %d state %d", ti, si);
      CHECK(std::fabs(cur[0].d[m] - S.d[0]) <= 1e-9 * std::max(1.0, S.d[0]), "d mismatch %g vs %g", cur[0].d[m], S.d[0]);
      CHECK(std::fabs(cur[0].Z[m] - S.Z[0]) <= 1e-9 * std::max(1.0, S.Z[0]), "Z mismatch %g vs %g", cur[0].Z[m], S.Z[0]);
      // argmax w/N
      double mx = -1; int ml = -1;
      for (int l = 0; l < L; l++) { double v = S.w[0][l] / N[l]; if (v > mx) { mx = v; ml = l; } }
      double v_mine = S.w[0][cur[0].I[m]] / N[cur[0].I[m]];
      CHECK(v_mine >= mx * (1 - 1e-9), "argmax mismatch tree %d state %d: mine %d (%g) ref %d (%g)", ti, si, cur[0].I[m], v_mine, ml, mx);
      CHECK(std::fabs(cur[0].RD[m] - mx) <= 1e-9 * mx, "RD value mismatch %g vs %g", cur[0].RD[m], mx);
      // forced exploration 用 (minN, argmin)
      int lm = 0; for (int l = 1; l < L; l++) if (N[l] < N[lm]) lm = l;
      CHECK(cur[0].argminLeaf == lm && cur[0].minN == N[lm], "minN mismatch");
      checked++;
    }
  }
  std::printf("(b) aggregation: %ld states checked (win-mode %ld, lose-mode %ld), fails so far %d\n",
              checked, win_cnt, checked - win_cnt, fails);
}

static void test_a(int n_trees, int n_trials) {
  long runs = 0, total_tau = 0;
  for (int ti = 0; ti < n_trees; ti++) {
    Problem P;
    P.make_random(2000 + ti, 3, 3, 0.8);
    // 閾値付近の葉を増やして長めの試行にする
    std::mt19937_64 g(5 + ti);
    std::uniform_real_distribution<double> U(0, 1);
    for (int l = 0; l < P.L_size; l++) P.nodes[P.l_to_n[l]].true_mu = 0.3 + 0.5 * U(g);
    for (int tr = 0; tr < n_trials; tr++) {
      RefResult R = ref_run(P, 4242, tr, 1.0, -1.0);
      total_tau += R.tau;
      for (int variant = 0; variant < 4; variant++) {
        Config c; c.K = 1; c.vl = variant & 1; c.cutoff = variant & 2; c.seed = 4242;
        SimParams sp; sp.P = 1 + (ti + variant) % 4; sp.hop = (variant % 2) ? 0.3 : 0.0; sp.cost = 0.01;
        Sim sim(P, c, sp);
        sim.ns.record_trace = true;
        TrialResult res = sim.run(tr);
        bool same = res.done && res.tau == R.tau && res.win == R.win && sim.ns.trace == R.trace;
        CHECK(same, "trace mismatch tree %d trial %d variant %d (ref tau %ld, dist tau %ld)", ti, tr, variant, R.tau, res.tau);
        if (!same) {
          size_t i = 0;
          while (i < R.trace.size() && i < sim.ns.trace.size() && R.trace[i] == sim.ns.trace[i]) i++;
          std::printf("  first divergence at draw #%zu\n", i);
        }
        runs++;
      }
    }
  }
  std::printf("(a) K=1 equivalence: %ld distributed runs vs reference (mean ref tau %.1f), fails so far %d\n",
              runs, (double)total_tau / (runs / 4), fails);
}

int main(int argc, char **argv) {
  int nt = argc > 1 ? std::atoi(argv[1]) : 6, ntr = argc > 2 ? std::atoi(argv[2]) : 8;
  test_b(12, 400);
  test_a(nt, ntr);
  std::printf(fails == 0 ? "ALL PASS\n" : "FAILED: %d\n", fails);
  return fails != 0;
}
