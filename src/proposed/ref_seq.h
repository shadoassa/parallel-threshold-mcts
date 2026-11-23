// ref_seq.h
// 検証用の中央集約・逐次参照実装. 式は src/origin/experiment.cpp (Alg_WN_Dtracking,
// calc_d_value, calc_weight, calc_Z) をそのまま移植したもの. 乱数のみ dist_msg.h の
// sample_reward に差し替えている (分散版と同一の標本列を得るため).
#ifndef REF_SEQ_H
#define REF_SEQ_H

#include "dist_msg.h"

struct RefState {
  std::vector<double> mu, d, Z;
  std::vector<std::vector<double>> w;
  double theta;
};

// 葉の (N, nreal, rsum) から全ノードの mu_hat, d, Z, sub_weight を中央で計算する
inline void ref_compute(const Problem &P, const std::vector<int> &N, const std::vector<int> &nreal,
                        const std::vector<double> &rsum, RefState &S) {
  constexpr double eps = 1e-5;
  int n = P.N_size, L = P.L_size;
  double theta = P.theta;
  S.theta = theta;
  S.mu.assign(n, 0.0); S.d.assign(n, 0.0); S.Z.assign(n, 0.0);
  S.w.assign(n, std::vector<double>());
  for (int i = n - 1; i >= 0; i--) {
    const PNode &nd = P.nodes[i];
    if (nd.is_leaf) { int l = nd.leaf_idx; S.mu[i] = nreal[l] > 0 ? rsum[l] / nreal[l] : 0.0; }
    else if (nd.is_max) { S.mu[i] = 0.0; for (int c : nd.child) S.mu[i] = std::max(S.mu[i], S.mu[c]); }
    else { S.mu[i] = 1.0; for (int c : nd.child) S.mu[i] = std::min(S.mu[i], S.mu[c]); }
  }
  bool win = S.mu[0] >= theta;
  for (int i = n - 1; i >= 0; i--) {  // d, Z
    const PNode &nd = P.nodes[i];
    bool choice = nd.is_max == win;
    if (nd.is_leaf) {
      int l = nd.leaf_idx;
      if (win) {
        S.d[i] = S.mu[i] >= theta ? KLdiv(std::max(S.mu[i], theta + eps), theta) : 0.0;
        S.Z[i] = S.mu[i] >= theta ? nreal[l] * KLdiv(S.mu[i], theta) : 0.0;
      } else {
        S.d[i] = S.mu[i] < theta ? KLdiv(std::min(S.mu[i], theta - eps), theta) : 0.0;
        S.Z[i] = S.mu[i] < theta ? nreal[l] * KLdiv(S.mu[i], theta) : 0.0;
      }
    } else if (choice) {
      S.d[i] = -1e10; S.Z[i] = 0;
      for (int c : nd.child) { S.d[i] = std::max(S.d[i], S.d[c]); S.Z[i] += S.Z[c]; }
    } else {
      bool zero = false; double inv = 0.0;
      S.Z[i] = 1e100;
      for (int c : nd.child) {
        if (S.d[c] > 0) inv += 1.0 / S.d[c]; else { zero = true; break; }
      }
      for (int c : nd.child) S.Z[i] = std::min(S.Z[i], S.Z[c]);
      S.d[i] = zero ? 0.0 : 1.0 / inv;
    }
  }
  for (int i = n - 1; i >= 0; i--) {  // sub_weight
    const PNode &nd = P.nodes[i];
    bool choice = nd.is_max == win;
    if (nd.is_leaf) { S.w[i].assign(L, 0.0); S.w[i][nd.leaf_idx] = 1.0; }
    else if (S.d[i] > 0) {
      if (choice) {
        int best = 0; double bd = S.d[nd.child[0]];
        for (int c = 1; c < (int)nd.child.size(); c++)
          if (S.d[nd.child[c]] > bd) { bd = S.d[nd.child[c]]; best = c; }
        S.w[i] = S.w[nd.child[best]];
      } else {
        S.w[i].assign(L, 0.0);
        double inv = 0.0;
        for (int c : nd.child) inv += 1.0 / S.d[c];
        for (int c : nd.child)
          for (int l = 0; l < L; l++) S.w[i][l] += S.w[c][l] / S.d[c] / inv;
      }
    } else S.w[i].assign(L, 1.0 / L);
  }
}

struct RefResult {
  std::vector<int> trace;  // 選択した葉の系列 (初期化の全葉1回ずつを含む)
  long tau = 0;
  bool win = false;
};

inline RefResult ref_run(const Problem &P, uint64_t seed, int trial, double delta_coef, double delta_exp) {
  int L = P.L_size;
  std::vector<int> N(L, 0), nreal(L, 0);
  std::vector<double> rsum(L, 0.0);
  RefResult R;
  auto draw = [&](int l) {
    R.trace.push_back(l);
    int r = sample_reward(seed, trial, l, nreal[l], P.nodes[P.l_to_n[l]].true_mu);
    rsum[l] += r; nreal[l]++; N[l]++; R.tau++;
  };
  for (int l = 0; l < L; l++) draw(l);
  RefState S;
  for (long t = 1;; t++) {
    ref_compute(P, N, nreal, rsum, S);
    int least_leaf = 0, least_count = N[0];
    for (int i = 1; i < L; i++) if (least_count > N[i]) { least_count = N[i]; least_leaf = i; }
    int next;
    if (least_count < std::sqrt((double)t) - L / 2.0) next = least_leaf;
    else {
      const auto &w = S.w[0];
      double mx = -1e100; next = -1;
      for (int i = 0; i < L; i++) { double v = w[i] / (double)N[i]; if (next < 0 || v > mx * (1.0 + RD_TIE)) { mx = v; next = i; } }  // 同値は小さい葉番号 (RD_TIE)
    }
    draw(next);
    ref_compute(P, N, nreal, rsum, S);
    double b = std::log(std::log(t + 1.0)) - std::log(delta_coef) - delta_exp * std::log(10.0);
    if (S.Z[0] >= b) { R.win = S.mu[0] >= P.theta; return R; }
  }
}

#endif
