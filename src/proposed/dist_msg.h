// dist_msg.h
// ノード分散型 RD-Tracking-TMCTS: 共通定義 (問題, メッセージ, サンプラ, 局所集約式)
#ifndef DIST_MSG_H
#define DIST_MSG_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

constexpr int WIN = 0;
constexpr int LOSE = 1;

inline double KLdiv(double p, double q) {
  constexpr double eps = 1e-15;
  p = std::clamp(p, eps, 1.0 - eps);
  q = std::clamp(q, eps, 1.0 - eps);
  return p * std::log(p / q) + (1.0 - p) * std::log((1.0 - p) / (1.0 - q));
}

// ---------------------------------------------------------------------------
// 問題 (木の形 + 真の平均)
// ---------------------------------------------------------------------------
struct PNode {
  int id = 0, depth = 0;
  bool is_leaf = false;
  bool is_max = true;
  int parent = -1;
  std::vector<int> child;
  double true_mu = 0.0;
  int leaf_idx = -1;
};

struct Problem {
  int N_size = 0, L_size = 0;
  double theta = 0.5;
  bool is_win = true;
  std::vector<PNode> nodes;
  std::vector<int> l_to_n;

  bool read_probfile(const std::string &filename) {
    std::ifstream ifs(filename);
    if (!ifs) return false;
    std::string tmp;
    ifs >> tmp >> N_size;
    nodes.assign(N_size, PNode());
    ifs >> tmp >> theta >> tmp;
    is_win = (tmp == "win");
    ifs >> tmp;  // [nodes]
    L_size = 0;
    l_to_n.clear();
    for (int id = 0; id < N_size; id++) {
      PNode &n = nodes[id];
      std::string leaf, type;
      ifs >> n.id >> n.depth >> leaf >> type >> n.true_mu >> n.parent;
      int cc;
      ifs >> cc;
      n.child.resize(cc);
      for (int c = 0; c < cc; c++) ifs >> n.child[c];
      n.is_leaf = (leaf == "true");
      n.is_max = (type == "MAX");
      if (n.is_leaf) {
        n.leaf_idx = L_size++;
        l_to_n.push_back(id);
      }
    }
    ifs >> tmp;
    return tmp == "end";
  }

  // テスト用ランダム木 (BFS順にid付け. 偶数深さがMAX)
  void make_random(uint64_t seed, int max_depth, int max_branch, double p_expand) {
    std::mt19937_64 g(seed);
    std::uniform_real_distribution<double> U(0, 1);
    nodes.clear();
    l_to_n.clear();
    L_size = 0;
    std::vector<int> queue = {0};
    nodes.push_back(PNode());
    nodes[0].id = 0;
    nodes[0].depth = 0;
    nodes[0].is_max = true;
    size_t qi = 0;
    while (qi < queue.size()) {
      int id = queue[qi++];
      bool expand = nodes[id].depth < max_depth && (id == 0 || U(g) < p_expand);
      if (expand) {
        int k = 2 + (int)(g() % (uint64_t)(max_branch - 1));
        for (int i = 0; i < k; i++) {
          PNode c;
          c.id = (int)nodes.size();
          c.depth = nodes[id].depth + 1;
          c.is_max = (c.depth % 2 == 0);
          c.parent = id;
          nodes[id].child.push_back(c.id);
          nodes.push_back(c);
          queue.push_back(c.id);
        }
      }
    }
    N_size = (int)nodes.size();
    for (auto &n : nodes) {
      n.is_leaf = n.child.empty();
      if (n.is_leaf) {
        n.leaf_idx = L_size++;
        l_to_n.push_back(n.id);
        n.true_mu = U(g);
      }
    }
    theta = 0.5;
    is_win = true;
  }
};

// ---------------------------------------------------------------------------
// 試行・葉・サンプル番号から一意に決まる乱数 (到着順序に依らず再現可能)
// ---------------------------------------------------------------------------
inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline int sample_reward(uint64_t seed, int trial, int leaf, int k, double mu) {
  uint64_t h = splitmix64(seed);
  h = splitmix64(h ^ (uint64_t)(trial + 1));
  h = splitmix64(h ^ ((uint64_t)(leaf + 1) << 20));
  h = splitmix64(h ^ (uint64_t)(k + 1));
  double u = (double)(h >> 11) * (1.0 / 9007199254740992.0);
  return u < mu ? 1 : 0;
}

// ---------------------------------------------------------------------------
// メッセージ (POD: MPI_BYTE でそのまま送る)
// ---------------------------------------------------------------------------
enum MsgType : int { MSG_DRAW = 0, MSG_UPDATE = 1, MSG_STOP = 2 };

// 部分木の要約. 子から親へ UPDATE で運ぶ (WIN用とLOSE用の両方を持つ)
struct Summary {
  double mu;
  int n_seen;      // 1回以上実サンプルを得た葉の数
  int minN;        // 部分木内の葉の最小 N (発行済み回数)
  int argminLeaf;  // その葉 (同値なら葉番号最小)
  double d[2];     // 解きやすさ d_s
  double Z[2];     // GLR統計量
  double RD[2];    // max_l w^s_l / N_l
  int I[2];        // RD を与える葉
};

inline bool summary_eq(const Summary &a, const Summary &b) {
  return a.mu == b.mu && a.n_seen == b.n_seen && a.minN == b.minN &&
         a.argminLeaf == b.argminLeaf && a.d[0] == b.d[0] && a.d[1] == b.d[1] &&
         a.Z[0] == b.Z[0] && a.Z[1] == b.Z[1] && a.RD[0] == b.RD[0] &&
         a.RD[1] == b.RD[1] && a.I[0] == b.I[0] && a.I[1] == b.I[1];
}
// モードmの観点だけでの一致 (打ち切りの潜在効果の計測用)
inline bool summary_eq_mode(const Summary &a, const Summary &b, int m) {
  return a.mu == b.mu && a.n_seen == b.n_seen && a.minN == b.minN &&
         a.argminLeaf == b.argminLeaf && a.d[m] == b.d[m] && a.Z[m] == b.Z[m] &&
         a.RD[m] == b.RD[m] && a.I[m] == b.I[m];
}

struct Msg {
  int type;
  int trial;
  int dst;     // 宛先ノードID (STOPでは未使用)
  int src;     // UPDATE: 送信元(子)ノードID
  int leaf;    // DRAW: 葉番号
  int mode;    // DRAW: 0=通常期間, 1=強制探索期間
  int vl;      // UPDATE: virtual lossフラグ
  int tok;     // UPDATE: 打ち切り時に根へ直送する完了通知 (要約なし)
  Summary s;
};

// ---------------------------------------------------------------------------
// 局所集約式
// ---------------------------------------------------------------------------
// RD の比較. 数学的に同値な値は浮動小数点の演算順序の違いで末尾がぶれるため,
// 相対誤差 RD_TIE 以内は同値とみなし葉番号の小さい方を採る (逐次参照実装も同じ規則).
constexpr double RD_TIE = 1e-12;
inline bool better_RD(double v, int leaf, double bv, int bleaf) {
  if (v > bv * (1.0 + RD_TIE)) return true;
  return v >= bv * (1.0 - RD_TIE) && leaf < bleaf;
}

inline Summary leaf_summary(int leaf, int N, int nreal, double rsum, double theta) {
  constexpr double eps = 1e-5;
  Summary s{};
  double mu = nreal > 0 ? rsum / nreal : 0.0;
  s.mu = mu;
  s.n_seen = nreal > 0 ? 1 : 0;
  s.minN = N;
  s.argminLeaf = leaf;
  s.d[WIN] = mu >= theta ? KLdiv(std::max(mu, theta + eps), theta) : 0.0;
  s.d[LOSE] = mu < theta ? KLdiv(std::min(mu, theta - eps), theta) : 0.0;
  s.Z[WIN] = mu >= theta ? nreal * KLdiv(mu, theta) : 0.0;
  s.Z[LOSE] = mu < theta ? nreal * KLdiv(mu, theta) : 0.0;
  double rd = N > 0 ? 1.0 / N : 1e300;
  s.RD[WIN] = s.RD[LOSE] = rd;
  s.I[WIN] = s.I[LOSE] = leaf;
  return s;
}

// 子の要約から親(is_max)の要約を作る
inline Summary combine(bool is_max, const std::vector<const Summary *> &cs) {
  Summary s{};
  s.mu = is_max ? 0.0 : 1.0;
  s.n_seen = 0;
  s.minN = cs[0]->minN;
  s.argminLeaf = cs[0]->argminLeaf;
  for (const Summary *c : cs) {
    s.mu = is_max ? std::max(s.mu, c->mu) : std::min(s.mu, c->mu);
    s.n_seen += c->n_seen;
    if (c->minN < s.minN || (c->minN == s.minN && c->argminLeaf < s.argminLeaf)) {
      s.minN = c->minN;
      s.argminLeaf = c->argminLeaf;
    }
  }
  for (int m = 0; m < 2; m++) {
    bool choice = (is_max && m == WIN) || (!is_max && m == LOSE);
    if (choice) {
      // 子のうち d 最大 (先頭優先) を採用. Z は和
      int bi = 0;
      double bd = cs[0]->d[m];
      double z = 0.0;
      for (size_t i = 0; i < cs.size(); i++) {
        if (cs[i]->d[m] > bd) { bd = cs[i]->d[m]; bi = (int)i; }
        z += cs[i]->Z[m];
      }
      s.d[m] = bd;
      s.Z[m] = z;
      if (bd > 0) { s.RD[m] = cs[bi]->RD[m]; s.I[m] = cs[bi]->I[m]; }
      else { s.RD[m] = -1.0; s.I[m] = -1; }
    } else {
      bool zero = false;
      double inv = 0.0, z = 1e100;
      for (const Summary *c : cs) {
        if (c->d[m] > 0) inv += 1.0 / c->d[m]; else zero = true;
        z = std::min(z, c->Z[m]);
      }
      s.Z[m] = z;
      if (zero) { s.d[m] = 0.0; s.RD[m] = -1.0; s.I[m] = -1; }
      else {
        s.d[m] = 1.0 / inv;
        double br = -1e300; int bl = -1;
        for (const Summary *c : cs) {
          double v = (1.0 / c->d[m]) / inv * c->RD[m];
          if (bl < 0 || better_RD(v, c->I[m], br, bl)) { br = v; bl = c->I[m]; }
        }
        s.RD[m] = br;
        s.I[m] = bl;
      }
    }
  }
  return s;
}

#endif
