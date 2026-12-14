// dist_sim.h
// 離散事象シミュレータ (MPI不使用). NodeSet を1つ持ち, ランク割当 id%P, 1サンプルの所要時間,
// メッセージ伝送遅延, メッセージ1件の処理コストをモデル化して論理時間を測る.
#ifndef DIST_SIM_H
#define DIST_SIM_H

#include <queue>
#include "dist_node.h"

struct SimParams {
  int P = 1;            // ランク数 (処理の直列化と宛先の割当に使う)
  double sample = 1.0;  // 1サンプルの所要時間
  double hop = 0.0;     // ランク間メッセージの伝送遅延
  double cost = 0.0;    // メッセージ1件の処理コスト (ランクごとに直列)
};

class Sim : public Io {
 public:
  struct Ev {
    double t;
    long seq;
    int kind;  // 0=メッセージ, 1=サンプル完了
    Msg m;
    int leaf, trial;
    bool operator<(const Ev &o) const { return t > o.t || (t == o.t && seq > o.seq); }
  };
  const Problem &P;
  SimParams sp;
  NodeSet ns;
  std::priority_queue<Ev> q;
  std::vector<double> busy;
  std::vector<long> rank_msgs;
  double now = 0;
  long seq = 0;
  double stop_time = 0;
  long total_msgs = 0;

  Sim(const Problem &p, const Config &c, const SimParams &s)
      : P(p), sp(s), ns(p, c, std::vector<char>(p.N_size, 1), this) {
    busy.assign(sp.P, 0.0);
    rank_msgs.assign(sp.P, 0);
  }

  int rank_of(int node) const { return node % sp.P; }

  void send(const Msg &m) override {
    bool same = (m.type == MSG_UPDATE || m.type == MSG_DRAW) && m.src >= 0 &&
                rank_of(m.src) == rank_of(m.dst);
    // 根 (src=0 のDRAW) も同一ランク判定に含まれる
    Ev e{now + (same ? 0.0 : sp.hop), seq++, 0, m, 0, 0};
    q.push(e);
  }
  void schedule_sample(int leaf, int trial) override {
    Ev e{now + sp.sample, seq++, 1, Msg(), leaf, trial};
    q.push(e);
  }
  void send_stop(int) override { stop_time = now; }

  // 1試行を実行. 戻り値: 結果. stop_time に論理時間.
  TrialResult run(int trial) {
    q = decltype(q)();
    std::fill(busy.begin(), busy.end(), 0.0);
    now = 0; stop_time = 0;
    ns.reset(trial);
    ns.start();
    while (!q.empty() && !ns.result.done) {
      Ev e = q.top(); q.pop();
      if (e.kind == 1) { now = e.t; ns.complete_sample(e.leaf, e.trial); continue; }
      int r = rank_of(e.m.dst);
      double start = std::max(e.t, busy[r]);
      busy[r] = start + sp.cost;
      now = busy[r];
      rank_msgs[r]++;
      total_msgs++;
      ns.handle(e.m);
    }
    return ns.result;
  }
};

#endif
