// dist_node.h
// ノード分散型 RD-Tracking-TMCTS: ノードアクター + 根コントローラ.
// 通信 (MPI / シミュレータ) は Io インタフェースの背後に隠す.
#ifndef DIST_NODE_H
#define DIST_NODE_H

#include "dist_msg.h"

struct Config {
  int K = 1;            // 同時に未完了にできるDRAW数
  bool vl = false;      // virtual loss
  bool cutoff = false;  // UPDATE打ち切り (要約不変なら親へ送らない)
  uint64_t seed = 12345;
  double delta_coef = 1.0, delta_exp = -1.0;
};

class Io {
 public:
  virtual ~Io() = default;
  virtual void send(const Msg &m) = 0;                    // 任意ノード宛(同一ランク含む)
  virtual void schedule_sample(int leaf, int trial) = 0;  // サンプリング完了後 complete_sample を呼ぶ
  virtual void send_stop(int trial) = 0;                  // 全ランクへSTOP
};

struct NodeStat {
  long handled = 0, sent = 0, cut = 0, tokens = 0;
  long cut_if_win = 0, cut_if_lose = 0;  // 片方のモードだけ見れば打ち切れた回数
};

struct TrialResult {
  bool done = false;
  bool win = false;
  long tau = 0;  // 発行済みDRAW総数 (未完了を含む)
};

class NodeSet {
 public:
  const Problem &P;
  Config cfg;
  Io *io = nullptr;
  std::vector<char> local;  // このNodeSetが担当するノード
  int trial = 0;

  std::vector<NodeStat> stat;
  std::vector<int> leafN, leafNreal;
  std::vector<double> leafRsum;
  std::vector<Summary> cur, last_sent;
  std::vector<std::vector<Summary>> childS;
  std::vector<int> child_pos;  // 親内での位置
  std::vector<int> trace;      // 根が発行したDRAW対象葉の系列 (テスト用)
  bool record_trace = false;

  // 根コントローラ
  bool has_root = false;
  bool in_init = true;
  int next_init = 0, completed = 0;
  long issued = 0, issued_main = 0;
  int inflight = 0;
  TrialResult result;

  NodeSet(const Problem &p, const Config &c, std::vector<char> loc, Io *io_)
      : P(p), cfg(c), io(io_), local(std::move(loc)) {
    stat.assign(P.N_size, NodeStat());
    child_pos.assign(P.N_size, 0);
    for (auto &n : P.nodes)
      for (size_t i = 0; i < n.child.size(); i++) child_pos[n.child[i]] = (int)i;
    has_root = local[0];
    childS.resize(P.N_size);
    for (int i = 0; i < P.N_size; i++)
      if (local[i] && !P.nodes[i].is_leaf) childS[i].resize(P.nodes[i].child.size());
  }

  // 試行開始: 状態を初期化 (全ノードの初期要約は決定的なので通信不要)
  void reset(int new_trial) {
    trial = new_trial;
    leafN.assign(P.L_size, 0);
    leafNreal.assign(P.L_size, 0);
    leafRsum.assign(P.L_size, 0.0);
    cur.assign(P.N_size, Summary());
    for (int i = P.N_size - 1; i >= 0; i--) {
      const PNode &n = P.nodes[i];
      if (n.is_leaf) cur[i] = leaf_summary(n.leaf_idx, 0, 0, 0.0, P.theta);
      else {
        std::vector<const Summary *> cs;
        for (int c : n.child) cs.push_back(&cur[c]);
        cur[i] = combine(n.is_max, cs);
      }
    }
    last_sent = cur;
    for (int i = 0; i < P.N_size; i++) {
      if (!local[i] || P.nodes[i].is_leaf) continue;
      const PNode &n = P.nodes[i];
      for (size_t k = 0; k < n.child.size(); k++) childS[i][k] = cur[n.child[k]];
    }
    in_init = true;
    next_init = 0;
    completed = 0;
    issued = issued_main = 0;
    inflight = 0;
    result = TrialResult();
    trace.clear();
  }

  double beta(long t) const {
    return std::log(std::log(t + 1.0)) - std::log(cfg.delta_coef) - cfg.delta_exp * std::log(10.0);
  }

  // 根のコントローラ開始
  void start() { if (has_root) fill(); }

  void handle(const Msg &m) {
    if (m.trial != trial) return;
    if (m.type == MSG_DRAW) on_draw(m);
    else if (m.type == MSG_UPDATE) on_update(m);
  }

  void complete_sample(int leaf, int tr) {
    if (tr != trial) return;
    int nid = P.l_to_n[leaf];
    int r = sample_reward(cfg.seed, trial, leaf, leafNreal[leaf], P.nodes[nid].true_mu);
    leafRsum[leaf] += r;
    leafNreal[leaf]++;
    if (!cfg.vl) leafN[leaf]++;
    send_leaf_update(leaf, 0);
  }

 private:
  void send_leaf_update(int leaf, int vl) {
    int nid = P.l_to_n[leaf];
    cur[nid] = leaf_summary(leaf, leafN[leaf], leafNreal[leaf], leafRsum[leaf], P.theta);
    Msg u{};
    u.type = MSG_UPDATE; u.trial = trial; u.dst = P.nodes[nid].parent; u.src = nid;
    u.vl = vl; u.s = cur[nid];
    stat[nid].sent++;
    io->send(u);
  }

  void on_draw(const Msg &m) {
    int nid = P.l_to_n[m.leaf];
    stat[nid].handled++;
    if (cfg.vl) {
      leafN[m.leaf]++;
      send_leaf_update(m.leaf, 1);
    }
    io->schedule_sample(m.leaf, trial);
  }

  void on_update(const Msg &m) {
    int s = m.dst;
    stat[s].handled++;
    if (m.tok) { if (s == 0) root_event(); return; }
    const PNode &n = P.nodes[s];
    childS[s][child_pos[m.src]] = m.s;
    std::vector<const Summary *> cs;
    for (auto &c : childS[s]) cs.push_back(&c);
    cur[s] = combine(n.is_max, cs);
    if (s == 0) { if (!m.vl) root_event(); return; }
    bool differ = !summary_eq(cur[s], last_sent[s]);
    if (differ) {  // 計測用: 片モードだけ見れば打ち切れた回数
      if (summary_eq_mode(cur[s], last_sent[s], WIN)) stat[s].cut_if_win++;
      if (summary_eq_mode(cur[s], last_sent[s], LOSE)) stat[s].cut_if_lose++;
    }
    if (!cfg.cutoff || differ) {
      Msg u{};
      u.type = MSG_UPDATE; u.trial = trial; u.dst = n.parent; u.src = s;
      u.vl = m.vl; u.s = cur[s];
      last_sent[s] = cur[s];
      stat[s].sent++;
      io->send(u);
    } else {
      stat[s].cut++;
      if (!m.vl) {  // 完了通知だけ根へ直送 (根が次のDRAWを出せるように)
        Msg t{};
        t.type = MSG_UPDATE; t.trial = trial; t.dst = 0; t.src = s; t.tok = 1;
        stat[s].tokens++;
        io->send(t);
      }
    }
  }

  // 根: 完了通知 (vl=false の UPDATE または 打ち切りトークン) を受けた
  void root_event() {
    if (result.done) return;
    completed++;
    inflight--;
    if (in_init) {
      if (completed >= P.L_size) in_init = false;
    } else {
      int m = cur[0].mu >= P.theta ? WIN : LOSE;
      if (issued_main >= 1 && cur[0].Z[m] >= beta(issued_main)) {
        result.done = true;
        result.win = cur[0].mu >= P.theta;
        result.tau = issued;
        io->send_stop(trial);
        return;
      }
    }
    fill();
  }

  void issue(int leaf, int mode) {
    Msg d{};
    d.type = MSG_DRAW; d.trial = trial; d.dst = P.l_to_n[leaf]; d.src = 0;
    d.leaf = leaf; d.mode = mode;
    issued++;
    inflight++;
    if (record_trace) trace.push_back(leaf);
    io->send(d);
  }

  void fill() {
    while (inflight < cfg.K && !result.done) {
      if (in_init) {
        if (next_init >= P.L_size) break;
        issue(next_init++, 1);
      } else {
        long t = issued_main + 1;
        const Summary &r = cur[0];
        double thr = std::sqrt((double)t) - P.L_size / 2.0;
        int leaf, mode;
        if (r.minN < thr) { leaf = r.argminLeaf; mode = 1; }
        else {
          int m = r.mu >= P.theta ? WIN : LOSE;
          leaf = r.d[m] > 0 ? r.I[m] : r.argminLeaf;
          mode = 0;
        }
        issued_main++;
        issue(leaf, mode);
      }
    }
  }
};

#endif
