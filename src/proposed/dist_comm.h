// dist_comm.h: NodeSet を MPI 上で動かす通信層.
//   ノード -> ランクは id % P (根は rank 0). 同一ランク内のメッセージはローカルキューで渡す.
//   各ランクは (1) MPI受信の取り込み (2) サンプリング完了処理 (3) ローカルキューの処理 を繰り返す.
#ifndef DIST_COMM_H
#define DIST_COMM_H

#include <chrono>
#include <deque>
#include <list>
#include <queue>
#include <thread>
#include <mpi.h>
#include "dist_node.h"

constexpr int TAG_MSG = 7;

class MpiIo : public Io {
 public:
  using Clock = std::chrono::steady_clock;
  struct Sample { Clock::time_point ready; long seq; int leaf, trial;
    bool operator<(const Sample &o) const { return ready > o.ready || (ready == o.ready && seq > o.seq); } };
  struct Pending { MPI_Request req; Msg m; };

  int rank, size;
  long delay_us;
  std::deque<Msg> localq;
  std::vector<Msg> future;
  std::priority_queue<Sample> samples;
  std::list<Pending> sends;
  long seq = 0;
  long stale_dropped = 0;
  NodeSet *ns = nullptr;
  bool stopped = false;

  MpiIo(int r, int s, long delay) : rank(r), size(s), delay_us(delay) {}

  void send(const Msg &m) override {
    int dst = m.dst % size;
    if (dst == rank) { localq.push_back(m); return; }
    post(dst, m);
  }
  void schedule_sample(int leaf, int trial) override {
    samples.push({Clock::now() + std::chrono::microseconds(delay_us), seq++, leaf, trial});
  }
  void send_stop(int trial) override {
    Msg s{};
    s.type = MSG_STOP; s.trial = trial;
    for (int r = 0; r < size; r++) if (r != rank) post(r, s);
  }

  void post(int dst, const Msg &m) {
    sends.push_back(Pending{MPI_REQUEST_NULL, m});
    Pending &p = sends.back();
    MPI_Isend(&p.m, (int)sizeof(Msg), MPI_BYTE, dst, TAG_MSG, MPI_COMM_WORLD, &p.req);
  }
  void reap() {
    for (auto it = sends.begin(); it != sends.end();) {
      int f = 0;
      MPI_Test(&it->req, &f, MPI_STATUS_IGNORE);
      if (f) it = sends.erase(it); else ++it;
    }
  }
  // 受信を全て取り込む. 現試行の STOP を見たら stopped を立てる (STOP は最優先)
  bool drain() {
    bool any = false;
    int flag = 1;
    while (true) {
      MPI_Iprobe(MPI_ANY_SOURCE, TAG_MSG, MPI_COMM_WORLD, &flag, MPI_STATUS_IGNORE);
      if (!flag) break;
      Msg m;
      MPI_Status st;
      MPI_Recv(&m, (int)sizeof(Msg), MPI_BYTE, MPI_ANY_SOURCE, TAG_MSG, MPI_COMM_WORLD, &st);
      any = true;
      if (m.trial < ns->trial) { stale_dropped++; continue; }
      if (m.trial > ns->trial) { future.push_back(m); continue; }
      if (m.type == MSG_STOP) { stopped = true; continue; }
      localq.push_back(m);
    }
    return any;
  }

  // 1試行を実行する. 根ランクは結果が出るまで, 他ランクはSTOPを受けるまで.
  void run_trial(int trial, bool is_root_rank) {
    ns->reset(trial);
    stopped = false;
    localq.clear();
    while (!samples.empty()) samples.pop();
    std::vector<Msg> keep;
    for (const Msg &m : future) {
      if (m.trial == trial) {
        if (m.type == MSG_STOP) stopped = true; else localq.push_back(m);
      } else if (m.trial > trial) keep.push_back(m);
      else stale_dropped++;
    }
    future.swap(keep);
    if (is_root_rank) ns->start();
    while (true) {
      drain();
      if (stopped || (is_root_rank && ns->result.done)) break;
      bool prog = false;
      auto now = Clock::now();
      while (!samples.empty() && samples.top().ready <= now) {
        Sample s = samples.top(); samples.pop();
        ns->complete_sample(s.leaf, s.trial);
        prog = true;
      }
      size_t n = localq.size();
      for (size_t i = 0; i < n && !(is_root_rank && ns->result.done); i++) {
        Msg m = localq.front(); localq.pop_front();
        ns->handle(m);
        prog = true;
      }
      reap();
      if (!prog) {
        if (!sends.empty() || !samples.empty()) std::this_thread::yield();
        else std::this_thread::yield();
      }
    }
    localq.clear();
    while (!samples.empty()) samples.pop();
  }

  // 全試行終了後: 未達メッセージを受け捨てて送信を完了させる
  void shutdown() {
    MPI_Request bar;
    MPI_Ibarrier(MPI_COMM_WORLD, &bar);
    int done = 0;
    while (!done) {
      int flag;
      MPI_Iprobe(MPI_ANY_SOURCE, TAG_MSG, MPI_COMM_WORLD, &flag, MPI_STATUS_IGNORE);
      if (flag) { Msg m; MPI_Recv(&m, (int)sizeof(Msg), MPI_BYTE, MPI_ANY_SOURCE, TAG_MSG, MPI_COMM_WORLD, MPI_STATUS_IGNORE); }
      reap();
      MPI_Test(&bar, &done, MPI_STATUS_IGNORE);
    }
    // 自分の送信が全て受理されるまで (相手はIbarrier後もdrainし続ける保証がないため待ち時間を制限)
    auto t0 = Clock::now();
    while (!sends.empty() && Clock::now() - t0 < std::chrono::seconds(1)) {
      int flag;
      MPI_Iprobe(MPI_ANY_SOURCE, TAG_MSG, MPI_COMM_WORLD, &flag, MPI_STATUS_IGNORE);
      if (flag) { Msg m; MPI_Recv(&m, (int)sizeof(Msg), MPI_BYTE, MPI_ANY_SOURCE, TAG_MSG, MPI_COMM_WORLD, MPI_STATUS_IGNORE); }
      reap();
    }
    for (auto &p : sends) if (p.req != MPI_REQUEST_NULL) MPI_Cancel(&p.req);
    sends.clear();
  }
};

#endif
