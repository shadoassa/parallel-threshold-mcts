/*
  mpic++ -std=c++20 -O2 experiment_dist.cpp -o experiment_dist
  mpirun -np <P> ./experiment_dist -p prob.txt -d 1e-1 -i 100 -o result.txt [--K k] [--vl] [--cutoff] [--delay-us us]

  ノード分散型 RD-Tracking-TMCTS (MPI). マスター・ワーカー型 (experiment_mpi.cpp) とは別実装.
  各ノードが局所状態とメッセージキューを持ち, DRAW(根->葉)/UPDATE(子->親)/STOP で動作する.
*/
#include <cstdio>
#include "dist_args.h"
#include "dist_comm.h"

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  DistArgs a;
  if (!a.parse(argc, argv)) { MPI_Abort(MPI_COMM_WORLD, 1); }
  Problem P;
  if (!P.read_probfile(a.probfile)) {
    if (rank == 0) std::cerr << "error: cannot read " << a.probfile << "\n";
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  if (a.theta > 0) P.theta = a.theta;
  Config cfg = a.config(size);

  std::vector<char> local(P.N_size, 0);
  for (int i = 0; i < P.N_size; i++) local[i] = (i % size == rank);
  MpiIo io(rank, size, a.delay_us);
  NodeSet ns(P, cfg, local, &io);
  io.ns = &ns;
  ns.record_trace = (rank == 0 && !a.tracefile.empty());

  double s_tau = 0, s_tau2 = 0;
  int correct = 0;
  std::vector<std::vector<int>> traces;
  MPI_Barrier(MPI_COMM_WORLD);
  auto t0 = std::chrono::steady_clock::now();
  for (int tr = 0; tr < a.itr; tr++) {
    io.run_trial(tr, rank == 0);
    if (rank == 0) {
      correct += (ns.result.win == P.is_win);
      s_tau += ns.result.tau;
      s_tau2 += (double)ns.result.tau * ns.result.tau;
      if (ns.record_trace) traces.push_back(ns.trace);
    }
  }
  io.shutdown();
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  // ノード統計を集約
  int n = P.N_size;
  std::vector<long> mine(6 * n), all(6 * n);
  for (int i = 0; i < n; i++) {
    const NodeStat &s = ns.stat[i];
    mine[6 * i] = s.handled; mine[6 * i + 1] = s.sent; mine[6 * i + 2] = s.cut;
    mine[6 * i + 3] = s.tokens; mine[6 * i + 4] = s.cut_if_win; mine[6 * i + 5] = s.cut_if_lose;
  }
  MPI_Reduce(mine.data(), all.data(), 6 * n, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
  long stale = io.stale_dropped, stale_all = 0;
  MPI_Reduce(&stale, &stale_all, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

  if (rank == 0) {
    double it = a.itr, tau_avg = s_tau / it;
    double var = std::max(0.0, s_tau2 / it - tau_avg * tau_avg);
    long root_h = all[0], sent = 0, cut = 0, tok = 0, cw = 0, cl = 0, total = 0;
    std::vector<long> rank_h(size, 0);
    for (int i = 0; i < n; i++) {
      total += all[6 * i];
      rank_h[i % size] += all[6 * i];
      if (!P.nodes[i].is_leaf) { sent += all[6 * i + 1]; cut += all[6 * i + 2]; tok += all[6 * i + 3]; cw += all[6 * i + 4]; cl += all[6 * i + 5]; }
    }
    long maxr = *std::max_element(rank_h.begin(), rank_h.end());
    std::ofstream ofs(a.outfile);
    ofs << "probfile: " << a.probfile << "\n";
    ofs << "theta: " << P.theta << "\n";
    ofs << "delta: " << a.delta_coef << "e" << a.delta_exp << "\n";
    ofs << "algorithm: Node-distributed RD-Tracking (MPI)\n";
    ofs << "mpi_size: " << size << "\n";
    ofs << "K: " << cfg.K << "\n";
    ofs << "vl: " << cfg.vl << "\n";
    ofs << "cutoff: " << cfg.cutoff << "\n";
    ofs << "delay_us: " << a.delay_us << "\n";
    ofs << "seed: " << a.seed << "\n";
    ofs << "itr: " << a.itr << "\n";
    ofs << "correct_count: " << correct << "\n";
    ofs << "tau_avg: " << tau_avg << "\n";
    ofs << "tau_var: " << var << "\n";
    ofs << "tau_stddev: " << std::sqrt(var) << "\n";
    ofs << "wall_sec: " << wall << "\n";
    ofs << "wall_sec_per_trial: " << wall / it << "\n";
    ofs << "msgs_per_trial_total: " << total / it << "\n";
    ofs << "msgs_per_trial_root: " << root_h / it << "\n";
    ofs << "msgs_per_trial_max_rank: " << maxr / it << "\n";
    ofs << "internal_update_sent_per_trial: " << sent / it << "\n";
    ofs << "cut_per_trial: " << cut / it << "\n";
    ofs << "tokens_per_trial: " << tok / it << "\n";
    ofs << "cut_if_win_only_per_trial: " << cw / it << "\n";
    ofs << "cut_if_lose_only_per_trial: " << cl / it << "\n";
    ofs << "stale_dropped_total: " << stale_all << "\n";
    ofs.close();
    if (!a.tracefile.empty()) {
      std::ofstream tf(a.tracefile);
      for (size_t t = 0; t < traces.size(); t++) {
        tf << t;
        for (int l : traces[t]) tf << " " << l;
        tf << "\n";
      }
    }
    if (!a.silent) std::cout << "finish\n-> " << a.outfile << "\n";
  }
  MPI_Finalize();
  return 0;
}
