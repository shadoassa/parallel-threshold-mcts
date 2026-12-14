// dist_args.h: コマンドライン引数 (experiment_dist / sim_dist 共通)
#ifndef DIST_ARGS_H
#define DIST_ARGS_H

#include <cstdlib>
#include <string>
#include "dist_node.h"

struct DistArgs {
  std::string probfile = "prob.txt", outfile = "result_dist.txt", tracefile;
  double theta = -1.0;
  int itr = 100;
  int K = -1;  // <0 なら P
  bool vl = false, cutoff = false, silent = false;
  long delay_us = 0;   // MPI版: サンプリング1回の人工遅延
  uint64_t seed = 12345;
  double delta_coef = 1.0, delta_exp = -1.0;
  // sim_dist 用
  int simP = 4;
  double hop = 0.0, cost = 0.0;

  bool parse(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      auto nx = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
      if (a == "-p" || a == "--prob") probfile = nx();
      else if (a == "-o" || a == "--out") outfile = nx();
      else if (a == "-i" || a == "--itr") itr = std::atoi(nx().c_str());
      else if (a == "-t" || a == "--theta") theta = std::stod(nx());
      else if (a == "-d" || a == "--delta") {
        std::string s = nx();
        auto pos = s.find_first_of("eE");
        delta_coef = std::stod(s.substr(0, pos));
        delta_exp = pos == std::string::npos ? 0.0 : std::stod(s.substr(pos + 1));
      }
      else if (a == "--K") K = std::atoi(nx().c_str());
      else if (a == "--vl") vl = true;
      else if (a == "--cutoff") cutoff = true;
      else if (a == "--silent") silent = true;
      else if (a == "--delay-us") delay_us = std::atol(nx().c_str());
      else if (a == "--seed") seed = std::stoull(nx());
      else if (a == "--trace") tracefile = nx();
      else if (a == "--simP") simP = std::atoi(nx().c_str());
      else if (a == "--hop") hop = std::stod(nx());
      else if (a == "--cost") cost = std::stod(nx());
      else { std::cerr << "error: unknown argument [" << a << "]\n"; return false; }
    }
    return true;
  }
  Config config(int P) const {
    Config c;
    c.K = K < 0 ? P : K;
    c.vl = vl; c.cutoff = cutoff; c.seed = seed;
    c.delta_coef = delta_coef; c.delta_exp = delta_exp;
    return c;
  }
};

#endif
