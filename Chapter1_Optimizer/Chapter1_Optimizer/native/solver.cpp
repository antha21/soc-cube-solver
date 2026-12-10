#include "state.hpp"
#include "stickers.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
using Clock = std::chrono::steady_clock;
struct Table {
  std::vector<uint8_t> d;
  Table(std::string p, size_t n) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in || size_t(in.tellg()) != n / 2)
      throw std::runtime_error("PDB size/open failed: " + p);
    in.seekg(0);
    d.resize(n / 2);
    if (!in.read((char *)d.data(), d.size()))
      throw std::runtime_error("PDB read failed");
    size_t zeros = 0;
    for (auto b : d)
      for (int x : {b & 15, b >> 4}) {
        if (x == 15)
          throw std::runtime_error("Incomplete PDB");
        zeros += x == 0;
      }
    if (zeros != 1 || get(0) != 0)
      throw std::runtime_error("Invalid PDB zero");
  }
  int get(uint32_t i) const { return (d.at(i / 2) >> (4 * (i % 2))) & 15; }
};
struct Search {
  Table cc, e;
  bool dual;
  uint64_t nodes = 0, cap;
  Clock::time_point start;
  double seconds;
  bool stopped = false;
  std::string stopReason;
  std::vector<int> path;
  Search(std::string dir, bool d, uint64_t c, double sec)
      : cc(dir + "/corner_center.pdb", 352719360),
        e(dir + "/edge.pdb", 42577920), dual(d), cap(c), seconds(sec) {
    for (int a = 0; a < 18; a++) {
      auto ids = coordinates(move(solved(), a));
      if (cc.get(ids.first) != 1 || e.get(ids.second) != 1)
        throw std::runtime_error("Single-move PDB check failed: " + name(a));
    }
  }
  int base(const State &s) {
    auto ids = coordinates(s);
    return std::max(cc.get(ids.first), e.get(ids.second));
  }
  int h(const State &s) {
    int v = base(s);
    return dual ? std::max(v, base(invert(s))) : v;
  }
  bool dfs(const State &s, int g, int bound, int prev) {
    if (nodes >= cap) {
      stopped = true;
      stopReason = "node_budget";
      return false;
    }
    if (std::chrono::duration<double>(Clock::now() - start).count() >=
        seconds) {
      stopped = true;
      stopReason = "time_budget";
      return false;
    }
    nodes++;
    if (g + h(s) > bound)
      return false;
    if (s == solved())
      return true;
    if (g == bound)
      return false;
    for (int a = 0; a < 18; a++) {
      int f = a / 3;
      if (f == prev || (prev >= 0 && f / 2 == prev / 2 && f > prev))
        continue;
      path.push_back(a);
      if (dfs(move(s, a), g + 1, bound, f))
        return true;
      path.pop_back();
      if (stopped)
        return false;
    }
    return false;
  }
};
int main(int argc, char **argv) {
  try {
    std::string dir = "pdb-v2", scr;
    bool dual = false, check = false;
    int depth = 20;
    double seconds = 60;
    uint64_t cap = 10000000;
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      auto val = [&]() {
        if (++i >= argc)
          throw std::runtime_error("Missing option value");
        return std::string(argv[i]);
      };
      if (a == "--signature") {
        std::cout << signature() << '\n';
        return 0;
      } else if (a == "--pdb-dir")
        dir = val();
      else if (a == "--scramble")
        scr = val();
      else if (a == "--dual")
        dual = true;
      else if (a == "--check-pdb")
        check = true;
      else if (a == "--max-depth")
        depth = std::stoi(val());
      else if (a == "--seconds")
        seconds = std::stod(val());
      else if (a == "--nodes")
        cap = std::stoull(val());
      else
        throw std::runtime_error("Unknown option: " + a);
    }
    if (depth < 0 || depth > 100 || !std::isfinite(seconds) || seconds <= 0 ||
        !cap)
      throw std::runtime_error("Invalid budgets");
    Search q(dir, dual, cap, seconds);
    if (check) {
      for (int a = 0; a < 18; a++) {
        auto ids = coordinates(move(solved(), a));
        std::cout << name(a) << " cc=" << q.cc.get(ids.first)
                  << " e6=" << q.e.get(ids.second) << "\n";
      }
      std::cout
          << "STATUS: pdb_verified\nAll 18 moves: both PDB lookups == 1\n";
      return 0;
    }
    auto actions = parse(scr);
    State s = solved();
    for (int a : actions)
      s = move(s, a);
    q.start = Clock::now();
    bool found = false;
    for (int b = q.h(s); b <= depth && !q.stopped; b++) {
      std::cout << "BOUND: " << b << std::endl;
      if (q.dfs(s, 0, b, -1)) {
        found = true;
        break;
      }
    }
    if (found && !replay(actions, q.path))
      throw std::runtime_error("Independent sticker replay FAILED");
    double dt = std::chrono::duration<double>(Clock::now() - q.start).count();
    std::string status = found ? "solved" : q.stopped ? "timeout" : "unsolved";
    std::cout << "STATUS: " << status << "\n";
    if (found)
      std::cout << "OPTIMAL: true; INDEPENDENT_REPLAY: passed\n";
    std::cout << std::setprecision(17) << "RESULT_JSON: {\"status\":\""
              << status << "\",\"reason\":\""
              << (found       ? "goal"
                  : q.stopped ? q.stopReason
                              : "depth_bound_exhausted")
              << "\",\"optimal\":" << (found ? "true" : "false")
              << ",\"dual\":" << (dual ? "true" : "false")
              << ",\"nodes\":" << q.nodes << ",\"elapsed_seconds\":" << dt
              << ",\"moves\":[";
    for (size_t i = 0; found && i < q.path.size(); i++)
      std::cout << (i ? "," : "") << '"' << name(q.path[i]) << '"';
    std::cout << "]}" << std::endl;
    return found ? 0 : 2;
  } catch (const std::exception &e) {
    std::cerr << "STATUS: error\n" << e.what() << std::endl;
    return 1;
  }
}
