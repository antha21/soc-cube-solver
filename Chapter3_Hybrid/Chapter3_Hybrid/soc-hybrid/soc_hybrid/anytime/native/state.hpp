#pragma once
#include "indexing.cuh"
#include <algorithm>
#include <array>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using State = std::array<uint8_t, 41>;
inline State solved() {
  State s{};
  for (int i = 0; i < 8; i++)
    s[i] = i;
  for (int i = 0; i < 12; i++)
    s[16 + i] = i;
  return s;
}
inline State move(const State &s, int a) {
  auto &t = soc::model::MoveTables::get();
  State r{};
  for (int i = 0; i < 8; i++) {
    int j = t.corner[a].perm[i];
    r[i] = s[j];
    r[i + 8] = (s[j + 8] + t.corner[a].twist[i]) % 3;
  }
  for (int i = 0; i < 12; i++) {
    int j = t.edge[a].perm[i];
    r[i + 16] = s[j + 16];
    r[i + 28] = (s[j + 28] + t.edge[a].flip[i]) % 2;
  }
  r[40] = (s[40] + t.centerDelta[a]) % 4;
  return r;
}
inline State invert(const State &s) {
  State r{};
  for (int i = 0; i < 8; i++) {
    int j = s[i];
    r[j] = i;
    r[j + 8] = (3 - s[i + 8]) % 3;
  }
  for (int i = 0; i < 12; i++) {
    int j = s[i + 16];
    r[j + 16] = i;
    r[j + 28] = s[i + 28];
  }
  r[40] = (4 - s[40]) % 4;
  return r;
}
inline std::pair<uint32_t, uint32_t> coordinates(const State &s) {
  soc::model::CornerMove c{};
  std::copy_n(s.data(), 8, c.perm);
  std::copy_n(s.data() + 8, 8, c.twist);
  uint8_t p[6]{}, f[6]{};
  for (int i = 0; i < 12; i++)
    if (s[i + 16] < 6) {
      p[s[i + 16]] = i;
      f[s[i + 16]] = s[i + 28];
    }
  return {soc::indexing::packCornerCenter(c, s[40]),
          soc::indexing::packEdge(p, f)};
}
inline std::string name(int a) {
  return std::string(1, "UDLRFB"[a / 3]) + (a % 3 == 1   ? "2"
                                            : a % 3 == 2 ? "'"
                                                         : "");
}
inline std::vector<int> parse(const std::string &s) {
  std::istringstream in(s);
  std::string t;
  std::vector<int> a;
  while (in >> t) {
    int m = 0;
    while (m < 18 && name(m) != t)
      m++;
    if (m == 18)
      throw std::runtime_error("Invalid move: " + t);
    a.push_back(m);
  }
  return a;
}
inline std::string signature() {
  std::string out;
  const char *h = "0123456789abcdef";
  for (int a = 0; a < 18; a++)
    for (auto b : move(solved(), a)) {
      out += h[b >> 4];
      out += h[b & 15];
    }
  return out;
}
