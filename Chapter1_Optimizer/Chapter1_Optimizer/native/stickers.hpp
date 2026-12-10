#pragma once
// Independent geometry: no cubie transition tables, ranking, or PDBs.
#include <array>
#include <stdexcept>
#include <string>
#include <vector>
using Vec = std::array<int, 3>;
inline int dot(Vec a, Vec b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline Vec cross(Vec a, Vec b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
inline Vec axis(char f) {
  switch (f) {
  case 'U':
    return {0, 1, 0};
  case 'D':
    return {0, -1, 0};
  case 'L':
    return {-1, 0, 0};
  case 'R':
    return {1, 0, 0};
  case 'F':
    return {0, 0, 1};
  case 'B':
    return {0, 0, -1};
  }
  throw std::runtime_error("face");
}
inline Vec rot(Vec v, Vec a) {
  auto c = cross(a, v);
  int d = dot(a, v);
  for (int i = 0; i < 3; i++)
    c[i] += a[i] * d;
  return c;
}
struct Sticker {
  Vec p, n, up;
  bool operator==(const Sticker &b) const {
    return p == b.p && n == b.n && up == b.up;
  }
};
inline std::vector<Sticker> stickerGoal() {
  std::vector<Sticker> s;
  for (char f : std::string("UDLRFB")) {
    auto n = axis(f);
    for (int x = -1; x <= 1; x++)
      for (int y = -1; y <= 1; y++)
        for (int z = -1; z <= 1; z++) {
          Vec p{x, y, z};
          if (dot(p, n) == 1)
            s.push_back(
                {p, n,
                 f == 'U' && x == 0 && z == 0 ? Vec{0, 0, -1} : Vec{0, 0, 0}});
        }
  }
  return s;
}
inline void turn(std::vector<Sticker> &s, int a) {
  auto ax = axis("UDLRFB"[a / 3]);
  for (auto &v : s)
    if (dot(v.p, ax) == 1)
      for (int k = 0; k < a % 3 + 1; k++) {
        v.p = rot(v.p, ax);
        v.n = rot(v.n, ax);
        v.up = rot(v.up, ax);
      }
}
inline bool replay(const std::vector<int> &scramble,
                   const std::vector<int> &solution) {
  auto s = stickerGoal();
  for (int a : scramble)
    turn(s, a);
  for (int a : solution)
    turn(s, a);
  return s == stickerGoal();
}
