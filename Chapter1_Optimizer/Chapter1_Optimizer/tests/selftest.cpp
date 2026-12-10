#include "state.hpp"
#include "stickers.hpp"
#include <iostream>
#include <random>
void require(bool b) {
  if (!b)
    throw std::runtime_error("Self-test failure");
}
Vec pos(std::string s) {
  Vec r{};
  for (char f : s) {
    auto a = axis(f);
    for (int i = 0; i < 3; i++)
      r[i] += a[i];
  }
  return r;
}
void compare(const State &s, const std::vector<Sticker> &st) {
  auto goal = stickerGoal();
  std::vector<std::string> corners = {"URF", "UFL", "ULB", "UBR",
                                      "DFR", "DLF", "DBL", "DRB"},
                           edges = {"UR", "UF", "UL", "UB", "DR", "DF",
                                    "DL", "DB", "FR", "FL", "BL", "BR"};
  for (int type = 0; type < 2; type++) {
    auto &names = type ? edges : corners;
    int pi = type ? 16 : 0, oi = type ? 28 : 8;
    for (size_t slot = 0; slot < names.size(); slot++) {
      auto home = names[s[pi + slot]];
      for (size_t j = 0; j < home.size(); j++) {
        size_t i = 0;
        while (i < goal.size() &&
               !(goal[i].p == pos(home) && goal[i].n == axis(home[j])))
          i++;
        require(i < goal.size());
        require(st[i].p == pos(names[slot]));
        require(st[i].n == axis(names[slot][(j + s[oi + slot]) % home.size()]));
      }
    }
  }
  Vec up{0, 0, -1};
  for (int i = 0; i < s[40]; i++)
    up = rot(up, axis('U'));
  for (size_t i = 0; i < goal.size(); i++)
    if (goal[i].up != Vec{0, 0, 0})
      require(st[i].up == up);
}
int main() {
  try {
    std::mt19937 rng(20261116);
    State s = solved();
    auto st = stickerGoal();
    std::vector<int> path;
    for (int k = 0; k < 2000; k++) {
      int a = k < 18 ? k : rng() % 18;
      auto before = coordinates(s);
      s = move(s, a);
      auto after = coordinates(s);
      auto &tables = soc::model::MoveTables::get();
      require(soc::indexing::getNextCornerCenter(before.first, a, tables) ==
              after.first);
      require(soc::indexing::getNextEdge(before.second, a, tables) ==
              after.second);
      turn(st, a);
      path.push_back(a);
      compare(s, st);
      require(invert(invert(s)) == s);
      auto t = invert(s);
      for (int b : path)
        t = move(t, b);
      require(t == solved());
      auto ids = coordinates(s);
      soc::model::CornerMove c;
      uint8_t w;
      soc::indexing::unpackCornerCenter(ids.first, c, w);
      require(soc::indexing::packCornerCenter(c, w) == ids.first);
      uint8_t p[6], f[6];
      soc::indexing::unpackEdge(ids.second, p, f);
      require(soc::indexing::packEdge(p, f) == ids.second);
    }
    std::vector<int> inverse;
    for (auto i = path.rbegin(); i != path.rend(); ++i)
      inverse.push_back(3 * (*i / 3) + 2 - *i % 3);
    require(replay(path, inverse));
    require(!replay({0}, {}));
    auto center = solved();
    center[40] = 1;
    require(invert(center)[40] == 3);
    std::cout << "PASS: 2000 independent geometry, inverse and coordinate "
                 "cases; full sticker/U-center replay\n";
    return 0;
  } catch (std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
