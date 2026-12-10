#pragma once
#include "indexing.cuh"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace hybrid {
using State = std::array<uint8_t, 41>; // cp[8], ct[8], ep[12], ef[12], center
struct Hash {
    size_t operator()(const State &s) const noexcept {
        size_t h = 1469598103934665603ULL;
        for (auto b : s)
            h = (h ^ b) * 1099511628211ULL;
        return h;
    }
};
inline State solved() {
    State s{};
    for (int i = 0; i < 8; ++i)
        s[i] = i;
    for (int i = 0; i < 12; ++i)
        s[16 + i] = i;
    return s;
}
inline void validate(const State &s) {
    auto perm = [&](int start, int n) {
        unsigned seen = 0;
        int parity = 0;
        for (int i = 0; i < n; ++i) {
            auto x = s[start + i];
            if (x >= n || (seen & (1u << x)))
                throw std::invalid_argument("Invalid permutation");
            seen |= 1u << x;
            for (int j = 0; j < i; ++j)
                parity ^= (s[start + j] > x);
        }
        return parity;
    };
    if (perm(0, 8) != perm(16, 12))
        throw std::invalid_argument("Permutation parity mismatch");
    int ct = 0, ef = 0;
    for (int i = 0; i < 8; ++i) {
        if (s[8 + i] > 2)
            throw std::invalid_argument("Invalid twist");
        ct += s[8 + i];
    }
    for (int i = 0; i < 12; ++i) {
        if (s[28 + i] > 1)
            throw std::invalid_argument("Invalid flip");
        ef += s[28 + i];
    }
    if (ct % 3 || ef % 2 || s[40] > 3)
        throw std::invalid_argument("Invalid orientation invariant");
}
inline State move(const State &s, int a) {
    const auto &t = soc::model::MoveTables::get();
    State r{};
    for (int i = 0; i < 8; ++i) {
        int j = t.corner[a].perm[i];
        r[i] = s[j];
        r[8 + i] = (s[8 + j] + t.corner[a].twist[i]) % 3;
    }
    for (int i = 0; i < 12; ++i) {
        int j = t.edge[a].perm[i];
        r[16 + i] = s[16 + j];
        r[28 + i] = (s[28 + j] + t.edge[a].flip[i]) % 2;
    }
    r[40] = (s[40] + t.centerDelta[a]) % 4;
    return r;
}
inline int inverse(int a) { return 3 * (a / 3) + 2 - a % 3; }
inline std::pair<uint32_t, uint32_t> coordinates(const State &s) {
    soc::model::CornerMove c{};
    std::copy_n(s.data(), 8, c.perm);
    std::copy_n(s.data() + 8, 8, c.twist);
    uint8_t pos[6]{}, flip[6]{};
    for (int slot = 0; slot < 12; ++slot)
        if (s[16 + slot] < 6) {
            int piece = s[16 + slot];
            pos[piece] = slot;
            flip[piece] = s[28 + slot];
        }
    return {soc::indexing::packCornerCenter(c, s[40]), soc::indexing::packEdge<6>(pos, flip)};
}
struct PDB {
    std::vector<uint8_t> data;
    PDB() = default;
    PDB(const std::string &path, size_t states) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in)
            throw std::runtime_error("Cannot open PDB: " + path);
        auto size = in.tellg();
        if (size != static_cast<std::streamoff>(states / 2) &&
            size != static_cast<std::streamoff>(states / 2 + 1))
            throw std::runtime_error("PDB size mismatch");
        data.resize(static_cast<size_t>(size));
        in.seekg(0);
        if (!in.read(reinterpret_cast<char *>(data.data()), size))
            throw std::runtime_error("Truncated PDB");
        if ((data[0] & 15) != 0)
            throw std::runtime_error("PDB root is not zero");
    }
    int get(uint32_t id) const {
        if (data.empty())
            return 0;
        int v = (data[id >> 1] >> ((id & 1) * 4)) & 15;
        return v == 15 ? 0 : v;
    }
};
struct Entry {
    uint8_t distance, action;
};
struct SearchResult {
    std::string status;
    std::vector<int> moves;
    uint64_t nodes = 0;
    int completed_bound = -1;
};
class Core {
    PDB cc_, edge_;
    std::unordered_map<State, Entry, Hash> exact_;

  public:
    const int radius;
    Core(int radius_ = 4, size_t cap = 1000000, const std::string &cc = "",
         const std::string &edge = "")
        : radius(radius_) {
        if (radius < 0 || radius > 8 || cap == 0)
            throw std::invalid_argument("radius must be 0..8 and cap positive");
        if (cc.empty() != edge.empty())
            throw std::invalid_argument("Both PDB paths are required");
        if (!cc.empty()) {
            cc_ = PDB(cc, soc::kCornerCenterSpaceSize);
            edge_ = PDB(edge, soc::kEdgeSpaceSize);
        }
        exact_.emplace(solved(), Entry{0, 255});
        std::vector<State> layer{solved()};
        for (int d = 0; d < radius; ++d) {
            std::vector<State> next;
            for (const auto &s : layer)
                for (int a = 0; a < 18; ++a) {
                    State t = move(s, a);
                    if (exact_.find(t) != exact_.end())
                        continue;
                    if (exact_.size() >= cap)
                        throw std::runtime_error(
                            "Exact-cache cap exceeded; lower radius or raise cap");
                    exact_.emplace(
                        t, Entry{static_cast<uint8_t>(d + 1), static_cast<uint8_t>(inverse(a))});
                    next.push_back(t);
                }
            layer = std::move(next);
        }
    }
    size_t exact_size() const { return exact_.size(); }
    int exact_distance(const State &s) const {
        auto it = exact_.find(s);
        return it == exact_.end() ? -1 : it->second.distance;
    }
    int lower_bound(const State &s) const {
        int d = exact_distance(s);
        if (d >= 0)
            return d;
        auto [cc, e] = coordinates(s);
        return std::max({radius + 1, cc_.get(cc), edge_.get(e)});
    }
    std::vector<int> suffix(State s) const {
        auto it = exact_.find(s);
        if (it == exact_.end())
            throw std::invalid_argument("State outside exact cache");
        std::vector<int> path;
        while (it->second.distance) {
            int a = it->second.action;
            path.push_back(a);
            s = move(s, a);
            it = exact_.find(s);
            if (it == exact_.end())
                throw std::logic_error("Broken exact cache");
        }
        return path;
    }
    SearchResult ida(const State &start, int max_depth, uint64_t max_nodes, double seconds) const {
        validate(start);
        if (max_depth < 0 || max_depth > 100 || max_nodes == 0 || !(seconds > 0) ||
            !std::isfinite(seconds))
            throw std::invalid_argument("Invalid IDA budget");
        SearchResult out;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
        bool stopped = false;
        std::vector<int> path;
        auto dfs = [&](auto &&self, const State &s, int remaining, int last) -> bool {
            if (out.nodes >= max_nodes || std::chrono::steady_clock::now() >= deadline) {
                stopped = true;
                return false;
            }
            ++out.nodes;
            if (lower_bound(s) > remaining)
                return false;
            int d = exact_distance(s);
            if (d >= 0) {
                auto tail = suffix(s);
                path.insert(path.end(), tail.begin(), tail.end());
                return true;
            }
            for (int a = 0; a < 18; ++a) {
                if (a / 3 == last)
                    continue;
                path.push_back(a);
                if (self(self, move(s, a), remaining - 1, a / 3))
                    return true;
                path.pop_back();
                if (stopped)
                    return false;
            }
            return false;
        };
        int first = lower_bound(start);
        out.completed_bound = first - 1;
        for (int bound = first; bound <= max_depth; ++bound) {
            if (dfs(dfs, start, bound, -1)) {
                out.status = "solved";
                out.moves = path;
                return out;
            }
            if (stopped) {
                out.status = "budget_exhausted";
                return out;
            }
            out.completed_bound = bound;
        }
        out.status = "depth_exhausted";
        return out;
    }
};
} // namespace hybrid
