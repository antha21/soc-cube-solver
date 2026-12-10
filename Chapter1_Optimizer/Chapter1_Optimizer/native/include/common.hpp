// common.hpp
//
// Shared primitives for the SOC-cube solver. This header is included by
// both plain C++ translation units (compiled with g++/clang) and CUDA
// translation units (compiled with nvcc), so it must not use anything
// that isn't valid in both worlds.
#pragma once

#include <cstdint>
#include <cstddef>

// ---------------------------------------------------------------------
// HD: marks a function callable from host and device code. Under nvcc,
// __CUDACC__ is defined and we tag functions __host__ __device__ so the
// exact same ranking/unranking/indexing code runs unmodified inside GPU
// kernels and inside the CPU IDA* search. Under a plain host compiler,
// HD compiles away to nothing.
// ---------------------------------------------------------------------
#if defined(__CUDACC__)
  #define HD __host__ __device__ __forceinline__
#else
  #define HD inline
#endif

namespace soc {

// Factorials 0! .. 12! - large enough for the 12-edge / 8-corner spaces
// we ever rank.
constexpr uint64_t kFactorial[13] = {
    1ULL, 1ULL, 2ULL, 6ULL, 24ULL, 120ULL, 720ULL, 5040ULL,
    40320ULL, 362880ULL, 3628800ULL, 39916800ULL, 479001600ULL
};

// nPr(n, r) = n! / (n - r)! , i.e. the number of ordered r-arrangements
// drawn from n items. Used to size/rank the partial-permutation (edge
// subset) coordinate. Valid for 0 <= r <= n <= 12.
HD constexpr uint64_t nPr(int n, int r) {
    uint64_t result = 1;
    for (int i = 0; i < r; ++i) result *= static_cast<uint64_t>(n - i);
    return result;
}

// Small integer power, used for the base-3 (corner twist) and base-2
// (edge flip) mixed-radix orientation coordinates.
HD constexpr uint64_t ipow(uint64_t base, int exp) {
    uint64_t result = 1;
    for (int i = 0; i < exp; ++i) result *= base;
    return result;
}

// ---------------------------------------------------------------------
// The 18 face-turn generators. Encoded as face*3 + amount, amount in
// {0=quarter CW, 1=half turn, 2=quarter CCW ("prime")}. This linear
// encoding is what every move-indexed table (transition tables, the
// center-orientation delta table, the symmetry/move-conjugation table)
// uses as its column index.
// ---------------------------------------------------------------------
enum class Face : uint8_t { U = 0, D = 1, L = 2, R = 3, F = 4, B = 5 };
constexpr int kNumFaces = 6;
constexpr int kNumMoves = 18;

HD constexpr uint8_t moveOf(Face f, int amount /*0,1,2*/) {
    return static_cast<uint8_t>(static_cast<uint8_t>(f) * 3 + amount);
}
HD constexpr Face faceOfMove(uint8_t mv) { return static_cast<Face>(mv / 3); }
HD constexpr int   amountOfMove(uint8_t mv) { return mv % 3; }

// Space sizes (see README.md "State Model" for derivations):
//   corner permutation (8!)            *  corner twist (3^7, 8th is
//   dependent)                          *  marked-center orientation (Z4)
constexpr uint64_t kCornerPermCount   = kFactorial[8];              // 40,320
constexpr uint64_t kCornerTwistCount  = 2187ULL;                    // 3^7
constexpr uint64_t kCenterOrientCount = 4ULL;                       // Z4
constexpr uint64_t kCornerSpaceSize   = kCornerPermCount * kCornerTwistCount;      // 88,179,840
constexpr uint64_t kCornerCenterSpaceSize = kCornerSpaceSize * kCenterOrientCount; // 352,719,360

// 6-of-12 edge coordinate: an ordered arrangement of 6 distinct edges
// into 12 slots (nPr(12,6)=665,280) times 2^6 independent orientation
// bits (the parity constraint on edge flips is a *global* 12-edge
// constraint; a 6-edge subset alone is unconstrained).
constexpr uint64_t kEdgeArrangementCount = 665280ULL;               // P(12,6)
constexpr uint64_t kEdgeOrientCount      = 64ULL;                   // 2^6
constexpr uint64_t kEdgeSpaceSize        = kEdgeArrangementCount * kEdgeOrientCount; // 42,577,920

static_assert(kCornerCenterSpaceSize == 352719360ULL, "corner+center space size mismatch");
static_assert(kEdgeSpaceSize == 42577920ULL, "edge space size mismatch");

} // namespace soc