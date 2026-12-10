// Offline level-synchronous BFS. No host transition table or explicit GPU
// frontier. uint32 distances allow atomic read/write on every access to the
// live wave array.
#include "indexing.cuh"
#include <algorithm>
#include <array>
#include <chrono>
#include <cuda_runtime.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(x)                                                               \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != cudaSuccess)                                                      \
      throw std::runtime_error(cudaGetErrorString(e));                         \
  } while (0)
__constant__ soc::model::MoveTables moves;
__global__ void expand(uint32_t *dist, uint32_t count, uint32_t depth,
                       bool corners, unsigned long long *added) {
  uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= count || atomicAdd(dist + id, 0u) != depth)
    return;
  for (int a = 0; a < 18; ++a) {
    uint32_t next = corners ? soc::indexing::getNextCornerCenter(id, a, moves)
                            : soc::indexing::getNextEdge(id, a, moves);
    if (atomicCAS(dist + next, 0xffffffffu, depth + 1) == 0xffffffffu)
      atomicAdd(added, 1ULL);
  }
}
// RAII guarantees release on CUDA/file exceptions.
template <class T> struct Device {
  T *p = nullptr;
  explicit Device(size_t n) {
    CHECK(cudaMalloc(reinterpret_cast<void **>(&p), n * sizeof(T)));
  }
  ~Device() {
    if (p)
      cudaFree(p);
  }
  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;
};
void generate(bool corners) {
  CHECK(cudaDeviceSynchronize());
  auto started = std::chrono::steady_clock::now();
  cudaEvent_t ev0, ev1;
  CHECK(cudaEventCreate(&ev0));
  CHECK(cudaEventCreate(&ev1));
  CHECK(cudaEventRecord(ev0));
  uint32_t count = corners ? soc::kCornerCenterSpaceSize : soc::kEdgeSpaceSize;
  Device<uint32_t> dist(count);
  Device<unsigned long long> added(1);
  CHECK(cudaMemset(dist.p, 0xff, size_t(count) * 4));
  CHECK(cudaMemset(dist.p, 0, 4));
  unsigned long long total = 1;
  // Distances 0..14 are represented. Unreached 15 is a sentinel, not a
  // distance.
  for (uint32_t depth = 0; depth < 14; ++depth) {
    CHECK(cudaMemset(added.p, 0, sizeof(unsigned long long)));
    expand<<<(count + 255) / 256, 256>>>(dist.p, count, depth, corners,
                                         added.p);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    unsigned long long n = 0;
    CHECK(cudaMemcpy(&n, added.p, sizeof(n), cudaMemcpyDeviceToHost));
    total += n;
    std::cout << (corners ? "corners" : "edges") << " depth " << depth + 1
              << " new " << n << " total " << total << std::endl;
    if (n == 0 || total == count)
      break;
  }
  CHECK(cudaEventRecord(ev1));
  CHECK(cudaEventSynchronize(ev1));
  float gpu_ms = 0;
  CHECK(cudaEventElapsedTime(&gpu_ms, ev0, ev1));
  CHECK(cudaEventDestroy(ev0));
  CHECK(cudaEventDestroy(ev1));
  double bfs_wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();
  if (total != count)
    throw std::runtime_error("Incomplete BFS: refusing to publish PDB");
  std::array<unsigned long long, 16> histogram{};
  // Chunked D2H compression avoids a second full-size host distance allocation.
  std::ofstream out(corners ? "corner_center.pdb" : "edge.pdb",
                    std::ios::binary);
  if (!out)
    throw std::runtime_error("Cannot create output PDB");
  constexpr size_t chunk = 1 << 20;
  std::vector<uint32_t> host(chunk);
  std::vector<uint8_t> packed(chunk / 2);
  for (size_t offset = 0; offset < count; offset += chunk) {
    size_t n = std::min(chunk, size_t(count) - offset);
    CHECK(cudaMemcpy(host.data(), dist.p + offset, n * 4,
                     cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; i += 2) {
      auto nib = [](uint32_t x) { return x == 0xffffffffu ? 15u : x; };
      if (host[i] > 14 || host[i + 1] > 14)
        throw std::runtime_error("Invalid/sentinel distance");
      histogram[host[i]]++;
      histogram[host[i + 1]]++;
      packed[i / 2] = nib(host[i]) | (nib(host[i + 1]) << 4);
    }
    out.write(reinterpret_cast<const char *>(packed.data()), n / 2);
    if (!out)
      throw std::runtime_error("PDB write failed");
  }
  out.close();
  if (!out)
    throw std::runtime_error("PDB close failed");
  if (histogram[0] != 1 || histogram[15] != 0)
    throw std::runtime_error("Invalid zero/sentinel count");
  double wall =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();
  std::ofstream stats(corners ? "corner_center.stats.json" : "edge.stats.json");
  stats << std::setprecision(17) << "{\"states\":" << count
        << ",\"generation_wall_seconds\":" << wall
        << ",\"bfs_wall_seconds\":" << bfs_wall
        << ",\"cuda_event_bfs_seconds\":" << gpu_ms / 1000.0
        << ",\"histogram\":[";
  for (int i = 0; i < 16; i++)
    stats << (i ? "," : "") << histogram[i];
  stats << "]}";
  stats.close();
  if (!stats)
    throw std::runtime_error("Stats write failed");
  std::cout << "Coverage: " << total << "/" << count
            << "; zero entries: 1; unknown/sentinel entries: 0" << std::endl;
}
int main(int argc, char **argv) {
  try {
    const auto &t = soc::model::MoveTables::get();
    if (argc == 2 && std::string(argv[1]) == "--signature") {
      // Frozen env-v2 wire format: each move applied to solved.
      for (int a = 0; a < 18; ++a) {
        uint8_t bytes[41];
        std::copy_n(t.corner[a].perm, 8, bytes);
        std::copy_n(t.corner[a].twist, 8, bytes + 8);
        std::copy_n(t.edge[a].perm, 12, bytes + 16);
        std::copy_n(t.edge[a].flip, 12, bytes + 28);
        bytes[40] = t.centerDelta[a];
        static const char hex[] = "0123456789abcdef";
        for (auto b : bytes)
          std::cout << hex[b >> 4] << hex[b & 15];
      }
      std::cout << std::endl;
      return 0;
    }
    int device = 0;
    CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, device));
    std::ofstream gpu("gpu.json");
    gpu << "{\"name\":\"" << prop.name
        << "\",\"total_global_bytes\":" << prop.totalGlobalMem
        << ",\"compute_major\":" << prop.major
        << ",\"compute_minor\":" << prop.minor << "}";
    gpu.close();
    if (!gpu)
      throw std::runtime_error("GPU metadata write failed");
    CHECK(cudaMemcpyToSymbol(moves, &t, sizeof(t)));
    generate(true);
    generate(false);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
