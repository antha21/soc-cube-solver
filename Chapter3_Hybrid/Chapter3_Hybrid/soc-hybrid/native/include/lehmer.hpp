// include/lehmer.hpp
#pragma once

#include "common.hpp"

#if defined(__CUDACC__)
    #define CUDA_SHARED __device__ __host__
#else
    #define CUDA_SHARED
#endif

namespace soc::lehmer {

template <int N>
HD uint32_t rankPermutation(const uint8_t (&perm)[N]) {
    uint32_t rank = 0;
    for (int i = 0; i < N; ++i) {
        uint32_t smallerToRight = 0;
        for (int j = i + 1; j < N; ++j) {
            smallerToRight += (perm[j] < perm[i]) ? 1u : 0u;
        }
        rank += smallerToRight * static_cast<uint32_t>(nPr(N - 1 - i, N - 1 - i));
    }
    return rank;
}

template <int N>
HD void unrankPermutation(uint32_t rank, uint8_t (&perm)[N]) {
    uint8_t pool[N];
    for (int i = 0; i < N; ++i) pool[i] = static_cast<uint8_t>(i);
    int poolSize = N;
    for (int i = 0; i < N; ++i) {
	uint32_t f = static_cast<uint32_t>(nPr(N - 1 - i, N - 1 - i));
        uint32_t idx = rank / f;
        rank -= idx * f;
        perm[i] = pool[idx];
        for (int k = static_cast<int>(idx); k < poolSize - 1; ++k) pool[k] = pool[k + 1];
        --poolSize;
    }
}

template <int Digits, int Base>
HD uint32_t rankOrientationFree(const uint8_t (&orient)[Digits]) {
    uint32_t rank = 0;
    for (int i = 0; i < Digits; ++i) rank = rank * Base + orient[i];
    return rank;
}

template <int Digits, int Base>
HD void unrankOrientationFree(uint32_t rank, uint8_t (&orient)[Digits]) {
    for (int i = Digits - 1; i >= 0; --i) {
        orient[i] = static_cast<uint8_t>(rank % Base);
        rank /= Base;
    }
}

template <int Digits, int Base>
HD uint32_t rankOrientationConstrained(const uint8_t (&orient)[Digits + 1]) {
    uint32_t rank = 0;
    for (int i = 0; i < Digits; ++i) rank = rank * Base + orient[i];
    return rank;
}

template <int Digits, int Base>
HD void unrankOrientationConstrained(uint32_t rank, uint8_t (&orient)[Digits + 1]) {
    int sum = 0;
    for (int i = Digits - 1; i >= 0; --i) {
        orient[i] = static_cast<uint8_t>(rank % Base);
        sum += orient[i];
        rank /= Base;
    }
    int last = ((Base - (sum % Base)) % Base);
    orient[Digits] = static_cast<uint8_t>(last);
}

template <int N, int K>
HD uint32_t rankArrangement(const uint8_t (&chosen)[K]) {
    bool used[N];
    for (int i = 0; i < N; ++i) used[i] = false;
    uint32_t rank = 0;
    int remaining = N;
    for (int i = 0; i < K; ++i) {
        uint32_t smallerAvailable = 0;
        for (int v = 0; v < chosen[i]; ++v) {
            if (!used[v]) ++smallerAvailable;
        }
        used[chosen[i]] = true;
        uint32_t weight = static_cast<uint32_t>(nPr(remaining - 1, K - 1 - i));
        rank += smallerAvailable * weight;
        --remaining;
    }
    return rank;
}

template <int N, int K>
HD void unrankArrangement(uint32_t rank, uint8_t (&chosen)[K]) {
    bool used[N];
    for (int i = 0; i < N; ++i) used[i] = false;
    int remaining = N;
    for (int i = 0; i < K; ++i) {
        uint32_t weight = static_cast<uint32_t>(nPr(remaining - 1, K - 1 - i));
        uint32_t idx = rank / weight;
        rank -= idx * weight;
        uint32_t seen = 0;
        int v = 0;
        for (; v < N; ++v) {
            if (!used[v]) {
                if (seen == idx) break;
                ++seen;
            }
        }
        chosen[i] = static_cast<uint8_t>(v);
        used[v] = true;
        --remaining;
    }
}

} // namespace soc::lehmer