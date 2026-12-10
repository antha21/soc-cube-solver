// indexing.cuh
#pragma once

#include "common.hpp"
#include "cube_model.hpp"
#include "lehmer.hpp"

namespace soc::indexing {

// 1. State Structures
struct CornerCenterState {
    uint32_t id;
};

struct EdgeState {
    uint32_t id;
};

// 2. Pack/Unpack Logic
HD uint32_t packCornerCenter(const model::CornerMove& corners, uint8_t centerOrient) {
    uint32_t permRank = lehmer::rankPermutation<8>(corners.perm);
    uint32_t twistRank = lehmer::rankOrientationConstrained<7, 3>(corners.twist);
    
    return (permRank * static_cast<uint32_t>(kCornerTwistCount) + twistRank) 
            * static_cast<uint32_t>(kCenterOrientCount) + centerOrient;
}

HD void unpackCornerCenter(uint32_t id, model::CornerMove& corners, uint8_t& centerOrient) {
    centerOrient = static_cast<uint8_t>(id % kCenterOrientCount);
    id /= static_cast<uint32_t>(kCenterOrientCount);
    
    uint32_t twistRank = id % static_cast<uint32_t>(kCornerTwistCount);
    uint32_t permRank = id / static_cast<uint32_t>(kCornerTwistCount);
    
    lehmer::unrankOrientationConstrained<7, 3>(twistRank, corners.twist);
    lehmer::unrankPermutation<8>(permRank, corners.perm);
}

// Maps a 6-edge partial permutation into a dense ID
template <int K = 6>
HD uint32_t packEdge(const uint8_t (&perm)[K], const uint8_t (&flip)[K]) {
    uint32_t arrRank = lehmer::rankArrangement<12, K>(perm);
    uint32_t flipRank = lehmer::rankOrientationFree<K, 2>(flip);
    
    uint32_t flipCount = static_cast<uint32_t>(ipow(2, K));
    return arrRank * flipCount + flipRank;
}

template <int K = 6>
HD void unpackEdge(uint32_t id, uint8_t (&perm)[K], uint8_t (&flip)[K]) {
    uint32_t flipCount = static_cast<uint32_t>(ipow(2, K));
    uint32_t flipRank = id % flipCount;
    uint32_t arrRank = id / flipCount;
    
    lehmer::unrankOrientationFree<K, 2>(flipRank, flip);
    lehmer::unrankArrangement<12, K>(arrRank, perm);
}

// 3. Neighbor Generation
HD uint32_t getNextCornerCenter(uint32_t currentState, uint8_t moveIdx, const model::MoveTables& tables) {
    model::CornerMove currentCorners;
    uint8_t currentCenter;
    unpackCornerCenter(currentState, currentCorners, currentCenter);
    
    model::CornerMove nextCorners = model::detail::composeCorner(tables.corner[moveIdx], currentCorners);
    uint8_t nextCenter = (currentCenter + tables.centerDelta[moveIdx]) % 4;
    
    return packCornerCenter(nextCorners, nextCenter);
}

HD uint32_t getNextEdge(uint32_t currentState, uint8_t moveIdx, const model::MoveTables& tables) {
    uint8_t currentPerm[6], currentFlip[6];
    unpackEdge<6>(currentState, currentPerm, currentFlip);
    
    uint8_t nextPerm[6], nextFlip[6];
    for (int k = 0; k < 6; ++k) {
        uint8_t currentSlot = currentPerm[k];
        uint8_t destSlot = 0;
        for (int d = 0; d < 12; ++d) {
            if (tables.edge[moveIdx].perm[d] == currentSlot) {
                destSlot = static_cast<uint8_t>(d);
                break;
            }
        }
        nextPerm[k] = destSlot;
        nextFlip[k] = (currentFlip[k] + tables.edge[moveIdx].flip[destSlot]) % 2;
    }
    return packEdge<6>(nextPerm, nextFlip);
}

} // namespace soc::indexing