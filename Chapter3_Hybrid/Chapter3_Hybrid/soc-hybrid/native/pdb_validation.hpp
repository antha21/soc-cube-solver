#pragma once
#include "core.hpp"
#include <array>
#include <random>

namespace hybrid {
struct PDBValidation {
    std::array<uint64_t,16> histogram{};
    uint64_t sampled = 0, checked_edges = 0;
};
// Full coverage scan plus seeded local distance checks. Sampling is not a proof
// of every entry; exhaustive validation can be selected explicitly.
inline PDBValidation inspect_pdb(const std::string& path, bool corners,
                                uint64_t samples, uint64_t seed, bool exhaustive) {
    const uint32_t count = corners ? soc::kCornerCenterSpaceSize : soc::kEdgeSpaceSize;
    PDB pdb(path, count);
    auto raw = [&](uint32_t id) {return (pdb.data[id >> 1] >> (4 * (id & 1))) & 15;};
    PDBValidation result;
    for(uint32_t id=0;id<count;++id)++result.histogram[raw(id)];
    if(result.histogram[0]!=1)throw std::runtime_error("PDB must contain exactly one zero: the root");
    const auto& tables = soc::model::MoveTables::get();
    auto next = [&](uint32_t id, int a) {
        return corners ? soc::indexing::getNextCornerCenter(id,a,tables)
                       : soc::indexing::getNextEdge(id,a,tables);
    };
    auto check = [&](uint32_t id) {
        int d=raw(id);if(d==15)return;
        ++result.sampled;bool descending=(d==0);
        for(int a=0;a<18;++a){int child=raw(next(id,a));++result.checked_edges;
            if(child!=15 && std::abs(d-child)>1)
                throw std::runtime_error("PDB distance inconsistency at coordinate "+std::to_string(id));
            if(child==d-1)descending=true;
        }
        if(!descending)throw std::runtime_error("PDB lacks a descending successor at coordinate "+std::to_string(id));
    };
    // Always exercise the root and one-move states, even in partial databases.
    check(0);for(int a=0;a<18;++a)check(next(0,a));
    if(exhaustive){for(uint32_t id=0;id<count;++id)check(id);}
    else {
        std::mt19937_64 rng(seed);
        for(uint64_t i=0;i<samples;++i)check(static_cast<uint32_t>(rng()%count));
    }
    return result;
}
}
