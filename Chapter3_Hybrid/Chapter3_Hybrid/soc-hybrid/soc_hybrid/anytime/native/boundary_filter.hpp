#pragma once
#include "goal_ball.hpp"
#include <memory>
struct BloomIndex { size_t slot; uint64_t bits; };
inline uint64_t mix64(uint64_t z){
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31);
}
inline BloomIndex boundary_index(BallKey key,size_t size){
    uint64_t h=mix64(key.edges ^ (key.corners*0x9e3779b97f4a7c15ULL));
    return {size_t(h)&(size-1),(1ULL<<(h>>58))|(1ULL<<((h>>52)&63))|(1ULL<<((h>>46)&63))};
}
inline size_t filter_words(int radius){
    if(radius<1||radius>8)throw std::invalid_argument("boundary filter radius");
    constexpr int exps[]={0,4,8,12,15,18,21,23,26};return size_t(1)<<exps[radius];
}
struct BoundaryFilter{
    std::vector<uint64_t> words;
    BoundaryFilter(int radius,const char* path):words(filter_words(radius)){
        std::ifstream f(path,std::ios::binary|std::ios::ate);auto n=std::streamsize(words.size()*8);
        if(!f||f.tellg()!=n)throw std::runtime_error("boundary size");
        f.seekg(0);if(!f.read(reinterpret_cast<char*>(words.data()),n))throw std::runtime_error("boundary read");
    }
    bool possible(BallKey key)const{
        auto i=boundary_index(key,words.size());return (words[i.slot]&i.bits)==i.bits;
    }
};
