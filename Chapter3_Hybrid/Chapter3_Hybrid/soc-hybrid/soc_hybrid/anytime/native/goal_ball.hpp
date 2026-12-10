#pragma once
#include "state.hpp"
#include <fstream>
#include <cstdint>
#include <iostream>
#include <limits>

// A pair of exact, injective slot encodings. Hashing only selects a bucket.
// The high byte of corners stores (distance + 1); a zero bucket is empty.
struct BallKey { uint64_t corners, edges; };
static_assert(sizeof(BallKey)==16, "goal ball format requires two 64-bit words");
inline BallKey ball_key(const State& s) {
    uint64_t c=s[40], e=0;
    for (int i=0;i<8;++i) c=(c<<5) | (3*s[i]+s[8+i]);
    for (int i=0;i<12;++i) e=(e<<5) | (2*s[16+i]+s[28+i]);
    return {c,e};
}
class GoalBall {
    static constexpr uint64_t mask=(uint64_t(1)<<56)-1;
    std::vector<BallKey> slots;
    size_t bucket(BallKey k) const {
        uint64_t h=k.edges ^ (k.corners*0x9e3779b97f4a7c15ULL);
        h=(h^(h>>30))*0xbf58476d1ce4e5b9ULL;
        h=(h^(h>>27))*0x94d049bb133111ebULL;
        return (h^(h>>31)) & (slots.size()-1);
    }
    size_t locate(BallKey k) const {
        size_t i=bucket(k);
        while (slots[i].corners && ((slots[i].corners & mask)!=k.corners || slots[i].edges!=k.edges))
            i=(i+1)&(slots.size()-1);
        return i;
    }
    bool insert(const State& s,int d) {
        auto k=ball_key(s);auto& slot=slots[locate(k)];
        if (slot.corners) return false;
        k.corners |= uint64_t(d+1)<<56;slot=k;return true;
    }
public:
    const int radius;
    explicit GoalBall(int r):radius(r) {
        static constexpr int bits[]={1,5,9,13,17,20,24,27};
        if(r<0 || r>7) throw std::invalid_argument("goal ball radius 0..7");
        uint16_t endian=1;
        if(*reinterpret_cast<uint8_t*>(&endian)!=1) throw std::runtime_error("little-endian format");
        slots.resize(size_t(1)<<bits[r]);
    }
    int distance(const State& s) const {
        return int(slots[locate(ball_key(s))].corners>>56)-1;
    }
    void build(const char* path) {
        std::vector<State> layer{solved()};insert(layer.front(),0);
        std::cout<<"0 1\n";
        for(int d=1;d<=radius;++d) {
            size_t count=0;std::vector<State> next;
            if(d<radius) next.reserve(layer.size()*15);
            for(const auto& s:layer) for(int a=0;a<18;++a) {
                State child=move(s,a);
                if(insert(child,d)){++count;if(d<radius)next.push_back(child);}
            }
            std::cout<<d<<" "<<count<<std::endl;layer.swap(next);
        }
        std::ofstream out(path,std::ios::binary|std::ios::trunc);
        const char* data=reinterpret_cast<const char*>(slots.data());
        const size_t bytes=slots.size()*sizeof(BallKey),chunk=size_t(1)<<26;
        for(size_t offset=0;offset<bytes;offset+=chunk)
            out.write(data+offset,std::streamsize(std::min(chunk,bytes-offset)));
        out.close();if(!out)throw std::runtime_error("goal ball write failed");
    }
    void load(const char* path) {
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        auto n=std::streamsize(slots.size()*sizeof(BallKey));
        if(!f || f.tellg()!=n) throw std::runtime_error("goal ball size");
        f.seekg(0);char* data=reinterpret_cast<char*>(slots.data());
        const size_t bytes=slots.size()*sizeof(BallKey),chunk=size_t(1)<<26;
        for(size_t offset=0;offset<bytes;offset+=chunk)
            if(!f.read(data+offset,std::streamsize(std::min(chunk,bytes-offset))))throw std::runtime_error("goal ball read failed");
        if(distance(solved())!=0)throw std::runtime_error("goal ball root");
    }
    void audit() const {
        std::vector<bool> supported(slots.size(),false);
        std::array<uint64_t,8> counts{};
        for(size_t i=0;i<slots.size();++i){
            const BallKey& k=slots[i];
            if(!k.corners)continue;
            int d=int(k.corners>>56)-1;
            if(d<0 || d>radius)throw std::runtime_error("distance out of range");
            ++counts[d];
            if(d==radius && d!=0)continue;
            State s{};uint64_t c=k.corners&mask,e=k.edges;
            for(int j=7;j>=0;--j){s[j]=(c&31)/3;s[8+j]=(c&31)%3;c>>=5;}
            for(int j=11;j>=0;--j){s[16+j]=(e&31)/2;s[28+j]=e&1;e>>=5;}
            s[40]=uint8_t(c);
            if(d==0){if(s!=solved())throw std::runtime_error("extra root");supported[i]=true;}
            if(d==radius)continue;
            for(int a=0;a<18;++a){
                auto slot=locate(ball_key(move(s,a)));int nd=int(slots[slot].corners>>56)-1;
                if(nd<0 || nd>d+1 || nd<d-1)throw std::runtime_error("BFS closure failed");
                if(nd==d+1)supported[slot]=true;
            }
        }
        if(counts[0]!=1)throw std::runtime_error("nonunique root");
        for(size_t i=0;i<slots.size();++i)
            if(slots[i].corners && !supported[i])throw std::runtime_error("unsupported distance");
        for(int j=0;j<=radius;++j)std::cout<<j<<" "<<counts[j]<<std::endl;
    }
    void fiber_report() const {
        // Remove only the two U-center bits. Other 40 slots stay identical.
        std::array<std::array<uint64_t,5>,8> profile{};
        std::array<int,4> best{{0,100,100,100}};
        std::array<std::vector<int>,4> words;
        constexpr uint64_t center_bits=uint64_t(3)<<40;
        for(const auto& entry:slots){
            if(!entry.corners)continue;
            uint64_t c=entry.corners&mask;
            int center=int(c>>40);c &= ~center_bits;
            std::array<int,4> d{};
            bool leader=true;
            for(int j=0;j<4;++j){
                auto& slot=slots[locate(BallKey{c|(uint64_t(j)<<40),entry.edges})];
                d[j]=int(slot.corners>>56)-1;
                if(j<center && d[j]>=0){leader=false;break;}
            }
            if(!leader)continue;
            for(int r=0;r<=radius;++r){
                int n=0;for(int x:d)if(x>=0 && x<=r)++n;
                if(n)++profile[r][n];
            }
            for(int x=0;x<4;++x)for(int y=0;y<4;++y){
                int k=(x-y+4)%4;
                if(d[x]<0 || d[y]<0 || d[x]+d[y]>=best[k])continue;
                State s{};uint64_t corners=c,edges=entry.edges;
                for(int i=7;i>=0;--i){s[i]=(corners&31)/3;s[i+8]=(corners&31)%3;corners>>=5;}
                for(int i=11;i>=0;--i){s[i+16]=(edges&31)/2;s[i+28]=edges&1;edges>>=5;}
                uint8_t px[8],py[8];s[40]=uint8_t(x);suffix(s,d[x],px);s[40]=uint8_t(y);suffix(s,d[y],py);
                best[k]=d[x]+d[y];auto& w=words[k];w.clear();
                for(int i=d[y]-1;i>=0;--i)w.push_back(3*(py[i]/3)+2-py[i]%3);
                w.insert(w.end(),px,px+d[x]);
            }
        }
        for(int r=0;r<=radius;++r){
            std::cout<<"fiber "<<r;
            for(int j=1;j<=4;++j)std::cout<<" "<<profile[r][j];
            std::cout<<"\n";
        }
        for(int k=1;k<4;++k){
            std::cout<<"center "<<k<<" "<<(best[k]==100?-1:best[k]);
            for(int a:words[k])std::cout<<" "<<name(a);
            std::cout<<"\n";
        }
    }
    void suffix(State s,int distance_to_goal,uint8_t* out) const {
        for(int d=distance_to_goal;d>0;--d) {
            int a=0;
            for(;a<18;++a){auto n=move(s,a);if(distance(n)==d-1){*out++=uint8_t(a);s=n;break;}}
            if(a==18)throw std::runtime_error("missing descending edge");
        }
        if(s!=solved())throw std::runtime_error("invalid goal ball suffix");
    }
};
