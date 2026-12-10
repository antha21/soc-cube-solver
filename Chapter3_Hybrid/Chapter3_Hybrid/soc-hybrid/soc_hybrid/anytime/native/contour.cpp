// Native bounded DFS. All distance pruning uses the frozen cubie PDB pair.
// ABI clients validate the inputs; each exported function catches exceptions.
#include "state.hpp"
#include <chrono>
#include <fstream>
#include <memory>
#include <cstring>
#include <numeric>
#include <cmath>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using Clock=std::chrono::steady_clock;
struct Table {
    std::vector<uint8_t> bytes;
    Table(const std::string& path,size_t n):bytes(n){
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        if(!f || size_t(f.tellg())!=n) throw std::runtime_error("PDB size");
        f.seekg(0); if(!f.read((char*)bytes.data(),n))throw std::runtime_error("PDB read");
    }
    int at(uint32_t id) const {return (bytes[id/2]>>(4*(id%2)))&15;}
};
struct DB {
    Table cc,edge;
    DB(const std::string& dir):cc(dir+"/corner_center.pdb",176359680),edge(dir+"/edge.pdb",21288960){}
    void bounds(const State& s,int* out) const {
        auto f=coordinates(s),r=coordinates(invert(s));
        out[0]=cc.at(f.first);out[1]=edge.at(f.second);
        out[2]=cc.at(r.first);out[3]=edge.at(r.second);
    }
};
struct Stats {uint64_t nodes,pdb_cut,tt_cut,canonical_cut,expanded,leaf,trace;};
struct Entry {State state{}; int8_t previous=-2,remaining=-1;};
static thread_local std::string error;
API const char* last_error(){return error.c_str();}
API void* open_tables(const char* dir){
    try{return new DB(dir);}catch(const std::exception& e){error=e.what();return nullptr;}
}
API void close_tables(void* p){delete static_cast<DB*>(p);}
API int root_bounds(void* p,const uint8_t* raw,int* out){
    State s;std::copy_n(raw,41,s.begin());static_cast<DB*>(p)->bounds(s,out);return 0;
}
struct Search {
    DB& db; Clock::time_point deadline; uint64_t budget;
    const uint8_t* orders; unsigned order_rows; std::vector<Entry> tt;
    Stats& stats; uint8_t* path; int length=0;
    int visit(const State& s,int depth,int bound,int previous,unsigned prefix) {
        if(stats.nodes>=budget || Clock::now()>=deadline)return 2;
        ++stats.nodes;
        int b[4];db.bounds(s,b);
        int lower=*std::max_element(b,b+4),remaining=bound-depth;
        // Deterministic visit signature, diagnostic only; never used for pruning.
        uint32_t event=uint32_t((depth+1)*128+(previous+1)*16+lower);
        stats.trace=(stats.trace^event)*1099511628211ULL;
        if(lower>remaining){++stats.pdb_cut;return 0;}
        if(s==solved()){length=depth;return 1;}
        if(!remaining){++stats.leaf;return 0;}
        Entry* slot=nullptr;
        if(!tt.empty()){
            uint64_t hash=uint64_t(previous+2);
            for(uint8_t b:s)hash=(hash^b)*1099511628211ULL;
            slot=&tt[hash%tt.size()];
            if(slot->remaining>=remaining && slot->previous==previous && slot->state==s){
                ++stats.tt_cut;return 0;
            }
        }
        ++stats.expanded;
        for(unsigned i=0;i<18;++i){
            unsigned a=prefix<order_rows?orders[prefix*18+i]:i;
            int face=int(a/3);
            if(face==previous || (previous>=0 && previous/2==face/2 && face>previous)){
                ++stats.canonical_cut;continue;
            }
            path[depth]=uint8_t(a);
            unsigned next=prefix<order_rows?18*prefix+1+a:order_rows;
            int status=visit(move(s,int(a)),depth+1,bound,face,next);
            if(status!=0)return status;
        }
        // Only fully discharged subproblems enter TT. The last face is the
        // full path context for the two canonicalization rules above.
        if(slot)*slot=Entry{s,int8_t(previous),int8_t(remaining)};
        return 0;
    }
};
API int contour(void* db,const uint8_t* raw,int bound,double seconds,uint64_t budget,
                unsigned tt_slots,const uint8_t* orders,unsigned rows,uint8_t* path,
                int* length,Stats* stats){
    try {
        if(!db || bound<0 || bound>64 || !std::isfinite(seconds) || seconds<0 || rows>343)throw std::invalid_argument("arguments");
        for(unsigned r=0;r<rows;++r){
            unsigned mask=0;
            for(unsigned i=0;i<18;++i){unsigned a=orders[r*18+i];if(a>=18)throw std::invalid_argument("action");mask|=1u<<a;}
            if(mask!=262143u)throw std::invalid_argument("incomplete action order");
        }
        auto deadline=Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
        State root;std::copy_n(raw,41,root.begin());*stats={};stats->trace=14695981039346656037ULL;
        Search search{*static_cast<DB*>(db),deadline,budget,orders,rows,std::vector<Entry>(tt_slots),*stats,path};
        int status=search.visit(root,0,bound,-1,0);*length=search.length;return status;
    }catch(const std::exception& e){error=e.what();return -1;}
}

#ifdef SOC_GOAL_BALL
#include "parallel.inc"
#endif
#ifdef SOC_V3
#include "contour_v3.inc"
#ifdef SOC_V4
#include "contour_v4.inc"
#endif
#endif
