#include "boundary_filter.hpp"
struct V3Tables{
    BoundaryFilter filter;
    bool filter_enabled=true, epoch_keys=false;
    unsigned epoch=0;
    std::vector<BallKey> tt;
    V3Tables(int r,const char* path,size_t entries):filter(r+1,path),tt(entries){}
};
API void* open_v3(int r,const char* filter,unsigned mb){
    try{if(mb>2048)throw std::invalid_argument("TT size");
        return new V3Tables(r,filter,size_t(mb)*65536);}
    catch(const std::exception& e){error=e.what();return nullptr;}
}
API void close_v3(void* p){delete static_cast<V3Tables*>(p);}
API int batch_suffix(void* ballptr,const uint8_t* src,size_t count,int8_t* ds,uint8_t* suffixes){
    try{auto& ball=*static_cast<GoalBall*>(ballptr);
        for(size_t i=0;i<count;++i){State s;std::copy_n(src+41*i,41,s.begin());
            int d=ball.distance(s);ds[i]=int8_t(d);
            if(d>=0)ball.suffix(s,d,suffixes+7*i);}
        return 0;
    }catch(const std::exception& e){error=e.what();return -1;}
}
struct V3Branch:Branch{uint64_t filter_negative=0,filter_positive=0;};
struct Zobrist{
    uint64_t value[16][256];
    Zobrist(){for(int i=0;i<16;++i)for(int j=0;j<256;++j)value[i][j]=mix64(uint64_t(i*256+j+1));}
    uint64_t operator()(BallKey k,int prev)const{
        uint64_t h=uint64_t(prev+2)*0x9e3779b97f4a7c15ULL;
        for(int i=0;i<8;++i){h^=value[i][k.corners&255]^value[8+i][k.edges&255];k.corners>>=8;k.edges>>=8;}
        return h;
    }
};
struct V3DFS{
    const DB& db;const GoalBall& ball;const BoundaryFilter& filter;Clock::time_point deadline;
    int bound;const std::atomic<bool>& found;bool replay;uint64_t limit;V3Branch& row;
    BallKey* tt;size_t slots;bool filter_enabled;uint64_t epoch;
    int visit(const State& s,int g,int previous){
        if(row.nodes>=limit||(!replay&&found.load(std::memory_order_relaxed))||Clock::now()>=deadline)return 2;
        ++row.nodes;int rem=bound-g;
        row.trace=(row.trace ^ (uint64_t(g+1)*32+previous+1))*1099511628211ULL;
        if(rem<=ball.radius){
            ++row.ball_tests;int d=ball.distance(s);
            if(d<0||d>rem){++row.ball_cut;return 0;}
            ball.suffix(s,d,row.path+g);row.length=g+d;return 1;
        }
        auto key=ball_key(s);
        if(filter_enabled && rem==ball.radius+1){
            if(!filter.possible(key)){++row.filter_negative;return 0;}
            ++row.filter_positive;
        }
        if(s==solved()){row.length=g;return 1;}
        int h[4];db.bounds(s,h);
        if(*std::max_element(h,h+4)>rem){++row.pdb_cut;return 0;}
        BallKey* slot=nullptr;
        // Per-task disjoint shards and exact equality make races and hash aliases harmless.
        uint64_t context=key.corners|(uint64_t(previous+1)<<44)|(epoch<<48);
        if(slots && rem>ball.radius+1){
            static const Zobrist zobrist;
            slot=&tt[zobrist(key,previous)%slots];
            constexpr uint64_t mask=(1ULL<<56)-1;
            if((slot->corners&mask)==context && slot->edges==key.edges && int(slot->corners>>56)>rem){
                ++row.tt_cut;return 0;}
        }
        ++row.expanded;
        for(int a=0;a<18;++a){int f=a/3;
            if(f==previous||(previous>=0&&f/2==previous/2&&f>previous)){++row.canonical_cut;continue;}
            row.path[g]=uint8_t(a);int status=visit(move(s,a),g+1,f);
            if(status)return status;}
        if(slot)*slot={context|(uint64_t(rem+1)<<56),key.edges};
        return 0;
    }
};
// Only live canonical jobs need a shard. Keep the V3 layout for historical replay.
static const std::array<int,270>& dense_prefix_shards() {
    static const auto ids=[] {
        std::array<int,270> out{};
        int next=0;
        for(int i=0;i<270;++i){
            int a=i/15,b=i%15;
            if(b/3>=a/3)b+=3;
            if(!(a/6==b/6 && b/3>a/3))out[i]=next++;
        }
        return out;
    }();
    return ids;
}
API int contour_v3(void* dbp,void* bp,void* vp,const uint8_t* raw,int bound,double seconds,int threads,
                   const uint64_t* caps,V3Branch* rows,int* used){
    try{
        if(!dbp||!bp||!vp||bound<0||bound>64||!std::isfinite(seconds)||seconds<0||threads<1||threads>18)
            throw std::invalid_argument("contour v3 arguments");
        auto& ball=*static_cast<GoalBall*>(bp);auto& db=*static_cast<DB*>(dbp);auto& v=*static_cast<V3Tables*>(vp);
        State root;std::copy_n(raw,41,root.begin());
        bool single=bound<=ball.radius+1 || ball.distance(root)>=0;
        if(!single && ball.radius==0)for(int a=0;a<18;++a)if(move(root,a)==solved())single=true;
        int jobs=single?1:270;
        auto deadline=Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
        if(v.epoch_keys && ++v.epoch==256){std::fill(v.tt.begin(),v.tt.end(),BallKey{});v.epoch=1;}
        std::atomic<bool> found{false},failed{false};
        #pragma omp parallel num_threads(threads)
        {
            #pragma omp single
            *used=omp_get_num_threads();
            #pragma omp for schedule(dynamic,1)
            for(int i=0;i<jobs;++i){try{
                auto& row=rows[i];row=V3Branch{};
                int a=i/15,b=i%15;if(b/3>=a/3)b+=3;
                if(!single && a/6==b/6 && b/3>a/3){row.status=0;++row.canonical_cut;continue;}
                size_t slots=single?0:v.tt.size()/(v.epoch_keys?243:270);
                int shard=v.epoch_keys?dense_prefix_shards()[i]:i;
                auto* start=slots?v.tt.data()+slots*shard:nullptr;
                if(slots && !v.epoch_keys)std::fill_n(start,slots,BallKey{});
                V3DFS dfs{db,ball,v.filter,deadline,bound,found,caps!=nullptr,caps?caps[i]:UINT64_MAX,row,start,slots,v.filter_enabled,v.epoch};
                if(single)row.status=dfs.visit(root,0,-1);
                else{row.path[0]=uint8_t(a);row.path[1]=uint8_t(b);row.status=dfs.visit(move(move(root,a),b),2,b/3);}
                if(row.status==1)found.store(true,std::memory_order_relaxed);
            }catch(...){failed.store(true);}}
        }
        if(failed)throw std::runtime_error("v3 search failed");return jobs;
    }catch(const std::exception& e){error=e.what();return -1;}
}
#include "phase_upper.inc"
