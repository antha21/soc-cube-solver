// Included by contour.cpp. This ABI keeps the original serial ABI intact.
#include "goal_ball.hpp"
#include <atomic>
#include <omp.h>
struct Branch {
    uint64_t nodes=0,pdb_cut=0,tt_cut=0,canonical_cut=0,expanded=0,ball_tests=0,ball_cut=0;
    uint64_t trace=14695981039346656037ULL;
    int status=3,length=0;
    uint8_t path[65]{};
};
API void* open_ball(int r,const char* filename){
    try{auto b=std::make_unique<GoalBall>(r);b->load(filename);return b.release();}
    catch(const std::exception& e){error=e.what();return nullptr;}
}
API void close_ball(void* p){delete static_cast<GoalBall*>(p);}
struct ParallelDFS {
    const DB& db; const GoalBall& ball; Clock::time_point deadline; int bound;
    std::atomic<uint64_t>& available;std::atomic<int>& incumbent;
    bool replay;uint64_t quota;Branch& row;std::vector<Entry> tt;
    bool take(){
        if(Clock::now()>=deadline || (!replay && incumbent.load(std::memory_order_relaxed)<=bound))return false;
        if(!quota && !replay){
            uint64_t left=available.load(std::memory_order_relaxed);
            while(left){
                uint64_t block=std::min<uint64_t>(left,256);
                if(available.compare_exchange_weak(left,left-block,std::memory_order_relaxed)){quota=block;break;}
            }
        }
        if(!quota)return false;
        --quota;++row.nodes;return true;
    }
    int visit(const State& s,int g,int previous){
        if(!take())return 2;
        const int rem=bound-g;
        row.trace=(row.trace ^ (uint64_t(g+1)*32+previous+1))*1099511628211ULL;
        if(rem<=ball.radius){
            ++row.ball_tests;int dist=ball.distance(s);
            if(dist<0 || dist>rem){++row.ball_cut;return 0;}
            ball.suffix(s,dist,row.path+g);row.length=g+dist;return 1;
        }
        if(s==solved()){row.length=g;return 1;}
        int h[4];db.bounds(s,h);
        if(*std::max_element(h,h+4)>rem){++row.pdb_cut;return 0;}
        Entry* slot=nullptr;
        if(!tt.empty()){
            uint64_t hash=uint64_t(previous+2);
            for(auto b:s)hash=(hash^b)*1099511628211ULL;
            slot=&tt[hash%tt.size()];
            if(slot->remaining>=rem && slot->previous==previous && slot->state==s){++row.tt_cut;return 0;}
        }
        ++row.expanded;
        for(int a=0;a<18;++a){
            int face=a/3;
            if(face==previous || (previous>=0 && previous/2==face/2 && face>previous)){
                ++row.canonical_cut;continue;
            }
            row.path[g]=uint8_t(a);
            int status=visit(move(s,a),g+1,face);
            if(status)return status;
        }
        if(slot)*slot=Entry{s,int8_t(previous),int8_t(rem)};
        return 0;
    }
};
API int parallel_contour(void* dbptr,void* ballptr,const uint8_t* raw,int bound,double seconds,
                         uint64_t budget,unsigned per_root_tt,int threads,const uint64_t* replay_caps,
                         Branch* rows,int* actual_threads){
    try{
        if(!dbptr || !ballptr || bound<0 || bound>64 || !std::isfinite(seconds) || seconds<0 ||
           threads<1 || threads>18 || per_root_tt>10000000)throw std::invalid_argument("parallel arguments");
        const DB& db=*static_cast<DB*>(dbptr);const GoalBall& ball=*static_cast<GoalBall*>(ballptr);
        State root;std::copy_n(raw,41,root.begin());
        const bool single=bound<=ball.radius || root==solved();
        const int jobs=single?1:18;
        for(int a=0;a<18;++a)rows[a]=Branch{};
        auto deadline=Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
        std::atomic<uint64_t> available{budget};std::atomic<int> incumbent{bound+1};
        std::atomic<bool> failed{false};
        #pragma omp parallel num_threads(threads)
        {
            #pragma omp single
            *actual_threads=omp_get_num_threads();
            #pragma omp for schedule(dynamic,1)
            for(int a=0;a<jobs;++a){
                try{
                    auto& row=rows[a];
                    ParallelDFS search{db,ball,deadline,bound,available,incumbent,replay_caps!=nullptr,
                        replay_caps?replay_caps[a]:0,row,std::vector<Entry>(per_root_tt)};
                    row.path[0]=uint8_t(a);
                    row.status=single?search.visit(root,0,-1):search.visit(move(root,a),1,a/3);
                    if(!replay_caps)available.fetch_add(search.quota,std::memory_order_relaxed);
                    if(row.status==1){
                        int best=incumbent.load();
                        while(row.length<best && !incumbent.compare_exchange_weak(best,row.length)){}
                    }
                }catch(...){failed.store(true);}
            }
        }
        if(failed.load())throw std::runtime_error("parallel branch error (allocation or suffix verification)");
        return jobs;
    }catch(const std::exception& e){error=e.what();return -1;}
}
API void ball_distances(void* ballptr,const uint8_t* states,size_t count,int8_t* distances){
    const auto& ball=*static_cast<GoalBall*>(ballptr);
    for(size_t i=0;i<count;++i){
        State s;std::copy_n(states+41*i,41,s.begin());distances[i]=int8_t(ball.distance(s));
    }
}
