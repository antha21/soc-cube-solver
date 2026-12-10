// An optional two-phase *upper-bound* source. No cut in this module is proof evidence.
namespace incumbent {
static int rank_perm(const uint8_t* p,int n){int v=0;for(int i=0;i<n;++i){
    int digit=0;for(int j=i+1;j<n;++j)digit+=p[j]<p[i];v=v*(n-i)+digit;}return v;}
static void unrank(int id,uint8_t* p,int n,int off=0){
    int digits[12]{};for(int i=n-1;i>=0;--i){digits[i]=id%(n-i);id/=n-i;}
    std::vector<int> left(n);std::iota(left.begin(),left.end(),off);
    for(int i=0;i<n;++i){p[i]=uint8_t(left[digits[i]]);left.erase(left.begin()+digits[i]);}
}
using Trans=std::vector<std::array<uint16_t,18>>;
struct Tables{
    std::vector<int> full,sub,mask;int index[4096]{};
    Trans co,eo,slice,cp,ep,sp;
    std::vector<uint8_t> c1,e1,c2,e2;
    int coord(const State& s,int kind)const{
        int v=0;
        switch(kind){
          case 0:for(int i=0;i<7;++i)v=3*v+s[8+i];break;
          case 1:for(int i=0;i<11;++i)v=2*v+s[28+i];break;
          case 2:for(int i=0;i<12;++i)if(s[16+i]>=8)v|=1<<i;return index[v];
          case 3:return rank_perm(s.data(),8);
          case 4:return rank_perm(s.data()+16,8);
          default:return rank_perm(s.data()+24,4);
        }return v;
    }
    State rep(int kind,int v)const{
        State s=solved();int sum=0;
        if(kind<=1){int base=kind?2:3,n=kind?11:7,off=kind?28:8;
            for(int i=n-1;i>=0;--i){s[off+i]=uint8_t(v%base);sum+=v%base;v/=base;}
            s[off+n]=uint8_t((base-sum%base)%base);
        }else if(kind==2){int e=0,sl=8;for(int i=0;i<12;++i)s[16+i]=uint8_t(mask[v]&(1<<i)?sl++:e++);}
        else if(kind==3)unrank(v,s.data(),8);
        else if(kind==4)unrank(v,s.data()+16,8);
        else unrank(v,s.data()+24,4,8);
        return s;
    }
    Trans transitions(int kind,int size,const std::vector<int>& actions){
        Trans t(size);for(int i=0;i<size;++i){State s=rep(kind,i);
            for(int a:actions)t[i][a]=uint16_t(coord(move(s,a),kind));}return t;
    }
    static std::vector<uint8_t> distances(const Trans& x,const Trans& y,int start,const std::vector<int>& actions){
        int n=int(y.size());std::vector<uint8_t> d(x.size()*n,255);d[start]=0;
        std::vector<int> q{start};for(size_t i=0;i<q.size();++i){
            int v=q[i],a=v/n,b=v%n;
            for(int m:actions){int w=x[a][m]*n+y[b][m];if(d[w]==255){d[w]=d[v]+1;q.push_back(w);}}}
        return d;
    }
    Tables(){
        for(int m=0;m<18;++m){full.push_back(m);if(m/3<2||m%3==1)sub.push_back(m);}
        for(int v=0;v<4096;++v){int a=v,n=0;while(a){a&=a-1;++n;}if(n==4){index[v]=int(mask.size());mask.push_back(v);}}
        co=transitions(0,2187,full);eo=transitions(1,2048,full);slice=transitions(2,495,full);
        cp=transitions(3,40320,sub);ep=transitions(4,40320,sub);sp=transitions(5,24,sub);
        c1=distances(co,slice,index[3840],full);e1=distances(eo,slice,index[3840],full);
        c2=distances(cp,sp,0,sub);e2=distances(ep,sp,0,sub);
    }
};
struct Finder{
    Tables& t;Clock::time_point deadline;int upper;std::vector<int> path,best;uint64_t visits=0;
    bool expired(){return (++visits%512==0 && Clock::now()>=deadline) || stopped;}
    bool stopped=false;
    static bool skip(int f,int last){return f==last||(last>=0&&f/2==last/2&&f>last);}
    void second(int c,int e,int s,int center,int rem,int last){
        if(expired()){stopped=true;return;}
        int h=std::max(t.c2[c*24+s],t.e2[e*24+s]);
        if(h>rem || int(path.size())+h>=upper)return;
        if(!c&&!e&&!s&&!center){best=path;upper=int(path.size());return;}
        if(!rem)return;
        for(int m:t.sub){if(skip(m/3,last))continue;path.push_back(m);
            second(t.cp[c][m],t.ep[e][m],t.sp[s][m],(center+(m/3==0?m%3+1:0))%4,rem-1,m/3);
            path.pop_back();if(stopped)return;}
    }
    void first(const State& state,int c,int e,int s,int rem,int last){
        if(expired()){stopped=true;return;}
        if(std::max(t.c1[c*495+s],t.e1[e*495+s])>rem)return;
        if(!rem){
            int limit=std::min(13,upper-1-int(path.size()));
            if(limit>=0)second(t.coord(state,3),t.coord(state,4),t.coord(state,5),state[40],limit,-1);
            return;
        }
        for(int m:t.full){if(skip(m/3,last))continue;path.push_back(m);
            first(move(state,m),t.co[c][m],t.eo[e][m],t.slice[s][m],rem-1,m/3);
            path.pop_back();if(stopped)return;}
    }
};
}
API void* open_phase(){try{return new incumbent::Tables();}catch(const std::exception& e){error=e.what();return nullptr;}}
API void close_phase(void* p){delete static_cast<incumbent::Tables*>(p);}
API int phase_upper(void* p,const uint8_t* raw,int cutoff,double seconds,uint8_t* out,uint64_t* visits){
    try{State s;std::copy_n(raw,41,s.begin());auto& t=*static_cast<incumbent::Tables*>(p);
        incumbent::Finder f{t,Clock::now()+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds)),cutoff};
        int c=t.coord(s,0),e=t.coord(s,1),a=t.coord(s,2);
        for(int d=std::max(t.c1[c*495+a],t.e1[e*495+a]);d<=13&&!f.stopped;++d)
            f.first(s,c,e,a,d,-1);
        *visits=f.visits;if(f.best.empty()&&s!=solved())return -1;
        std::copy(f.best.begin(),f.best.end(),out);return int(f.best.size());
    }catch(const std::exception& e){error=e.what();return -2;}
}
