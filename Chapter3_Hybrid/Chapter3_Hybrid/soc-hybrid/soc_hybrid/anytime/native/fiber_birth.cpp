// Seek positive certificates by expanding neighborhoods of doubled B7 fibers.
// Failure of this targeted search carries no lower-bound implication.
#include "goal_ball.hpp"
#include <iomanip>
#include <sstream>
struct BirthSearch {
    const GoalBall& ball;
    int found=2;
    void probe(State s){
        std::array<std::vector<int>,4> paths;
        int count=0;
        for(int k=0;k<4;++k){
            s[40]=uint8_t(k);int d=ball.distance(s);State t=s;
            if(d<0)for(int a=0;a<18;++a){
                t=move(s,a);d=ball.distance(t);
                if(d>=0){paths[k].push_back(a);break;}
            }
            if(d>=0){uint8_t suffix[8];ball.suffix(t,d,suffix);
                paths[k].insert(paths[k].end(),suffix,suffix+d);++count;}
        }
        if(count<=found)return;
        found=count;s[40]=0;std::ostringstream hex;hex<<std::hex<<std::setfill('0');
        for(auto x:s)hex<<std::setw(2)<<int(x);
        std::cout<<"fiber "<<count<<" "<<hex.str()<<std::endl;
        for(int k=0;k<4;++k)if(!paths[k].empty()){
            std::cout<<k;for(int a:paths[k])std::cout<<" "<<name(a);std::cout<<std::endl;}
    }
    void walk(const State& s,int depth,int prev){
        if(found==4)return;
        if(depth==0){
            int n=0;State t=s;
            for(int k=0;k<4;++k){t[40]=k;if(ball.distance(t)>=0)++n;}
            if(n>=2){probe(s);for(int a=0;a<18 && found<4;++a)probe(move(s,a));}
            return;
        }
        for(int a=0;a<18 && found<4;++a){int f=a/3;
            if(f==prev || (prev>=0 && f/2==prev/2 && f>prev))continue;
            walk(move(s,a),depth-1,f);}
    }
};
int main(int argc,char** argv){
    try{if(argc!=2)throw std::invalid_argument("usage: fiber_birth B7.bin");
        GoalBall b(7);b.load(argv[1]);BirthSearch scan{b};
        for(int d=0;d<=7 && scan.found<4;++d)scan.walk(solved(),d,-1);
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
