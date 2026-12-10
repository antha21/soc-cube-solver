// Every geodesic admits a word with no same-face repeats and commuting opposite
// faces in the chosen order. Atomic OR makes the file independent of scheduling.
#include "boundary_filter.hpp"
#include <atomic>
#include <omp.h>
class Builder{
    size_t size;
    std::unique_ptr<std::atomic<uint64_t>[]> words;
    void visit(const State& s,int rem,int last){
        auto i=boundary_index(ball_key(s),size);words[i.slot].fetch_or(i.bits,std::memory_order_relaxed);
        if(!rem)return;
        for(int a=0;a<18;++a){
            int f=a/3;if(f==last||(last>=0&&last/2==f/2&&f>last))continue;
            visit(move(s,a),rem-1,f);
        }
    }
public:
    explicit Builder(int r):size(filter_words(r)),words(new std::atomic<uint64_t>[size]){
        for(size_t i=0;i<size;++i)words[i].store(0,std::memory_order_relaxed);
    }
    void build(int r,const char* path){
        visit(solved(),0,-1);
        #pragma omp parallel for schedule(dynamic,1) num_threads(8)
        for(int a=0;a<18;++a)visit(move(solved(),a),r-1,a/3);
        std::ofstream out(path,std::ios::binary);
        std::vector<uint64_t> buffer(std::min<size_t>(size,1<<16));
        for(size_t base=0;base<size;base+=buffer.size()){
            for(size_t j=0;j<buffer.size();++j)buffer[j]=words[base+j].load();
            out.write(reinterpret_cast<const char*>(buffer.data()),std::streamsize(buffer.size()*8));
        }
        out.close();if(!out)throw std::runtime_error("boundary write");
    }
};
int main(int argc,char** argv){
    try{if(argc!=3)throw std::invalid_argument("build_boundary radius filename");
        int r=std::stoi(argv[1]);Builder b(r);b.build(r,argv[2]);}
    catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
