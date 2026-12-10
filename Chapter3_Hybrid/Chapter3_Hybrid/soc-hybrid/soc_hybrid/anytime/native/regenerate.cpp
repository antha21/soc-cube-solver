// Serial level-synchronous BFS. Use factored coordinate transitions to reproduce
// the frozen CUDA bytes on CPU. Once the frontier is dense, scan unseen nodes.
#include "state.hpp"
#include <fstream>
#include <iostream>
using Row = std::array<uint32_t,18>;
void generate(bool corners,const std::string& output) {
    const unsigned stride=corners?8748:64, groups=corners?40320:665280;
    auto& moves=soc::model::MoveTables::get();
    std::vector<Row> hi(groups),lo(corners?stride:0);
    for(unsigned i=0;i<groups;++i) for(int a=0;a<18;++a){
        hi[i][a]=corners ? soc::indexing::getNextCornerCenter(i*stride,a,moves)/stride*stride
                        : soc::indexing::getNextEdge(i*stride,a,moves);
    }
    if(corners) for(unsigned j=0;j<stride;++j) for(int a=0;a<18;++a)
        lo[j][a]=soc::indexing::getNextCornerCenter(j,a,moves)%stride;
    std::vector<unsigned char> dist(groups*stride,15); dist[0]=0;
    size_t frontier=1, seen=1;
    for(unsigned depth=0;seen<dist.size() && depth<14;++depth){
        size_t added=0; bool pull=frontier*12>dist.size()-seen;
        for(unsigned i=0;i<groups;++i) for(unsigned j=0;j<stride;++j){
            auto id=i*stride+j;
            if(dist[id]!=(pull?15:depth)) continue;
            for(int a=0;a<18;++a){
                auto child=corners?hi[i][a]+lo[j][a]:hi[i][a]^j;
                if(pull){
                    if(dist[child]==depth){dist[id]=depth+1;++added;break;}
                }else if(dist[child]==15){dist[child]=depth+1;++added;}
            }
        }
        seen+=added; frontier=added;
        std::cout<<output<<" depth "<<depth+1<<" new "<<added<<std::endl;
    }
    if(seen!=dist.size()) throw std::runtime_error("incomplete BFS");
    std::ofstream f(output,std::ios::binary);
    for(size_t i=0;i<dist.size();i+=2) f.put(char(dist[i]|(dist[i+1]<<4)));
    f.close(); if(!f)throw std::runtime_error("write failed");
}
int main(){generate(false,"edge.pdb");generate(true,"corner_center.pdb");}
