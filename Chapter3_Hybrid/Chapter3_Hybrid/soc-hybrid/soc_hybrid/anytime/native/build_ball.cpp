#include "goal_ball.hpp"
int main(int argc,char** argv){
    try {
        if(argc!=3)throw std::invalid_argument("usage: build_ball RADIUS NEW_FILE");
        GoalBall ball(std::stoi(argv[1]));ball.build(argv[2]);return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
