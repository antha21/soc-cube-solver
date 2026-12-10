// Verify distances by graph closure and predecessor support, independently of BFS queue order.
#include "goal_ball.hpp"
int main(int argc,char** argv) {
    try {
        if(argc!=3 && argc!=4)throw std::invalid_argument("usage: audit_ball RADIUS FILE");
        GoalBall ball(std::stoi(argv[1]));ball.load(argv[2]);
        if(argc==3)ball.audit();
        else if(std::string(argv[3])=="--fibers")ball.fiber_report();
        else throw std::invalid_argument("unknown audit mode");
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
