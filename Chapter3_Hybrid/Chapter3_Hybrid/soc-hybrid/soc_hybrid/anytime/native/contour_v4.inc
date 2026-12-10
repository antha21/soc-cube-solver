// Orientation probes select traversal order only. Every decision still uses the full contour.
API int configure_v4(void* ptr, unsigned mib, int filter_enabled) {
    try {
        if (!ptr || mib > 2048) throw std::invalid_argument("V4 TT capacity");
        auto& v = *static_cast<V3Tables*>(ptr);
        size_t count = size_t(mib) * 65536;
        if (v.tt.size() != count) std::vector<BallKey>(count).swap(v.tt);
        v.epoch_keys = true;
        v.filter_enabled = filter_enabled != 0;
        return 0;
    } catch (const std::exception& e) { error=e.what(); return -1; }
}
// Each output row contains canonical prefix count, open prefix count, and total open slack.
API int probe_v4(void* dbp, void* bp, void* vp, const uint8_t* raw, int bound, int* out) {
    if (!dbp || !bp || !vp || !raw || !out || bound<2 || bound>64) return -1;
    auto& db=*static_cast<DB*>(dbp);
    auto& ball=*static_cast<GoalBall*>(bp);
    auto& tables=*static_cast<V3Tables*>(vp);
    State root; std::copy_n(raw,41,root.begin());
    int rem=bound-2;
    for (int side=0; side<2; ++side) {
        const State start=side ? invert(root) : root;
        int* counts=out+3*side;
        std::fill_n(counts,3,0);
        for (int a=0;a<18;++a) {
            const State parent=move(start,a);
            for (int b=0;b<18;++b) {
                if (a/3==b/3 || (a/6==b/6 && b/3>a/3)) continue;
                ++counts[0];
                const State child=move(parent,b);
                int h;
                if (rem<=ball.radius) {
                    h=ball.distance(child);
                    if (h<0) continue;
                } else {
                    if (tables.filter_enabled && rem==ball.radius+1 &&
                        !tables.filter.possible(ball_key(child))) continue;
                    int values[4]; db.bounds(child,values);
                    h=*std::max_element(values,values+4);
                }
                if (h<=rem) { ++counts[1]; counts[2]+=rem-h; }
            }
        }
    }
    return 0;
}
