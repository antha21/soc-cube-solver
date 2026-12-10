# Chapter III v2 on the RTX 3070

Extract the contents of `Chapter3_Hybrid.zip` directly into `E:\soc_cube`. The archive contains `Chapter3_Hybrid\soc-hybrid\`, including the frozen checkpoint, PDBs, benchmark results, and research note.

In the x64 Native Tools Command Prompt, with your CUDA-enabled Chapter II Python environment active:

```bat
cd /d E:\soc_cube\Chapter3_Hybrid\soc-hybrid\soc_hybrid\anytime
powershell -NoProfile -ExecutionPolicy Bypass -File ".\Run-HybridV2.ps1"
```

The launcher builds in a separate `build-v2` directory, creates and audits B7, tests CPU and CUDA replay, runs the four Superflip lifts and all 15 deep paired cases, replays the completed exclusion contours and creates a dated results ZIP under `runs`. Submit that ZIP for the paired comparison. Choose `-Radius 6` for the smaller table. A SHA mismatch stops the experiment. Each case has a fresh process. Allow up to 19 minutes of search plus table building, loading and independent verification. Building the default table needs 2 GiB of free disk just for the finished table, plus free RAM for BFS frontiers and the operating system. Startup hashes and loads the full table in each process.

For a single state, build the same targets and run:

```bat
cmake -S . -B build-v2
cmake --build build-v2 --config Release --target soc_contour soc_contour_v2 build_ball audit_ball
python perimeter.py --radius 7
python test_proof.py --v2 --cuda-v2
python solve.py --mode hybrid_v2 --device cuda --state-hex 00010203040506070000000000000000000102030405060708090a0b01010101010101010101010100 --seconds 60 --output sf0_v2.json
python check_certificate.py sf0_v2.json
```

The hex string encodes the cubies and arrow of Superflip with center zero. No move word accompanies it. For a complete matrix, the launcher records the dataset hash, per-state path, incumbent events, negative search bounds, branch counters, cap overrun, peak process RSS, and CUDA allocated/reserved bytes. `check_run.py RUN` replays interrupted prefixes too. `check_run.py RUN --skip-partial` verifies every credited contour and every returned path. `check_certificate.py ROW --second-traversal` additionally rechecks the strongest exclusion with the original serial, TT-off PDB engine. That independent search can take substantially longer.

## Search configuration

The primary GPU protocol uses a 60-second search clock per state. Up to four seconds at the start of the 30-second neural allowance go to the existing width-1,024 forward beam for a fallback path. The bidirectional searches each allow width 16,384 per direction and depth 14. The remaining time goes to the eight-thread exact stage. Set `--beam-fraction` on `matrix.py` or `solve.py` to experiment with the split, using a fresh output folder. The records show achieved depths. CPU reference runs use a NumPy implementation of the pinned FP32 checkpoint and a width-128 policy warm start. Their timing and coverage belong to a separate experiment.

The GPU evaluates both ADI heads in batches. The host expands cubies, checks full canonical keys, resolves yaw frames, and replays paths. Forward beam ranking uses parent value plus 0.3 times the local log policy. For backward parents at physical state x and target s, the network sees the relative state s-inverse times x. Distinct yaw images receive equal shares of the remaining neural allowance. Invariant roots share a search. Meetings use minimum-length representatives across all retained plies, with an explicit frame on each side. Every physical path submitted for credit passes both sticker and cubie replay. Clearing a frontier under a neural budget supplies an upper bound only.

The native stage partitions a total-length contour over the 18 first moves with OpenMP dynamic scheduling, per-root transposition tables and an atomic best length. Below the root, same-face reduction and a fixed order on commuting opposite faces preserve at least one geodesic. Full state plus previous face determine a TT match. All negative TT entries come from completely discharged subtrees. At remaining depth at most R, exact membership and exact distance in B_R decide that branch. On a hit, strictly descending neighbors reconstruct a verified suffix. For total bound 20 and R=7 the maximal forward depth is 13. The larger total allowance changes the PDB pruning rate throughout the forward tree.

The 500-million-visit budget is shared in small blocks. An interrupted branch preserves the last complete lower bound. Completed negative branch transcripts are independent of thread scheduling with this fixed move order. The first successful witness, interrupted prefix sizes, and elapsed times may vary. Every root has an exact visit count and trace; replay uses the recorded per-root visit limits. `audit_results_v2.py` hashes the mathematical exclusion record separately from timings and records a projection-based lower bound for a state whose ordinary cubies are exactly Superflip. Earlier 20-move witnesses appear only in its explicitly historical output.

## Reproduce the mathematical certificates

The 30-turn upper-bound certificate can be checked immediately using only the Python standard library. The smaller pair-cover proof gives an independent 31-turn bound.

```bat
python verify_diameter30.py
python pair_cover.py
```

To reproduce the complete table and fiber census from moves, in Command Prompt:

```bat
python perimeter.py --radius 7
build-v2\Release\audit_ball.exe 7 balls\B7.bin
build-v2\Release\audit_ball.exe 7 balls\B7.bin --fibers > validation\B7_regenerated.txt
python fiber_witnesses.py validation\B7_regenerated.txt validation\fibers_regenerated.json
python triple_cover.py --export validation\cover30_regenerated.json.gz
python verify_diameter30.py validation\cover30_regenerated.json.gz
python pair_cover.py --regenerate --witnesses validation\pair_seeds_regenerated.json --centers validation\fibers_regenerated.json
```

The full write uses 16-byte exact slots, a fixed enumeration order, and unsigned integer hashing. The lookup compares both words. The audit checks the unique root, closure under all 18 moves for every interior entry, and predecessor support for every occupied positive-distance entry. This detects omissions that would make a negative perimeter lookup unsound. Construction and graph-closure auditing occur outside the search clock.
