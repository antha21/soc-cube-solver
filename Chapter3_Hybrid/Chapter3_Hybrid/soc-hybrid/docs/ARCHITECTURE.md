# SOC Cube hybrid architecture — implementation and technical report

> Initial-release record. See [REVISION_3.md](REVISION_3.md) for current memory layout, benchmark controls, generation checks and validation.

## 1. Outcome and the necessary semantic correction

The delivered implementation joins the supplied cubie/ranking engine to the supplied PyTorch model through an in-process Pybind11 extension. C++ owns exact discrete mechanics and local solving; Python owns scheduling and neural inference. It is runnable without CUDA and without regenerated large PDBs, with an explicit reduced-guidance mode. Full deployment requires regenerating compatible PDBs and validating on the target GPU.

The requested rule “inside the PDB range ⇒ exact full-cube distance” cannot safely be implemented using the two uploaded PDBs. They are databases of **projections**:

| Coordinate | State count | Omits |
|---|---:|---|
| Corner permutation × corner twists × marked center | 352,719,360 | All edges |
| Positions and flips of edge pieces 0–5 | 42,577,920 | Other six edges, corners, center |
| Total abstract entries | 395,297,280 | Not a full-state solved-neighborhood database |

Every legal full state projects to an in-range index in both arrays, even when its shortest solution is long. A low abstract distance does not prove proximity in the full puzzle. Both abstract distances can be zero while untracked edges are unsolved. These PDBs give exact distances in their respective abstract graphs, hence lower bounds in the full graph—provided move conventions and file generation agree.

The implementation therefore introduces a separate full-state reverse BFS cache. That database really does answer whether a state lies in a completely enumerated neighborhood of solved, and stores both exact distance and a shortest solution suffix. Default radius 4 has 46,741 distinct full states. No neural call, model import or checkpoint load is needed on an exact hit. Radius 4 is an engineering default, not an assertion that “local” equals 14. Increase radius only with an appropriate startup/memory budget; construction fails rather than publishing an incomplete ball if its cap is reached.

There is no guessed `K` threshold at runtime. K=14–20 describes how an evaluation scramble was generated. It is not an observed entropy or a certified shortest-path distance. Routing is based on full-state cache membership, never on the numerical value of a projected PDB entry.

## 2. Repository review and compatibility findings

Both archives contain the same C++ symbolic source and PDB binaries; the Machine Learning Model archive additionally contains ENV_VERSION=2 Python training/inference code and the checkpoint. Source/binary sizes and SHA-256 values are recorded in `input_audit.json`. Original files are not modified.

The checkpoint contains `env_version=2`, `iteration=50000`, `k=20`, `max_k=20`, and the expected 484→4096→2048 shared torso, 512-wide heads, 18 policy actions and one scalar value. It was loaded and exercised on CPU with strict state-dict loading. Its negative value convention is preserved. A -14.0 initialization bias is a training stabilization choice, not a runtime admissibility guarantee.

The C++ and Python move tables disagree for `R`, `R'`, `B`, and `B'`. The corrected native header changes R arrival twists from `{2,1,2,1}` to `{1,2,1,2}`, reverses the B corner and edge cycles to match Python's B label, and uses B arrival twists `{1,2,1,2}`. The header's composition helpers gain host/device annotations so they can be called by the new CUDA transition code.

A direct test against the supplied bytes found:

| Python ENV_VERSION=2 state | True distance | Uploaded corner PDB value |
|---|---:|---:|
| `R` | 1 | 5 |
| `R'` | 1 | 5 |
| `B` | 1 | 5 |
| `B'` | 1 | 5 |

Thus the uploaded corner table is not even an admissible heuristic for the corrected environment. It cannot be attached to the new checkpoint merely because the dimensions agree. The legacy edge table's inverse B labelling alone need not change unlabelled abstract distances, but both legacy files lack provenance metadata; the supported workflow conservatively regenerates the pair together.

The old nibble encoding uses low nibble for an even index, high nibble for an odd index, with 15 meaning unreached. The old CPU lookup returned 15 as though it were a valid distance. The new lookup treats unknown as zero contribution. The uploaded arrays happen to have no sentinel entries and their maximum recorded distance is 10, but this does not establish compatibility with ENV_VERSION=2. The old files also have one extra trailing byte; the loader accepts either the exact packed length or that legacy length, subject to manifest validation.

Additional integration corrections are explicit `weights_only=True` checkpoint loading and casting the center to int64 before adding its one-hot offset 480. The latter prevents uint8 overflow/error when compact native states enter the supplied neural encoder.

## 3. Division of labor

| Layer | Responsibilities | Guarantees |
|---|---|---|
| C++ model/ranking | Cubie transitions, center arithmetic, coordinate packing, state validation | Matches all 18 Python actions; checks permutation parity, twist/flip sums and ranges |
| C++ symbolic lookup | Two PDB reads, complete reverse BFS cache, exact suffix reconstruction | Full-cache hits exact; verified PDB max admissible |
| C++ bounded IDA* | Iterative depth thresholds, safe pruning, full-state exact-cache termination | Shortest solution when returned; distinguishes exhausted depth and resource budgets |
| Pybind11 | Batched array ABI, owned input snapshots, output allocation, exception translation | No borrowed input memory survives a native call |
| Python frontend | Full-state deduplication, queue management, routing, budgets, replay | No approximate hash-only equality; no beam truncation |
| PyTorch guide | Negative cost estimate and action distribution for cache misses | Guidance only; no admissibility or optimality assumption |
| Offline CUDA | Abstract BFS generation using corrected move/ranking code | Designed for level-synchronous discovery; hardware validation still required |

Online solving never launches the offline BFS generator. PDB generation should be completed and validated before serving requests, avoiding contention with neural inference for GPU memory and compute.

## 4. Cross-language mechanics

### Chosen bridge

Pybind11 is the lowest-complexity fit for these repositories: the Python model, checkpoint metadata and ADI workflow already exist, and the C++ headers already compile without CUDA. The implementation avoids serialization through subprocesses, per-node Python callbacks from C++, and a second LibTorch binary/ABI dependency.

An embedded LibTorch design could be appropriate if the entire search frontier later moves to C++, but would require a supported model export/deployment path, additional packaging, device management and validation. It would not fix the PDB semantics or move-table mismatch. This delivery does not claim Pybind11 is universally the fastest possible architecture; it reduces boundary overhead by making calls batched and coarse-grained.

### Exact ABI

Input is C-contiguous `numpy.uint8[N,41]`:

| Byte range | Contents |
|---|---|
| 0–7 | Corner piece ID at each slot |
| 8–15 | Corner twist at each slot |
| 16–27 | Edge piece ID at each slot |
| 28–39 | Edge flip at each slot |
| 40 | U-center orientation modulo 4 |

No struct padding is transmitted. Actions remain `U,U2,U',D,D2,D',L,L2,L',R,R2,R',F,F2,F',B,B2,B'`, exactly matching the checkpoint policy head. `expand` returns owned uint8 `[N,18,41]`. `evaluate` returns owned int32 `[N,2]`, whose columns are exact distance (or -1) and admissible lower bound.

Edge ranking converts the full state's destination-indexed edge permutation into **positions of selected pieces**. It locates each piece 0–5 in all 12 slots, then gathers that piece's flip. Taking the first six destination slots would produce the wrong coordinate.

### Memory and GIL

Inputs are strictly checked, copied into 41-byte native states while the GIL is held, and validated before indexing. This small deliberate copy avoids a data race if another Python thread mutates an array while native work executes. The copy is not advertised as zero-copy. Outputs are allocated as NumPy-owned arrays before releasing the GIL; native loops write only into those newly allocated buffers. No tensor/object reference crosses into the released-GIL loop.

Native lookup, expansion, BFS construction and IDA* release the GIL. RAII-owned vectors/maps retain PDB and cache memory for the lifetime of `Core`. No global PDB pointers or `exit(1)` calls are used. Native exceptions become Python exceptions. The core is immutable after construction; it can service simultaneous read-only operations. Python guide/evaluator counters and lazy initialization are mutable, so use one guide/evaluator per worker or synchronize them.

PDB bytes are loaded once into host RAM: 197,648,640 bytes in the new two-file format (~188.49 MiB), excluding small container overhead. This implementation does not use memory-mapped sharing; multiple processes duplicate that RAM. Startup hashes add a sequential read pass in exchange for detecting accidental corruption/mismatched assets. If multi-process RAM pressure matters, read-only mappings are a later optimization, not an implemented feature.

Network misses are gathered into compact arrays. The encoder produces 21 active int64 indices per state (168 bytes), transfers those to the model device, and scatters a 484-element float32 one-hot tensor there. This avoids sending the full 1,936-byte dense encoding over the CPU/GPU boundary. Inference uses `eval()` and `torch.inference_mode()`, with configurable microbatches. Results return to CPU for scheduling. GPU transfer and synchronization remain real costs; batching does not eliminate them.

## 5. Dynamic routing and heuristics

For a batch S:

1. Validate and snapshot the states through the native bridge.
2. Probe the full-state exact cache. For a hit, return its distance and do not include that state in the model batch.
3. For a miss, compute the projected coordinates and read the two PDB entries if configured.
4. Because the exact cache is a complete ball of radius R, a miss also proves distance at least R+1.
5. Form `h_lb(s) = max(h_cc(s), h_edge(s), R+1)` for a miss. Unknown projected entries contribute zero. A cache hit uses its exact distance instead.
6. Evaluate only misses with the model, interpreting `h_nn(s) = max(0, -v(s))`.
7. Use `h_guide = max(h_lb, clip(h_nn, 0, 1000))` for ordering. This quantity is **not admissible** and is never used to certify a solution.

Without a checkpoint, misses use the symbolic bound and uniform priors. Without PDB files, the cache still provides exact local distances and the complete-ball exclusion bound. Each absence is explicit configuration, not an unnoticed failure to load a resource.

PDB heuristics are combined with `max`, not addition: both projections charge for the same face turn, so adding their distances can double-count cost unless a separate cost-partitioning proof is supplied.

## 6. Unified guided search

The online frontend is a graph search with two priority queues containing references to immutable search records:

- Guided priority: `g + w*h_guide - beta*log(max(pi_parent(action), 1e-12))`, with defaults w=1.5 and beta=0.2.
- Anchor priority: `g + h_lb`, independent of neural estimates and priors.

Every eighth batch is drawn from the anchor queue by default; other batches use guided priority. The policy term is a local edge-ordering penalty, not accumulated trajectory log-probability. This avoids preferring paths merely because a policy has assigned high confidence to every earlier action. A zero prior remains finite and never removes an action.

All 18 children are generated in native code, globally deduplicated by full 41-byte keys, batched for routing, and retained until expanded or superseded by a better g-value. A cheaper path reopens a state using a new immutable record; old queue entries are lazily skipped. Records store parent/action links so returned paths cannot be corrupted by a later reparenting update. Python dictionaries may hash the keys internally, but equality compares the complete byte strings, so hash collisions do not merge different cube states.

A meeting with the exact cache concatenates the prefix with a shortest cached suffix. A suffix is exact from its meeting point, but that does not prove that the chosen prefix or total route is globally shortest. Therefore guided results carry `optimal=false` unless the start itself was an exact-cache hit. Every candidate is replayed against the Python environment and must solve corners, all edges and center.

The anchor queue reduces reliance on hallucinated neural values and gives neglected low-bound states an opportunity to expand. It is not a formal bounded-suboptimal MHA* implementation: its scheduling and termination rules do not claim an epsilon guarantee. With unlimited resources and retained branches the finite graph can be searched exhaustively; real deployments impose budgets, and this implementation stops explicitly rather than claiming completeness under those limits.

Limits include expanded states, total allocated records and elapsed time. Records bound both old/reopened records and live frontier storage; this is a node-count ceiling, not a byte-accurate process RAM limit. If a pending batch would exceed the cap, the solver stops with `memory_budget` before evaluating/admitting it. It does not evict states silently or report unsolvability. Stale queue entries also consume memory but are bounded in count by record insertions. Time is checked between batches, so it is a soft deadline.

## 7. Native IDA* and exactness

`solve_optimal` is a separate bounded native search that never calls the network. It starts at an admissible lower bound and completes increasing integer thresholds. It uses the corrected full-state mechanics, safe PDB max, and exact-cache tail splicing. Consecutive moves on the same face are omitted because they can be replaced by one face turn or cancellation in this unit-cost half-turn metric; all other moves remain eligible.

For a cached state with distance d, a branch succeeds only if d fits within its remaining threshold. An outside-cache state with lower bound above the remainder is pruned. Since lower thresholds have been exhausted before a returned solution, that solution is shortest under the implemented move metric. If the search hits its node/time limit, it reports `budget_exhausted`, not an empty “optimal” path. Exhausting all thresholds through max_depth reports `depth_exhausted`; it says nothing about deeper solutions.

To certify a guided solution of length L, run native IDA* with max_depth L-1. If that run finishes `depth_exhausted`, the replayed guided solution is shortest; if it returns a solution, that native solution is shorter and optimal; if it exhausts its resource budget, optimality remains unproven. The CLI exposes direct optimal search rather than automatically spending a second undisclosed budget.

This IDA* implementation prioritizes clear bounded behavior over every possible optimization. It does not include transposition-table pruning or neural move ordering; both require careful budget and correctness analysis. Its memory use is dominated by PDB/cache storage plus a bounded recursion/path stack, making it an alternative when graph-frontier RAM is the bottleneck.

## 8. Offline generation and file contract

The bundled CUDA generator performs level-synchronous abstract BFS from coordinate zero. Each uint32 distance begins at UINT_MAX except root zero. A depth-d state computes all 18 neighbors using the same corrected ranking/model headers as the extension. An atomic compare-and-swap claims previously unseen states with d+1. All live wave-array reads use atomic access, avoiding the old generator's cached/read-vs-write concern. A kernel completion boundary separates levels.

The generator scans the coordinate array instead of maintaining an overflow-prone frontier buffer. It also eliminates the original dense host/GPU transition tables: the original corner table alone contains 88,179,840×18×4 = 6,348,948,480 bytes. The new largest GPU allocation is 352,719,360×4 = 1,410,877,440 bytes. On-the-fly ranking can be slower; this is a memory/correctness engineering tradeoff, not a measured speed optimization.

Distances 0–14 are compressed to nibbles in chunks on the host. Remaining states are encoded as 15 (unknown), so partial coverage stays safe, though weaker. The output log records coverage. There is no assumption that the corrected abstract diameter equals the legacy diameter. CUDA allocation, kernel, synchronization, transfer and file-write failures raise/exit nonzero; device buffers are RAII-managed.

`tools/regenerate.py` first compares the generator's move signature to the extension, executes it in a fresh staging directory, records sizes/hashes and a generator-binary hash in `manifest.json`, validates the outputs, then renames the directory into place. The loader verifies format, environment, all-move fingerprint, file hashes, lengths and solved entries. These are integrity/provenance checks, not a cryptographic proof that an arbitrary maliciously edited manifest describes a correct BFS. Use the provided generator and keep assets immutable after publication. Its CUDA implementation still needs compilation, GPU execution and sampled/exhaustive distance checks on the deployment hardware.

## 9. Performance rationale and honest limits

Greedy beam search loses alternatives permanently when they fall outside its width. The delivered search retains alternatives within its memory budget, reopens cheaper paths, and periodically uses a neural-independent queue. A wrong learned value can delay a branch but does not logically forbid it. Exact suffixes prevent learned local-value errors from blocking final completion, including center orientation.

Compared with unguided expansion, projected PDBs establish useful lower bounds, local reverse BFS amortizes recurring endgames, and neural inference ranks deep candidates in batches. Native transitions and rank lookups avoid per-state Python calls. None of this removes exponential worst-case search. Pattern projections have aliases, a radius-4 cache is small relative to the full group, and network error/distribution shift can dominate hard commutator or K=20 cases.

Measured CPU results are in `benchmark_cpu.json` and `VALIDATION.md`. The deep smoke samples did not solve within three seconds without corrected large PDBs. There is no unsupported claim of GPU acceleration, K=14–20 solve rate, global optimality of guided results, or improved throughput over the original beam search. Establish those claims only with matched hardware, scrambles, memory/time budgets, warmup conventions and verified outputs.

A deployment acceptance run should include fixed-seed random K=14/16/18/20 sets, structured commutators, center-only challenges, and shallow optimal ground truth. Compare the original beam solver, this solver without PDBs, this solver with regenerated PDBs, and native IDA*. Record solve rate, replay success, path length versus known bounds, startup cost, median/p95 latency, expansions, inference batches, exact-hit fraction, peak CPU RAM/VRAM and budget outcomes. Keep scramble length distinct from proven optimal distance.

## 10. Documentation references and deployment boundary

Implementation decisions were checked against primary documentation:

- Pybind11 GIL rules and explicit release: https://pybind11.readthedocs.io/en/stable/advanced/misc.html
- Pybind11 NumPy interface: https://pybind11.readthedocs.io/en/stable/advanced/pycpp/numpy.html
- PyTorch serialization / restricted loading: https://docs.pytorch.org/docs/stable/notes/serialization.html
- PyTorch inference mode: https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html

The package supplies complete source, builds, tests and integration documentation. It is not represented as already production-certified on an NVIDIA deployment: GPU generation, regenerated full PDBs, Windows/macOS builds and representative deep performance acceptance remain unverified. Version guards deliberately block the known-bad legacy combination instead of concealing that limitation.
