# Acceptance validation

Validated on CPU in this workspace:

- Original `python -m deepcube.selftest`: all checks passed, including 300 geometric/cubie random-walk comparisons.
- Five targeted unittest tests passed with `OMP_NUM_THREADS=1`: deterministic complete-versus-split ADI training (online and target tensors and Adam state), RNG roundtrip, budget termination, geometric replay, and deterministic paired/held-out case construction.
- Supplied checkpoint loads as env-v2, iteration 50000, K=20; SHA-256 unchanged.
- Chapter II's full 18-move transition signature equals archived Chapter I's signature.
- First Chapter I instance solved with the real checkpoint in both fixed-evaluation and elapsed-time modes; 3-move paths pass independent geometric replay. These are CPU smoke results using width 32, not RTX 3070 performance measurements.
- Explicit evaluation-budget and time-budget failures pass through the isolated benchmark worker and retain wall-time/RSS fields.
- Default evaluation set: original 35 instances plus 600 additional distinct full states; original `cases.json` copied byte-for-byte.
- Center witnesses `(U R)^105`, the cited 14-move quarter-center word, and the 12-move half-center word restore ordinary cubies and leave U residues 1, 1, and 2 respectively.

Limits:

CUDA optimizer/RNG restore, CUDA peak memory reporting, Windows execution, and the full 1270-trial benchmark require workstation acceptance. Single-thread CPU resume equality passed; hardware/software-dependent numerical determinism is not guaranteed. The original checkpoint predates optimizer/RNG serialization. Its missing training history cannot be recovered.

An earlier run with OMP_NUM_THREADS=2 did not pass strict tensor equality; the controlled single-thread repeat passed. This is why exact reproducibility is specified only for the tested deterministic setup.
