"""Matched-budget benchmarking. K is scramble length, not proven optimal distance."""
import argparse
import json
from pathlib import Path
import platform
import time
import numpy as np
import torch
from deepcube.soc_env import SOCCube, ACTION_NAMES
from soc_hybrid import Engine, pack, TorchGuide, HybridEvaluator, HybridSolver
from soc_hybrid.engine import sha256


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--pdb-dir")
    p.add_argument("--require-pdb", action="store_true", help="Refuse accidental neural-only comparisons")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--radius", type=int, default=4)
    p.add_argument("--exact-cap", type=int, default=1_000_000)
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--depths", nargs="+", type=int, default=[0, 4, 8, 14, 16, 18, 20])
    p.add_argument("--seed", type=int, default=20261102)
    p.add_argument("--nodes", type=int, default=100_000)
    p.add_argument("--records", type=int, default=1_000_000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--weight", type=float, default=1.5)
    p.add_argument("--policy-weight", type=float, default=0.2)
    p.add_argument("--anchor-every", type=int, default=8)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--cases", help="Replay exact scrambles from a prior benchmark JSON")
    p.add_argument("--output", default="benchmark.json")
    a = p.parse_args()
    if a.require_pdb and not a.pdb_dir:
        p.error("--require-pdb requires --pdb-dir")
    if min(a.samples, a.nodes, a.records, a.threads) < 1 or any(k < 0 for k in a.depths):
        p.error("Samples/budgets/threads must be positive; depths must be nonnegative")
    if a.cases and Path(a.cases).resolve() == Path(a.output).resolve():
        p.error("Output must differ from the replay case file")
    return a


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    engine = Engine(radius=args.radius, exact_cap=args.exact_cap, pdb_dir=args.pdb_dir)
    startup = time.perf_counter()-t0
    guide = TorchGuide(args.weights, args.device)
    t0 = time.perf_counter()
    guide(pack(SOCCube()))
    warmup = time.perf_counter()-t0
    if args.cases:
        # Reuse strings, not just seeds: the old script's RNG depended on sample count.
        source = json.loads(Path(args.cases).read_text())
        cases = [dict(k=r["k"], sample=r["sample"], scramble=r["scramble"])
                 for r in source["rows"] if r["k"] in args.depths]
    else:
        cases = []
        for k in args.depths:
            for sample in range(args.samples):
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, k, sample]))
                moves = []
                for _ in range(k):
                    choices = [a for a in range(18) if not moves or a//3 != moves[-1]//3]
                    moves.append(int(rng.choice(choices)))
                cases.append(dict(k=k, sample=sample, scramble=" ".join(ACTION_NAMES[a] for a in moves)))
    if not cases:
        raise ValueError("No benchmark cases selected")
    result = dict(python=platform.python_version(), torch=torch.__version__, platform=platform.platform(),
                  device=args.device, cuda_available=torch.cuda.is_available(),
                  pdb_enabled=engine.pdb_enabled, seed=args.seed, radius=args.radius,
                  cache_states=engine.native.exact_size, startup_seconds=startup,
                  model_warmup_seconds=warmup, checkpoint_sha256=sha256(args.weights),
                  settings=vars(args), case_generation="replay" if args.cases else "seed-k-sample-v1",
                  caveat="Soft deadlines; time excludes setup/model warmup. K is not optimal distance.", rows=[])
    if args.pdb_dir:
        result["pdb_manifest"] = json.loads((Path(args.pdb_dir)/"manifest.json").read_text())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name+".tmp")
    for case in cases:
        ev = HybridEvaluator(engine, guide)
        solver = HybridSolver(ev, weight=args.weight, batch_size=args.batch_size,
                              policy_weight=args.policy_weight, anchor_every=args.anchor_every)
        out = solver.solve(pack(SOCCube().apply_moves(case["scramble"].split())),
                           seconds=args.seconds, max_expansions=args.nodes, max_records=args.records)
        result["rows"].append(dict(**case, **out.as_dict(), exact_hits=ev.exact_hits,
                                   neural_states=ev.neural_states))
        temporary.write_text(json.dumps(result, indent=2)+"\n")
        temporary.replace(output)  # Keep completed cases if a later sample is interrupted.
        print(case["k"], case["sample"], out.status,
              None if out.moves is None else len(out.moves), round(out.elapsed, 3),
              f"records={out.records} peak_open={out.peak_open}", flush=True)


if __name__ == "__main__":
    main()
