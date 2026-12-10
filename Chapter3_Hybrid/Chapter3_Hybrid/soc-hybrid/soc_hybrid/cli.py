import argparse
import json
from deepcube.soc_env import SOCCube, ACTION_NAMES
from . import Engine, pack, HybridEvaluator, HybridSolver, TorchGuide


def main():
    import sys
    if sys.argv[1:2] == ['anytime']:
        from pathlib import Path
        import subprocess
        script = Path(__file__).with_name('anytime') / 'solve.py'
        return subprocess.call([sys.executable, str(script), *sys.argv[2:]])

    p = argparse.ArgumentParser(description="SOC hybrid solver; guided solutions are not necessarily optimal")
    p.add_argument("--scramble", required=True)
    p.add_argument("--weights")
    p.add_argument("--device", default="cpu")
    p.add_argument("--pdb-dir")
    p.add_argument("--require-pdb", action="store_true")
    p.add_argument("--radius", type=int, default=4)
    p.add_argument("--exact-cap", type=int, default=1_000_000)
    p.add_argument("--mode", choices=["guided", "optimal"], default="guided")
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--nodes", type=int, default=100_000)
    p.add_argument("--records", type=int, default=1_000_000)
    p.add_argument("--max-depth", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    if args.require_pdb and not args.pdb_dir:
        p.error("--require-pdb requires --pdb-dir")
    cube = SOCCube().apply_moves(args.scramble.split())
    engine = Engine(args.radius, args.exact_cap, args.pdb_dir)
    guide = TorchGuide(args.weights, args.device) if args.weights else None
    evaluator = HybridEvaluator(engine, guide)
    solver = HybridSolver(evaluator, batch_size=args.batch_size)
    if args.mode == "optimal":
        result = solver.solve_optimal(pack(cube), args.max_depth, args.nodes, args.seconds)
    else:
        result = solver.solve(pack(cube), args.nodes, args.records, args.seconds)
    output = result.as_dict()
    output.update(pdb_enabled=engine.pdb_enabled,
                  limits=dict(seconds=args.seconds, nodes=args.nodes, records=args.records),
                  sequence=None if result.moves is None else " ".join(ACTION_NAMES[a] for a in result.moves),
                  exact_hits=evaluator.exact_hits, neural_states=evaluator.neural_states,
                  exact_cache_states=engine.native.exact_size)
    print(json.dumps(output, indent=2))
    return 0 if result.status == "solved" else 2


if __name__ == "__main__":
    raise SystemExit(main())
