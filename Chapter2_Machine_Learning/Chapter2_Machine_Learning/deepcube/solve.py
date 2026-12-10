# deepcube/solve.py
import argparse
import re

import torch

from deepcube.soc_env import SOCCube, ACTION_NAMES
from deepcube.model import load_checkpoint
from deepcube.mcts_solver import DeepCubeMCTS, replay_solves

_TOKEN = re.compile(r"^([UDLRFB])(2'?|2|')?$")


def normalize_token(tok):
    tok = tok.replace("\u2019", "'").replace("\u2032", "'").replace("\u2018", "'").replace("`", "'")
    m = _TOKEN.match(tok)
    if not m:
        raise ValueError(f"Unknown move: {tok!r} (expected U D L R F B with optional 2 or ')")
    face, suffix = m.group(1), m.group(2) or ""
    return face + ("2" if suffix.startswith("2") else suffix)


def parse_scramble_to_cube(scramble_str):
    cube = SOCCube()
    for tok in scramble_str.strip().split():
        cube.apply_move(ACTION_NAMES.index(normalize_token(tok)))
    return cube


def main():
    parser = argparse.ArgumentParser(description="DeepCube SOC Cube Solver")
    parser.add_argument("--scramble", type=str, required=True, help="Scramble sequence, e.g. \"U R2 F2 D'\"")
    parser.add_argument("--weights", type=str, default="deepcube_soc_checkpoint.pt", help="Path to checkpoint file")
    parser.add_argument("--sims", type=int, default=5000, help="Max MCTS simulations (fallback solver)")
    parser.add_argument("--beam-width", type=int, default=1024)
    parser.add_argument("--beam-depth", type=int, default=28)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading weights from {args.weights} on {device}...")
    model, meta = load_checkpoint(args.weights, device)
    if meta.get("iteration") is not None:
        print(f"Checkpoint: iteration {meta['iteration']}, curriculum K={meta.get('k')}")

    cube = parse_scramble_to_cube(args.scramble)
    print(f"Target Scramble: {args.scramble}")
    print(f"Initial Is Solved: {cube.is_solved()} (U-Center: {cube.u_center})")

    solver = DeepCubeMCTS(model, device, beam_width=args.beam_width, beam_depth=args.beam_depth)
    solution = solver.solve(cube, max_simulations=args.sims)

    if solution is not None:
        print("\n--- Solution Found ---")
        print(f"Method: {solver.last_method} | Move Count: {len(solution)}")
        print("Sequence: " + " ".join(solution))
        print(f"Replay check: {'OK (cube solved)' if replay_solves(cube, solution) else 'FAILED'}")
    else:
        print("\nFailed to find solution within simulation budget.")


if __name__ == "__main__":
    main()
