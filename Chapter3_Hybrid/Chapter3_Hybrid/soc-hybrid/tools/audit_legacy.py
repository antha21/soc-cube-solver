"""Reproduce the legacy corner-PDB counterexample without trusting its semantics."""
import argparse
import json
import math
import numpy as np
from deepcube.soc_env import SOCCube, ACTION_NAMES


def corner_id(cube):
    p = cube.corners
    rank = sum(sum(p[j] < p[i] for j in range(i+1, 8))*math.factorial(7-i)
               for i in range(8))
    twist = 0
    for value in cube.corner_twist[:7]:
        twist = 3*twist + int(value)
    return (int(rank)*2187 + twist)*4 + cube.u_center


def main():
    p = argparse.ArgumentParser()
    p.add_argument("corner_pdb")
    args = p.parse_args()
    data = np.memmap(args.corner_pdb, dtype=np.uint8, mode="r")
    if len(data) not in (352719360//2, 352719360//2+1):
        raise ValueError("Unexpected file size")
    rows = []
    for a in range(18):
        i = corner_id(SOCCube().apply_moves([a]))
        stored = int(data[i//2] >> (4*(i%2))) & 15
        rows.append(dict(move=ACTION_NAMES[a], full_distance=1,
                         legacy_corner_value=stored, admissible_on_this_state=stored <= 1))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
