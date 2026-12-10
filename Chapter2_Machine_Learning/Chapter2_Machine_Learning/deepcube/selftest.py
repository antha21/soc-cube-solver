# deepcube/selftest.py   --   python -m deepcube.selftest
"""
Regression tests (CPU, ~10 s):
  A. SOC env group theory (identities, element orders, invariants, 3D-sticker cross-check)
  B. Vectorised ADI data generation == sequential env
  C. ADI targets (solved-child / solved-parent handling) and curriculum schedule
  D. Solver machinery (beam search backtracking + MCTS) with an *untrained* net
"""
import random
import sys

import numpy as np
import torch

from deepcube.soc_env import (SOCCube, ACTION_NAMES, ENV_VERSION, INVERSE_MOVE, MOVE_FACE,
                              CORNER_TWIST, EDGE_FLIP)

FAILS = []


def check(name, cond, extra=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        FAILS.append(name)


def run(seq):
    c = SOCCube()
    c.apply_moves(seq.split())
    return c


def cubie_solved(c):
    return (np.array_equal(c.corners, np.arange(8)) and np.array_equal(c.edges, np.arange(12))
            and not c.corner_twist.any() and not c.edge_flip.any())


def order(seq, cubie_only=True, limit=3000):
    c = SOCCube()
    toks = seq.split()
    for n in range(1, limit + 1):
        c.apply_moves(toks)
        if (cubie_solved(c) if cubie_only else c.is_solved()):
            return n
    return None


# ---- independent 3D sticker simulator (no cubie tables shared with soc_env) ---------------
_AX = {'U': (0, 1, 0), 'D': (0, -1, 0), 'R': (1, 0, 0), 'L': (-1, 0, 0), 'F': (0, 0, 1), 'B': (0, 0, -1)}
_CORN = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB']
_EDGE = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR']


def _pos(name):
    return tuple(sum(_AX[c][i] for c in name) for i in range(3))


def _rot_cw(v, axis, k):
    v, a = np.array(v), np.array(axis)
    for _ in range(k):
        v = np.cross(a, v) + a * np.dot(a, v)          # -90 deg about outward normal = clockwise
    return tuple(int(x) for x in v)


def _solved_stickers():
    return [[_pos(n), _AX[c], c] for n in _CORN + _EDGE for c in n]


def _turn(S, face, k):
    ax = _AX[face]
    for s in S:
        if np.dot(s[0], ax) == 1:
            s[0], s[1] = _rot_cw(s[0], ax, k), _rot_cw(s[1], ax, k)


def _to_cubie(S):
    co, ct, ed, ef = np.zeros(8, int), np.zeros(8, int), np.zeros(12, int), np.zeros(12, int)
    for si, n in enumerate(_CORN):
        st = [s for s in S if s[0] == _pos(n)]
        cols = frozenset(s[2] for s in st)
        co[si] = [i for i, m in enumerate(_CORN) if frozenset(m) == cols][0]
        for i, f in enumerate(n):
            if [t for t in st if t[1] == _AX[f]][0][2] in 'UD':
                ct[si] = i
    for si, n in enumerate(_EDGE):
        st = [s for s in S if s[0] == _pos(n)]
        cols = frozenset(s[2] for s in st)
        pid = [i for i, m in enumerate(_EDGE) if frozenset(m) == cols][0]
        ed[si] = pid
        ef[si] = 0 if [t for t in st if t[1] == _AX[n[0]]][0][2] == _EDGE[pid][0] else 1
    return co, ct, ed, ef


def test_env():
    print("A. SOC env")
    check("ENV_VERSION is 2", ENV_VERSION == 2)
    faces = "UDLRFB"
    check("X^4 == solved for all 6 faces (CW and CCW)",
          all(run(" ".join([f] * 4)).is_solved() and run(" ".join([f + "'"] * 4)).is_solved() for f in faces))
    check("X X' and X2 X2 == solved",
          all(run(f"{f} {f}'").is_solved() and run(f"{f}2 {f}2").is_solved() for f in faces))
    check("(U R U' R')^6 == solved", run("U R U' R' " * 6).is_solved())
    check("INVERSE_MOVE is an involution inverting every move",
          all(SOCCube().apply_moves([m, INVERSE_MOVE[m]]).is_solved() for m in range(18)))
    # element orders on the real cube; includes pairs of TWISTING faces (the v1 bug hid there)
    adj = ["UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB", "FR", "FL", "BL", "BR"]
    bad = {p: order(f"{p[0]} {p[1]}") for p in adj if order(f"{p[0]} {p[1]}") != 105}
    check("all 12 adjacent face pairs have order 105", not bad, str(bad))
    check("opposite faces commute", all(order(f"{a} {b}") == 4 for a, b in ("UD", "LR", "FB")))
    check("order(R U')=63, order(R2 U2)=6, order(F R U R' U' F')=6",
          (order("R U'"), order("R2 U2"), order("F R U R' U' F'")) == (63, 6, 6))

    rng = random.Random(7)
    inv_ok = True
    mism = 0
    for _ in range(300):
        c, S = SOCCube(), _solved_stickers()
        for _ in range(rng.randint(1, 30)):
            m = rng.randint(0, 17)
            c.apply_move(m)
            _turn(S, faces[m // 3], (1, 2, 3)[m % 3])
        co, ct, ed, ef = _to_cubie(S)
        mism += not (np.array_equal(co, c.corners) and np.array_equal(ct, c.corner_twist)
                     and np.array_equal(ed, c.edges) and np.array_equal(ef, c.edge_flip))
        inv_ok &= (c.corner_twist.sum() % 3 == 0) and (c.edge_flip.sum() % 2 == 0)
    check("matches independent 3D sticker simulation on 300 random walks", mism == 0, f"(mismatches={mism})")
    check("twist-sum % 3 == 0 and flip-sum % 2 == 0 invariants hold", inv_ok)
    c = run("U R U' R' U R U' R'")
    check("double commutator leaves U-centre at 0 but cube unsolved", c.u_center == 0 and not c.is_solved())
    check("U-centre is Z4: U^k -> k mod 4 and only U moves touch it",
          [run(" ".join(["U"] * k)).u_center for k in range(5)] == [0, 1, 2, 3, 0]
          and all(run(f).u_center == 0 for f in ("D", "L", "R", "F", "B", "F2", "B'")))
    inv = run("R U R'")
    inv.apply_moves(["R", "U'", "R'"])
    check("conjugation a b a^-1 then inverse returns home (composition is a group action)", inv.is_solved())


def test_datagen():
    print("B. vectorised ADI data generation")
    from deepcube.adi_train import generate_adi_trajectories_vec
    from deepcube.soc_env import encode_states
    rng = np.random.default_rng(0)
    st, ch, d, solved, psolved = generate_adi_trajectories_vec(32, 6, rng=rng, device=torch.device("cpu"))
    check("shapes", st.shape == (192, 484) and ch.shape == (192, 18, 484) and d.shape == (192, 1)
          and solved.shape == (192, 18))
    check("exactly 21 active entries per encoded state", bool((st.sum(1) == 21).all() and (ch.sum(2) == 21).all()))
    # reconstruct a parent from its encoding, apply all 18 moves sequentially, compare to vectorised children
    ok = True
    for row in (0, 17, 100, 191):
        idx = torch.nonzero(st[row]).squeeze(1).numpy()
        c = SOCCube()
        c.corners = ((idx[:8] - np.arange(8) * 24) // 3).astype(np.int64)
        c.corner_twist = ((idx[:8] - np.arange(8) * 24) % 3).astype(np.int64)
        c.edges = ((idx[8:20] - 192 - np.arange(12) * 24) // 2).astype(np.int64)
        c.edge_flip = ((idx[8:20] - 192 - np.arange(12) * 24) % 2).astype(np.int64)
        c.u_center = int(idx[20] - 480)
        for a in range(18):
            n = c.copy()
            n.apply_move(a)
            ok &= bool(np.array_equal(n.get_state_vector(), ch[row, a].numpy()))
            ok &= bool(solved[row, a]) == n.is_solved()
    check("children == sequential apply_move for sampled rows (incl. solved mask)", ok)
    check("depth-1 parents each have exactly one solved child (the inverse move)",
          bool((solved[:32].sum(1) == 1).all()))
    check("no consecutive same-face moves: depth labels are 1..K", sorted(set(d.squeeze(1).tolist())) == [1., 2., 3., 4., 5., 6.])


def test_targets_and_curriculum():
    print("C. targets + curriculum")
    from deepcube.adi_train import compute_targets, curriculum_k
    from deepcube.model import DeepCubeSOCNet
    net = DeepCubeSOCNet(hidden1=32, hidden2=16, head_dim=8).eval()
    v, _ = net(torch.zeros(3, 484))
    check("pessimistic init: untrained value == -14 everywhere", bool(torch.allclose(v, torch.full_like(v, -14.0))))
    children = torch.zeros(3, 18, 484)
    solved = torch.zeros(3, 18, dtype=torch.bool)
    solved[0, 5] = True                      # row 0: has a solved child
    psolved = torch.tensor([False, False, True])
    y_v, y_a = compute_targets(net, children, solved, psolved)
    check("solved child -> target -1 and policy points at it", float(y_v[0]) == -1.0 and int(y_a[0]) == 5)
    check("no solved child under pessimistic net -> -15", abs(float(y_v[1]) + 15.0) < 1e-5)
    check("solved parent -> target 0", float(y_v[2]) == 0.0)
    ks = [curriculum_k(i, 3000, 2, 14) for i in range(1, 3001)]
    check("curriculum reaches K=14 well before the end and stays there",
          ks[0] == 2 and max(ks) == 14 and ks.index(14) < 2400 and ks[-1] == 14,
          f"(K=14 first reached at iteration {ks.index(14) + 1} of 3000)")
    check("curriculum is monotone", all(a <= b for a, b in zip(ks, ks[1:])))


def test_solver():
    print("D. solver machinery (untrained net: only brute-force breadth can succeed)")
    from deepcube.model import DeepCubeSOCNet
    from deepcube.mcts_solver import DeepCubeMCTS, replay_solves
    torch.manual_seed(0)
    net = DeepCubeSOCNet(hidden1=64, hidden2=32, head_dim=16).eval()
    dev = torch.device("cpu")
    solver = DeepCubeMCTS(net, dev, verbose=False, beam_width=6000, beam_depth=4)
    rng = random.Random(5)
    ok, lens = True, []
    for depth in (1, 2, 3):
        for _ in range(3):
            c = SOCCube()
            last = -1
            for _ in range(depth):
                m = rng.choice([m for m in range(18) if m // 3 != last])
                last = m // 3
                c.apply_move(m)
            sol = solver.solve(c, max_simulations=0)
            good = sol is not None and replay_solves(c, sol) and len(sol) <= depth
            ok &= good
            lens.append((depth, len(sol) if sol else None))
    check("beam search (wide) finds verified optimal-length solutions up to depth 3", ok, str(lens))
    c = SOCCube().apply_moves(["F", "R'"])
    s2 = DeepCubeMCTS(net, dev, verbose=False, beam_width=1, beam_depth=1)       # beam can't solve; force MCTS
    sol = s2.solve(c, max_simulations=400)
    check("MCTS fallback solves a 2-move scramble and result replays", sol is not None and replay_solves(c, sol),
          f"(method={s2.last_method}, sol={sol})")
    check("already-solved cube -> empty solution", solver.solve(SOCCube()) == [])


def main():
    test_env()
    test_datagen()
    test_targets_and_curriculum()
    test_solver()
    print("\nALL TESTS PASSED" if not FAILS else f"\nFAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
