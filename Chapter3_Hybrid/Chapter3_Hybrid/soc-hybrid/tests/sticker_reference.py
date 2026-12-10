# Independent geometric simulator copied from supplied selftest.py.
import numpy as np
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

