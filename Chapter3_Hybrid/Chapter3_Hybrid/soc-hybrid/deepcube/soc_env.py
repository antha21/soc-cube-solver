# deepcube/soc_env.py
"""
SOC-Cube environment: 3x3x3 cubie group  x  Z_4 orientation of the U-face centre.

Conventions (identical to Kociemba's cubie level, verified against an independent
3D sticker simulation in deepcube/selftest.py):

  Corners: 0:URF 1:UFL 2:ULB 3:UBR 4:DFR 5:DLF 6:DBL 7:DRB
  Edges  : 0:UR 1:UF 2:UL 3:UB 4:DR 5:DF 6:DL 7:DB 8:FR 9:FL 10:BL 11:BR
  corner twist: index (0,1,2) of the U/D sticker in the slot's clockwise facelet order
  edge flip   : 1 for F/B quarter turns (and only those), 0 otherwise

Move composition is destination-gather:   new[dst] = old[perm[dst]]
and orientations accumulate:               new_tw[dst] = old_tw[perm[dst]] + move_tw[dst]

ENV_VERSION history
  1 : original upload. BUG: B-face corner twists had the opposite sign convention to
      L/R/F, so e.g. (B L) had order 35 instead of 105 -> not a real cube.
  2 : twist tables for L, R, F corrected (B unchanged).  Checkpoints from v1 are invalid.
"""
import numpy as np

ENV_VERSION = 2

ACTION_NAMES = [
    "U", "U2", "U'",
    "D", "D2", "D'",
    "L", "L2", "L'",
    "R", "R2", "R'",
    "F", "F2", "F'",
    "B", "B2", "B'",
]
NUM_ACTIONS = 18
MOVE_FACE = np.arange(NUM_ACTIONS, dtype=np.int64) // 3          # 0:U 1:D 2:L 3:R 4:F 5:B


def _generate_tables():
    cp = np.zeros((18, 8), dtype=np.int64)
    ct = np.zeros((18, 8), dtype=np.int64)
    ep = np.zeros((18, 12), dtype=np.int64)
    ef = np.zeros((18, 12), dtype=np.int64)
    cd = np.zeros(18, dtype=np.int64)

    # (corner cycle src->dst, corner twist added at dst, edge cycle src->dst,
    #  edge flip added at dst, U-centre quarter-turn shift)
    face_defs = [
        # U
        ([(0, 3), (3, 2), (2, 1), (1, 0)], [0, 0, 0, 0],
         [(0, 3), (3, 2), (2, 1), (1, 0)], [0, 0, 0, 0], 1),
        # D
        ([(4, 5), (5, 6), (6, 7), (7, 4)], [0, 0, 0, 0],
         [(4, 5), (5, 6), (6, 7), (7, 4)], [0, 0, 0, 0], 0),
        # L   (v2: twists were [1,2,1,2] in v1)
        ([(1, 2), (2, 6), (6, 5), (5, 1)], [2, 1, 2, 1],
         [(2, 10), (10, 6), (6, 9), (9, 2)], [0, 0, 0, 0], 0),
        # R   (v2: twists were [2,1,2,1] in v1)
        ([(0, 4), (4, 7), (7, 3), (3, 0)], [1, 2, 1, 2],
         [(0, 8), (8, 4), (4, 11), (11, 0)], [0, 0, 0, 0], 0),
        # F   (v2: twists were [1,2,1,2] in v1)
        ([(0, 1), (1, 5), (5, 4), (4, 0)], [2, 1, 2, 1],
         [(1, 9), (9, 5), (5, 8), (8, 1)], [1, 1, 1, 1], 0),
        # B   (unchanged)
        ([(3, 7), (7, 6), (6, 2), (2, 3)], [1, 2, 1, 2],
         [(3, 11), (11, 7), (7, 10), (10, 3)], [1, 1, 1, 1], 0),
    ]

    for face in range(6):
        c_perm = np.arange(8, dtype=np.int64)
        c_tw = np.zeros(8, dtype=np.int64)
        e_perm = np.arange(12, dtype=np.int64)
        e_fl = np.zeros(12, dtype=np.int64)

        cc, ctw, ec, efl, u_shift = face_defs[face]
        for i, (src, dst) in enumerate(cc):
            c_perm[dst] = src
            c_tw[dst] = ctw[i]
        for i, (src, dst) in enumerate(ec):
            e_perm[dst] = src
            e_fl[dst] = efl[i]

        # quarter turn clockwise
        i0 = face * 3
        cp[i0], ct[i0], ep[i0], ef[i0], cd[i0] = c_perm, c_tw, e_perm, e_fl, u_shift

        # half turn  (CW o CW)
        i1 = face * 3 + 1
        for d in range(8):
            s = c_perm[d]
            cp[i1, d] = c_perm[s]
            ct[i1, d] = (c_tw[d] + c_tw[s]) % 3
        for d in range(12):
            s = e_perm[d]
            ep[i1, d] = e_perm[s]
            ef[i1, d] = (e_fl[d] + e_fl[s]) % 2
        cd[i1] = (2 * u_shift) % 4

        # quarter turn counter-clockwise (inverse of CW)
        i2 = face * 3 + 2
        for d in range(8):
            s = c_perm[d]
            cp[i2, s] = d
            ct[i2, s] = (3 - c_tw[d]) % 3
        for d in range(12):
            s = e_perm[d]
            ep[i2, s] = d
            ef[i2, s] = e_fl[d]
        cd[i2] = (4 - u_shift) % 4

    return cp, ct, ep, ef, cd


CORNER_PERM, CORNER_TWIST, EDGE_PERM, EDGE_FLIP, CENTER_DELTA = _generate_tables()

# inverse move index (U<->U', U2<->U2, ...)
INVERSE_MOVE = np.array([f * 3 + (0, 1, 2)[::-1][m] for f in range(6) for m in range(3)], dtype=np.int64)

STATE_DIM = 484                      # 8*24 corner slots + 12*24 edge slots + 4 centre states
_CORNER_SLOT_OFFSET = np.arange(8, dtype=np.int64) * 24
_EDGE_SLOT_OFFSET = 192 + np.arange(12, dtype=np.int64) * 24
_SOLVED_CORNERS = np.arange(8)
_SOLVED_EDGES = np.arange(12)


# --------------------------------------------------------------------------- #
# Vectorised helpers shared by training and the solvers                        #
# state = (corners[...,8], c_twist[...,8], edges[...,12], e_flip[...,12], u_center[...])
# --------------------------------------------------------------------------- #
def expand_children(corners, c_twist, edges, e_flip, u_center):
    """All 18 children of B states in one shot. Inputs (B,.); outputs (B,18,.)."""
    c = corners[:, CORNER_PERM]
    ct = (c_twist[:, CORNER_PERM] + CORNER_TWIST[None]) % 3
    e = edges[:, EDGE_PERM]
    ef = (e_flip[:, EDGE_PERM] + EDGE_FLIP[None]) % 2
    uc = (u_center[:, None] + CENTER_DELTA[None]) % 4
    return c, ct, e, ef, uc


def is_solved_batch(corners, c_twist, edges, e_flip, u_center):
    return ((u_center == 0)
            & ~np.any(c_twist, axis=-1)
            & ~np.any(e_flip, axis=-1)
            & np.all(corners == _SOLVED_CORNERS, axis=-1)
            & np.all(edges == _SOLVED_EDGES, axis=-1))


def slot_indices(corners, c_twist, edges, e_flip, u_center):
    """(N,21) int64 positions of the 21 active entries of the 484-d one-hot encoding."""
    N = corners.shape[0]
    idx = np.empty((N, 21), dtype=np.int64)
    idx[:, :8] = _CORNER_SLOT_OFFSET + corners.astype(np.int64) * 3 + c_twist
    idx[:, 8:20] = _EDGE_SLOT_OFFSET + edges.astype(np.int64) * 2 + e_flip
    idx[:, 20] = 480 + u_center.astype(np.int64)
    return idx


def encode_states(corners, c_twist, edges, e_flip, u_center):
    """Dense float32 (N,484) one-hot encoding (NumPy)."""
    idx = slot_indices(corners, c_twist, edges, e_flip, u_center)
    vecs = np.zeros((idx.shape[0], STATE_DIM), dtype=np.float32)
    vecs[np.arange(idx.shape[0])[:, None], idx] = 1.0
    return vecs


_HASH_MULT = np.random.default_rng(12345).integers(
    1, 2**63, size=21, dtype=np.uint64) | np.uint64(1)


def hash_states(corners, c_twist, edges, e_flip, u_center):
    """64-bit state hash (collision probability ~N^2/2^64: negligible at our scales)."""
    idx = slot_indices(corners, c_twist, edges, e_flip, u_center).astype(np.uint64)
    with np.errstate(over="ignore"):
        return (idx * _HASH_MULT).sum(axis=1, dtype=np.uint64)


class SOCCube:
    def __init__(self):
        self.reset()

    def reset(self):
        self.corners = np.arange(8, dtype=np.int64)
        self.corner_twist = np.zeros(8, dtype=np.int64)
        self.edges = np.arange(12, dtype=np.int64)
        self.edge_flip = np.zeros(12, dtype=np.int64)
        self.u_center = 0
        return self.get_state_vector()

    @classmethod
    def from_arrays(cls, corners, c_twist, edges, e_flip, u_center):
        c = cls.__new__(cls)
        c.corners = np.asarray(corners, dtype=np.int64).copy()
        c.corner_twist = np.asarray(c_twist, dtype=np.int64).copy()
        c.edges = np.asarray(edges, dtype=np.int64).copy()
        c.edge_flip = np.asarray(e_flip, dtype=np.int64).copy()
        c.u_center = int(u_center)
        return c

    def arrays(self):
        return (self.corners[None], self.corner_twist[None], self.edges[None],
                self.edge_flip[None], np.array([self.u_center], dtype=np.int64))

    def copy(self):
        return SOCCube.from_arrays(self.corners, self.corner_twist, self.edges,
                                   self.edge_flip, self.u_center)

    def is_solved(self):
        return (self.u_center == 0 and
                not self.corner_twist.any() and
                not self.edge_flip.any() and
                np.array_equal(self.corners, _SOLVED_CORNERS) and
                np.array_equal(self.edges, _SOLVED_EDGES))

    def apply_move(self, move_idx):
        m_cp = CORNER_PERM[move_idx]
        self.corners = self.corners[m_cp]
        self.corner_twist = (self.corner_twist[m_cp] + CORNER_TWIST[move_idx]) % 3

        m_ep = EDGE_PERM[move_idx]
        self.edges = self.edges[m_ep]
        self.edge_flip = (self.edge_flip[m_ep] + EDGE_FLIP[move_idx]) % 2

        self.u_center = int((self.u_center + CENTER_DELTA[move_idx]) % 4)

    def apply_moves(self, moves):
        """moves: iterable of action indices or action-name strings."""
        for m in moves:
            self.apply_move(ACTION_NAMES.index(m) if isinstance(m, str) else int(m))
        return self

    def get_state_vector(self):
        return encode_states(*self.arrays())[0]

    def key(self):
        return int(hash_states(*self.arrays())[0])
