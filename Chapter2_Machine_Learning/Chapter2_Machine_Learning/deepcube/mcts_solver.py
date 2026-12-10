# deepcube/mcts_solver.py
"""
Hybrid solver for the SOC-Cube.

1) Batched neural beam search (fully vectorised, width 1024, configurable depth, default 28):
       score(s') = v(s') + prior_weight * log pi(a | s)          prior_weight = 0.3
   The *local* one-step log-prior guides move choice without the compounding penalty of a
   cumulative log-prob over deep horizons; the value head supplies the global ordering.
   Cycle-pruned (64-bit state hashing), same-face repeats skipped.

2) Fallback: cycle-pruned MCTS.  Q-values are distance-consistent (one step cost subtracted
   per level while backing up), only the max is stored (deterministic, non-adversarial),
   and states already expanded elsewhere in the tree are penalised to kill loops.
"""
import math
import time

import numpy as np
import torch

from deepcube.soc_env import (SOCCube, ACTION_NAMES, MOVE_FACE, expand_children,
                              is_solved_batch, slot_indices, hash_states)
from deepcube.model import indices_to_onehot

NUM_ACTIONS = 18
CYCLE_PENALTY = -50.0


def get_cube_key(cube):
    return cube.key()


def replay_solves(start_cube, move_names):
    c = start_cube.copy()
    c.apply_moves(move_names)
    return c.is_solved()


class SearchBudgetExceeded(Exception):
    pass


class MCTSNode:
    __slots__ = ("cube", "parent", "action_from_parent", "children", "N", "W", "L", "P", "is_expanded")

    def __init__(self, cube, parent=None, action_from_parent=None):
        self.cube = cube
        self.parent = parent
        self.action_from_parent = action_from_parent
        self.children = {}
        self.N = np.zeros(NUM_ACTIONS, dtype=np.int64)
        self.W = np.full(NUM_ACTIONS, -100.0, dtype=np.float32)
        self.L = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self.P = np.zeros(NUM_ACTIONS, dtype=np.float32)
        self.is_expanded = False


class DeepCubeMCTS:
    def __init__(self, model, device, c=2.5, nu=1.0, verbose=True,
                 beam_width=1024, beam_depth=28, prior_weight=0.3, eval_chunk=16384):
        self.model = model
        self.device = device
        self.c = c
        self.nu = nu
        self.verbose = verbose
        self.beam_width = beam_width
        self.beam_depth = beam_depth
        self.prior_weight = prior_weight
        self.eval_chunk = eval_chunk
        self.last_method = None
        self.deadline = None
        self.max_evaluations = None
        self.evaluated_states = 0
        self.last_reason = None

    def _check_budget(self, count=0):
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            self.last_reason = "time_budget"
            raise SearchBudgetExceeded()
        if self.max_evaluations is not None and self.evaluated_states + count > self.max_evaluations:
            self.last_reason = "evaluation_budget"
            raise SearchBudgetExceeded()

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _eval(self, idx):
        """idx: (N,21) active indices -> (v (N,), log_softmax policy (N,18)) as NumPy."""
        vs, lps = [], []
        for i in range(0, idx.shape[0], self.eval_chunk):
            self._check_budget(min(self.eval_chunk, idx.shape[0] - i))
            self.evaluated_states += min(self.eval_chunk, idx.shape[0] - i)
            x = indices_to_onehot(torch.from_numpy(idx[i:i + self.eval_chunk]).to(self.device))
            v, logits = self.model(x)
            vs.append(v.squeeze(1).float().cpu())
            lps.append(torch.log_softmax(logits.float(), dim=1).cpu())
        self._check_budget()
        return torch.cat(vs).numpy(), torch.cat(lps).numpy()

    # ------------------------------------------------------------------ #
    def solve(self, start_cube, max_simulations=5000, seconds=None, max_evaluations=None,
              beam_only=False):
        if seconds is not None and seconds <= 0:
            raise ValueError("seconds must be positive")
        if max_evaluations is not None and max_evaluations <= 0:
            raise ValueError("max_evaluations must be positive")
        self.deadline = None if seconds is None else time.perf_counter() + seconds
        self.max_evaluations = max_evaluations
        self.evaluated_states = 0
        self.last_reason = "search_exhausted"
        try:
            result = self._solve(start_cube, max_simulations, beam_only)
            self._check_budget()
            if result is not None:
                self.last_reason = "goal"
            return result
        except SearchBudgetExceeded:
            return None

    def _solve(self, start_cube, max_simulations, beam_only):
        self.last_method = None
        if start_cube.is_solved():
            self.last_method = "trivial"
            return []

        beam_path = self._neural_beam_search(start_cube, self.beam_width, self.beam_depth)
        if beam_path is not None:
            names = [ACTION_NAMES[a] for a in beam_path]
            if replay_solves(start_cube, names):
                self.last_method = "beam"
                if self.verbose:
                    print(f"Solved via Neural Beam Search! (Depth {len(names)})")
                return names
            if self.verbose:
                print("WARNING: beam solution failed replay verification; falling back to MCTS.")

        if beam_only:
            self.last_reason = "beam_exhausted"
            return None
        if self.verbose:
            print("Running MCTS tree search...")
        names = self._mcts(start_cube, max_simulations)
        if names is not None and replay_solves(start_cube, names):
            self.last_method = "mcts"
            return names
        return None

    # ------------------------------------------------------------------ #
    # 1) Vectorised neural beam search                                     #
    # ------------------------------------------------------------------ #
    def _neural_beam_search(self, start_cube, beam_width=1024, max_depth=28):
        c, ct, e, ef, uc = start_cube.arrays()
        visited = hash_states(c, ct, e, ef, uc)
        _, logp = self._eval(slot_indices(c, ct, e, ef, uc))          # root policy (1,18)
        last_face = np.array([-1], dtype=np.int64)
        history = []                                                  # per depth: (parent_idx, action)

        for depth in range(1, max_depth + 1):
            self._check_budget()
            cc, cct, ce, cef, cuc = expand_children(c, ct, e, ef, uc)  # (B,18,.)
            valid = MOVE_FACE[None, :] != last_face[:, None]           # (B,18)

            solved = is_solved_batch(cc, cct, ce, cef, cuc) & valid
            if solved.any():
                p, a = np.argwhere(solved)[0]
                return self._backtrack(history, int(p), int(a))

            pi, ai = np.nonzero(valid)
            fc, fct, fe, fef, fuc = cc[pi, ai], cct[pi, ai], ce[pi, ai], cef[pi, ai], cuc[pi, ai]

            h = hash_states(fc, fct, fe, fef, fuc)
            keep = np.nonzero(~np.isin(h, visited))[0]                 # cycle pruning vs. earlier beams
            if keep.size == 0:
                return None
            _, first = np.unique(h[keep], return_index=True)           # duplicates inside this level
            keep = keep[first]

            pi, ai, h = pi[keep], ai[keep], h[keep]
            fc, fct, fe, fef, fuc = fc[keep], fct[keep], fe[keep], fef[keep], fuc[keep]

            v, logp_child = self._eval(slot_indices(fc, fct, fe, fef, fuc))
            score = v + self.prior_weight * logp[pi, ai]               # v(s') + 0.3 * log pi(a|s)

            if score.size > beam_width:
                top = np.argpartition(-score, beam_width - 1)[:beam_width]
            else:
                top = np.arange(score.size)

            history.append((pi[top], ai[top]))
            visited = np.concatenate([visited, h[top]])
            c, ct, e, ef, uc = fc[top], fct[top], fe[top], fef[top], fuc[top]
            logp = logp_child[top]
            last_face = ai[top] // 3
        return None

    @staticmethod
    def _backtrack(history, parent, action):
        actions = [action]
        cur = parent
        for parent_idx, act in reversed(history):
            actions.append(int(act[cur]))
            cur = int(parent_idx[cur])
        actions.reverse()
        return actions

    # ------------------------------------------------------------------ #
    # 2) Cycle-pruned MCTS fallback                                        #
    # ------------------------------------------------------------------ #
    def _mcts(self, start_cube, max_simulations):
        root = MCTSNode(start_cube.copy())
        expanded_keys = {root.cube.key()}
        sol_node = self._expand_node(root, expanded_keys)
        if sol_node is not None:
            return self._extract_path(sol_node)

        for sim in range(max_simulations):
            self._check_budget()
            node = root
            path = []

            # tree policy descent
            while node.is_expanded and len(node.children) == NUM_ACTIONS:
                self._check_budget()
                sum_N = np.sum(node.N)
                U = self.c * node.P * (math.sqrt(max(1, sum_N)) / (1.0 + node.N))
                scores = (node.W - node.L) + U
                if node.action_from_parent is not None:
                    lf = node.action_from_parent // 3
                    scores[lf * 3: lf * 3 + 3] = -1e9
                action = int(np.argmax(scores))
                if scores[action] <= -1e8:
                    break
                node.L[action] += self.nu                              # virtual loss
                path.append((node, action))
                node = node.children[action]

            # leaf evaluation / expansion
            if not node.is_expanded:
                if node.cube.is_solved():
                    if self.verbose:
                        print(f"Goal reached at MCTS simulation {sim + 1}!")
                    return self._extract_path(node)
                k = node.cube.key()
                if k in expanded_keys:
                    val = CYCLE_PENALTY                                # transposition into a known state
                else:
                    expanded_keys.add(k)
                    sol_child = self._expand_node(node, expanded_keys)
                    if sol_child is not None:
                        if self.verbose:
                            print(f"Goal reached on child expansion at MCTS simulation {sim + 1}!")
                        return self._extract_path(sol_child)
                    val = float(np.max(node.W))
            else:
                val = CYCLE_PENALTY

            # distance-consistent backup: one step cost per level
            running_val = val
            for p_node, act in reversed(path):
                running_val -= 1.0
                p_node.L[act] -= self.nu
                p_node.N[act] += 1
                if running_val <= -40.0 and p_node.N[act] == 1:
                    p_node.W[act] = running_val
                elif running_val > p_node.W[act]:
                    p_node.W[act] = running_val

        if self.verbose:
            print("Max simulations reached without reaching solved state.")
        return None

    def _expand_node(self, node, expanded_keys):
        c, ct, e, ef, uc = (a[0] for a in expand_children(*node.cube.arrays()))   # (18,.)
        solved = is_solved_batch(c, ct, e, ef, uc)
        for a in range(NUM_ACTIONS):
            node.children[a] = MCTSNode(SOCCube.from_arrays(c[a], ct[a], e[a], ef[a], uc[a]),
                                        parent=node, action_from_parent=a)
        if solved.any():
            return node.children[int(np.argmax(solved))]

        hashes = hash_states(c, ct, e, ef, uc)
        dup = np.array([int(h) in expanded_keys for h in hashes], dtype=bool)

        r_c, r_ct, r_e, r_ef, r_uc = node.cube.arrays()
        idx = np.concatenate([slot_indices(r_c, r_ct, r_e, r_ef, r_uc),
                              slot_indices(c, ct, e, ef, uc)], axis=0)             # (19,21)
        v, logp = self._eval(idx)

        node.P = np.exp(logp[0]).astype(np.float32)
        node.W = (-1.0 + v[1:]).astype(np.float32)
        node.W[dup] = CYCLE_PENALTY                                    # immediate cycles into the tree
        if node.action_from_parent is not None:                        # same-face moves are never selectable
            lf = node.action_from_parent // 3
            node.W[lf * 3: lf * 3 + 3] = -100.0                        # keep them out of the leaf max too
        node.is_expanded = True
        return None

    @staticmethod
    def _extract_path(goal_node):
        path = []
        cur = goal_node
        while cur.parent is not None:
            path.append(ACTION_NAMES[cur.action_from_parent])
            cur = cur.parent
        path.reverse()
        return path
