from dataclasses import dataclass, asdict
import heapq
import math
import time
import numpy as np
from .engine import batch


@dataclass
class Evaluation:
    exact: np.ndarray
    lower_bound: np.ndarray
    distance: np.ndarray
    policy: np.ndarray


class HybridEvaluator:
    def __init__(self, engine, guide=None):
        self.engine, self.guide = engine, guide
        self.exact_hits = self.neural_states = 0

    def evaluate(self, states, *, native=None):
        states = batch(states)
        native = self.engine.evaluate(states) if native is None else native
        exact, lb = native[:, 0], native[:, 1]
        estimate = lb.astype(np.float32)
        policy = np.full((len(states), 18), 1/18, dtype=np.float32)
        missing = np.flatnonzero(exact < 0)
        self.exact_hits += int(np.count_nonzero(exact >= 0))
        if len(missing) and self.guide is not None:
            value, prior = self.guide(states[missing])
            value, prior = np.asarray(value), np.asarray(prior)
            if (value.shape != (len(missing),) or prior.shape != (len(missing), 18)
                or not np.all(np.isfinite(value)) or not np.all(np.isfinite(prior))
                or np.any(prior < 0) or np.any(prior.sum(axis=1) <= 0)):
                raise ValueError("Neural guide must return finite values and nonnegative nonzero priors")
            # v is negative cost-to-go, not distance. This estimate is NOT admissible.
            estimate[missing] = np.maximum(lb[missing], np.clip(-value, 0, 1000))
            policy[missing] = prior / prior.sum(axis=1, keepdims=True)
            self.neural_states += len(missing)
        return Evaluation(exact, lb, estimate, policy)


@dataclass
class Result:
    status: str
    moves: list[int] | None
    optimal: bool = False
    expanded: int = 0
    generated: int = 0
    elapsed: float = 0.0
    method: str = "guided"
    records: int = 0
    peak_open: int = 0
    heap_compactions: int = 0
    def as_dict(self):
        return asdict(self)


class HybridSolver:
    """Batched weighted best-first + periodic admissible queue; no beam truncation.

    Guided results are feasible, not optimal. Use solve_optimal for certification.
    Limits stop search explicitly, never silently discard the frontier.
    """
    def __init__(self, evaluator, weight=1.5, batch_size=64, anchor_every=8, policy_weight=0.2):
        if (not math.isfinite(weight) or weight < 1 or batch_size < 1 or anchor_every < 1
            or not math.isfinite(policy_weight) or policy_weight < 0):
            raise ValueError("Invalid search configuration")
        self.evaluator = evaluator
        self.engine = evaluator.engine
        self.weight, self.batch_size, self.anchor_every = weight, batch_size, anchor_every
        self.policy_weight = policy_weight

    def verify(self, state, moves):
        from deepcube.soc_env import SOCCube
        s = state[0]
        cube = SOCCube.from_arrays(s[:8], s[8:16], s[16:28], s[28:40], s[40])
        cube.apply_moves(moves)
        if not cube.is_solved():
            raise RuntimeError("Solution replay failed")

    def solve_optimal(self, state, max_depth=30, max_nodes=1_000_000, seconds=30):
        state = batch(state)
        t0 = time.monotonic()
        out = self.engine.ida(state, max_depth=max_depth, max_nodes=max_nodes, seconds=seconds)
        found = out["status"] == "solved"
        if found:
            self.verify(state, out["moves"])
        return Result(out["status"], out["moves"] if found else None, found,
                      out["nodes"], elapsed=time.monotonic()-t0, method="native_ida")

    def solve(self, state, max_expansions=100_000, max_records=1_000_000, seconds=30):
        state = batch(state)
        if len(state) != 1 or max_expansions < 1 or max_records < 1 or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Expected one state and positive finite budgets")
        t0 = time.monotonic()
        # Native lookup precedes model invocation, including at the root.
        root_eval = self.evaluator.evaluate(state)
        if root_eval.exact[0] >= 0:
            path = self.engine.suffix(state)
            self.verify(state, path)
            return Result("solved", path, True, elapsed=time.monotonic()-t0, method="exact_cache")
        # Records are immutable; reopening creates a new record to preserve ancestry.
        root_key = state[0].tobytes()
        records = [(root_key, 0, -1, -1, root_eval.policy[0].tobytes())]
        best = {root_key: (0, 0)}
        opened = {0}
        guided, anchor = [], []
        heapq.heappush(guided, (self.weight*float(root_eval.distance[0]), 0., 0))
        heapq.heappush(anchor, (int(root_eval.lower_bound[0]), 0))
        expanded = generated = rounds = compactions = 0
        peak_open = 1

        def path_to(index):
            moves = []
            while records[index][2] >= 0:
                moves.append(records[index][3])
                index = records[index][2]
            return moves[::-1]

        def finish(status, path=None):
            if path is not None:
                self.verify(state, path)
            return Result(status, path, False, expanded, generated, time.monotonic()-t0,
                          records=len(records), peak_open=peak_open, heap_compactions=compactions)

        while opened:
            if time.monotonic()-t0 >= seconds:
                return finish("time_budget")
            if expanded >= max_expansions:
                return finish("expansion_budget")
            queue = anchor if rounds % self.anchor_every == 0 else guided
            rounds += 1
            selected = []
            while queue and len(selected) < min(self.batch_size, max_expansions-expanded):
                index = heapq.heappop(queue)[-1]
                if index not in opened:
                    continue
                opened.remove(index)
                s, g, _, _, _ = records[index]
                if best[s] != (g, index):
                    continue
                selected.append(index)
            if not selected:
                continue
            children = self.engine.expand(np.stack([np.frombuffer(records[i][0], dtype=np.uint8) for i in selected]))
            expanded += len(selected)
            candidates = {}
            for j, parent in enumerate(selected):
                key_parent, g, previous, previous_action, policy_bytes = records[parent]
                policy = np.frombuffer(policy_bytes, dtype=np.float32)
                # Only ancestry is needed after expansion; release its policy payload.
                records[parent] = (key_parent, g, previous, previous_action, None)
                for a in range(18):
                    s = children[j, a]
                    key = s.tobytes()
                    # Full bytes are compared, never just a 64-bit hash.
                    if best.get(key, (math.inf,))[0] <= g+1:
                        continue
                    old = candidates.get(key)
                    if old is None or g+1 < old[1]:
                        candidates[key] = (s, g+1, parent, a, float(policy[a]))
            if not candidates:
                continue
            pending = list(candidates.items())
            generated += len(pending)
            states = np.stack([entry[0] for _, entry in pending])
            # A small pending batch may already meet the exact cache. Check before
            # refusing admission, and never spend neural inference on an overflow batch.
            native = self.engine.evaluate(states)
            local_hits = np.flatnonzero(native[:, 0] >= 0)
            if len(local_hits):
                self.evaluator.exact_hits += len(local_hits)
                j = min(local_hits, key=lambda j: pending[j][1][1]+int(native[j, 0]))
                s, _, parent, action, _ = pending[j][1]
                return finish("solved", path_to(parent)+[action]+self.engine.suffix(s[None]))
            if len(records)+len(pending) > max_records:
                return finish("memory_budget")
            ev = self.evaluator.evaluate(states, native=native)
            # A local meet yields a verified full solution, not a claim about prefix optimality.
            hits = np.flatnonzero(ev.exact >= 0)
            if len(hits):
                j = min(hits, key=lambda j: pending[j][1][1]+int(ev.exact[j]))
                s, _, parent, action, _ = pending[j][1]
                return finish("solved", path_to(parent)+[action]+self.engine.suffix(s[None]))
            for j, (key, (s, g, parent, action, prior)) in enumerate(pending):
                index = len(records)
                records.append((key, g, parent, action, ev.policy[j].tobytes()))
                if key in best:
                    opened.discard(best[key][1])
                best[key] = (g, index)
                opened.add(index)
                # A finite local policy penalty changes ordering but never removes an action.
                score = g+self.weight*float(ev.distance[j])-self.policy_weight*math.log(max(prior, 1e-12))
                heapq.heappush(guided, (score, -prior, index))
                heapq.heappush(anchor, (g+int(ev.lower_bound[j]), index))
            peak_open = max(peak_open, len(opened))
            # Remove only stale heap entries; every live branch remains searchable.
            if max(len(guided), len(anchor)) > 2*len(opened)+1024:
                guided[:] = [item for item in guided if item[-1] in opened]
                anchor[:] = [item for item in anchor if item[-1] in opened]
                heapq.heapify(guided)
                heapq.heapify(anchor)
                compactions += 1
        return finish("frontier_exhausted")
