import os
from collections import deque
from pathlib import Path
import numpy as np
import pytest
from deepcube.soc_env import SOCCube, INVERSE_MOVE, expand_children
from soc_hybrid import Engine, pack, HybridEvaluator, HybridSolver, TorchGuide
from soc_hybrid import _native


@pytest.fixture(scope="module")
def engine():
    return Engine(radius=3)


def test_all_moves_and_random_walks(engine):
    rng = np.random.default_rng(14)
    cube = SOCCube()
    for _ in range(500):
        state = pack(cube)
        native = engine.expand(state)[0]
        py = expand_children(*cube.arrays())
        for a in range(18):
            expected = np.concatenate([py[0][0,a], py[1][0,a], py[2][0,a], py[3][0,a], [py[4][0,a]]])
            np.testing.assert_array_equal(native[a], expected)
        cube.apply_move(int(rng.integers(18)))


def test_exact_against_independent_python_bfs(engine):
    root = SOCCube()
    seen = {pack(root).tobytes(): (root, 0)}
    queue = deque([root])
    while queue:
        cube = queue.popleft()
        d = seen[pack(cube).tobytes()][1]
        if d == 2:
            continue
        for a in range(18):
            child = cube.copy().apply_moves([a])
            key = pack(child).tobytes()
            if key not in seen:
                seen[key] = (child, d+1)
                queue.append(child)
    states = np.concatenate([pack(c) for c, d in seen.values()])
    result = engine.evaluate(states)
    assert result[:,0].tolist() == [d for c, d in seen.values()]
    for c, d in seen.values():
        tail = engine.suffix(pack(c))
        assert len(tail) == d
        assert c.copy().apply_moves(tail).is_solved()


def test_inverse_and_center(engine):
    for a in range(18):
        assert SOCCube().apply_moves([a, INVERSE_MOVE[a]]).is_solved()
    center = SOCCube()
    center.u_center = 1
    assert engine.evaluate(pack(center))[0,0] == -1
    assert engine.evaluate(pack(center))[0,1] >= 4


def test_no_neural_call_on_exact(engine):
    def forbidden(_):
        raise AssertionError("Exact states must bypass guide")
    ev = HybridEvaluator(engine, forbidden)
    result = HybridSolver(ev).solve(pack(SOCCube().apply_moves([0,9])))
    assert result.status == "solved" and result.optimal
    assert ev.neural_states == 0
    # Even an unavailable checkpoint is never opened for local states.
    guide = TorchGuide("DOES_NOT_EXIST.pt")
    HybridEvaluator(engine, guide).evaluate(pack(SOCCube()))
    assert guide.model is None


def test_mixed_routing_and_value_sign(engine):
    deep = SOCCube().apply_moves([0,9,12,3,6,15,0])
    assert engine.evaluate(pack(deep))[0,0] == -1
    def guide(states):
        assert len(states) == 1
        return np.array([-14.]), np.ones((1,18))
    ev = HybridEvaluator(engine, guide).evaluate(np.concatenate([pack(SOCCube()), pack(deep)]))
    assert ev.distance.tolist() == [0,14]
    assert ev.exact.tolist() == [0,-1]
    np.testing.assert_allclose(ev.policy.sum(1), 1)


def test_guided_and_ida(engine):
    state = pack(SOCCube().apply_moves([0,9,12,3]))
    # Uniform zero prior except one action cannot prune other actions.
    def misleading(s):
        p = np.zeros((len(s),18)); p[:,0] = 1
        return np.full(len(s),-100), p
    solver = HybridSolver(HybridEvaluator(engine, misleading), batch_size=8)
    result = solver.solve(state, max_expansions=2000, seconds=10)
    assert result.status == "solved"
    solver.verify(state,result.moves)
    optimal = solver.solve_optimal(state, max_depth=4, max_nodes=100000, seconds=10)
    assert optimal.status == "solved" and optimal.optimal and len(optimal.moves) == 4
    assert solver.solve_optimal(state,max_depth=3).status == "depth_exhausted"


def test_budgets(engine):
    state = pack(SOCCube().apply_moves([0,9,12,3,6,15,0,12]))
    solver = HybridSolver(HybridEvaluator(engine), batch_size=1)
    assert solver.solve(state,max_records=1).status == "memory_budget"
    assert solver.solve(state,max_expansions=1).status == "expansion_budget"
    assert solver.solve_optimal(state,max_nodes=1).status == "budget_exhausted"
    assert solver.solve(state,seconds=1e-12).status == "time_budget"
    with pytest.raises(RuntimeError,match="cap"):
        Engine(radius=3,exact_cap=10)


def test_validation(engine,tmp_path):
    bad = pack(SOCCube());bad[0,0]=bad[0,1]
    with pytest.raises(ValueError):engine.evaluate(bad)
    bad = pack(SOCCube());bad[0,8]=1
    with pytest.raises(ValueError):engine.evaluate(bad)
    bad = pack(SOCCube());bad[0,16:18]=bad[0,16:18][::-1]
    with pytest.raises(ValueError):engine.evaluate(bad)
    with pytest.raises(ValueError):engine.evaluate(np.zeros((1,41),dtype=np.int64))
    with pytest.raises((ValueError,TypeError)):_native.expand(np.zeros((1,41),dtype=np.int64))
    with pytest.raises(ValueError,match="manifest"):Engine(pdb_dir=tmp_path)
    with pytest.raises(ValueError):HybridSolver(HybridEvaluator(engine)).solve(pack(SOCCube()),seconds=float("nan"))


def test_empty_and_nonfinite(engine):
    assert engine.evaluate(np.empty((0,41),dtype=np.uint8)).shape == (0,2)
    def bad(s):return np.full(len(s),np.nan),np.ones((len(s),18))
    deep = pack(SOCCube().apply_moves([0,9,12,3,6]))
    with pytest.raises(ValueError,match="finite"):HybridEvaluator(engine,bad).evaluate(deep)


def test_checkpoint():
    checkpoint = os.environ.get("SOC_CHECKPOINT")
    if not checkpoint:
        pytest.skip("Set SOC_CHECKPOINT to test supplied trained weights")
    import torch
    torch.set_num_threads(1)
    guide = TorchGuide(checkpoint,microbatch=2)
    states = np.concatenate([pack(SOCCube().apply_moves([0,9,12,3,6])),pack(SOCCube())])
    value,policy = guide(states)
    assert guide.meta["env_version"] == 2 and guide.meta["iteration"] == 50000
    assert np.all(np.isfinite(value)) and policy.shape == (2,18)
    np.testing.assert_allclose(policy.sum(1),1,atol=1e-6)


def test_wrong_checkpoint_version(tmp_path):
    import torch
    from deepcube.model import load_checkpoint
    path = tmp_path/"wrong.pt"
    torch.save({"model":{},"env_version":1},path)
    with pytest.raises(RuntimeError,match="env v1"):
        load_checkpoint(path,"cpu")


def test_geometric_reference(engine):
    from sticker_reference import _solved_stickers, _turn, _to_cubie
    rng=np.random.default_rng(37)
    for _ in range(30):
        stickers=_solved_stickers()
        state=pack(SOCCube())
        center=0
        for _ in range(20):
            a=int(rng.integers(18))
            state=engine.expand(state)[:,a,:].copy()
            _turn(stickers,"UDLRFB"[a//3],a%3+1)
            if a//3==0:center=(center+a%3+1)%4
        c,ct,e,ef=_to_cubie(stickers)
        np.testing.assert_array_equal(state[0],np.concatenate([c,ct,e,ef,[center]]))
