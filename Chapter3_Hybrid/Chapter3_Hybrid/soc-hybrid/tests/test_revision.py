import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pytest
from deepcube.soc_env import SOCCube
from soc_hybrid import Engine, pack, HybridEvaluator, HybridSolver
from soc_hybrid import _native
from soc_hybrid.pdb_validation import validate_files
from test_pdb import make_files


def test_exact_meeting_before_record_cap():
    engine = Engine(radius=0)
    solver = HybridSolver(HybridEvaluator(engine), batch_size=1)
    state = pack(SOCCube().apply_moves([0]))
    result = solver.solve(state, max_records=1, max_expansions=1)
    assert result.status == "solved" and result.moves == [2]
    assert result.records == 1
    assert solver.evaluator.neural_states == 0


def test_storage_telemetry_and_replay():
    engine = Engine(radius=2)
    solver = HybridSolver(HybridEvaluator(engine), batch_size=1)
    state = pack(SOCCube().apply_moves([0,9,12,3,6,15,0,12]))
    result = solver.solve(state, max_records=1000, seconds=30)
    assert result.status == "memory_budget"
    assert 1 <= result.records <= 1000 and result.peak_open <= result.records
    local = solver.solve(pack(SOCCube().apply_moves([0,9,12])), max_records=10000)
    assert local.status == "solved"
    solver.verify(pack(SOCCube().apply_moves([0,9,12])), local.moves)


def test_pdb_coverage_and_corruption(tmp_path):
    make_files(tmp_path)
    with pytest.raises(ValueError, match="incomplete"):
        validate_files(tmp_path, samples=10)
    report = validate_files(tmp_path, samples=10, allow_partial=True, shallow_depth=2)
    assert report["complete"] is False
    assert report["shallow_full_states"] > 200
    assert report["tables"]["edge.pdb"]["histogram"][0] == 1
    # U from solved has corner coordinate 13122 (independent rank computation).
    from math import factorial
    cube = SOCCube().apply_moves([0])
    rank = sum(sum(cube.corners[j] < cube.corners[i] for j in range(i+1,8))*factorial(7-i)
               for i in range(8))
    index = int(rank)*2187*4 + cube.u_center
    data = np.memmap(tmp_path/"corner_center.pdb", dtype=np.uint8, mode="r+")
    shift = (index & 1)*4
    data[index//2] = (int(data[index//2]) & (255 ^ (15 << shift))) | (5 << shift)
    data.flush(); del data
    with pytest.raises(RuntimeError, match="inconsistency"):
        _native.inspect_pdb(str(tmp_path/"corner_center.pdb"), True, 10, 42, False)


def load_benchmark():
    spec = importlib.util.spec_from_file_location("benchmark_revision", Path(__file__).parents[1]/"tools/benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmark_flags(monkeypatch):
    m = load_benchmark()
    monkeypatch.setattr(sys,"argv",["benchmark", "--weights", "weights.pt", "--records", "234567", "--nodes", "34567"])
    args = m.parse_args()
    assert args.records == 234567 and args.nodes == 34567
    monkeypatch.setattr(sys,"argv",["benchmark", "--weights", "weights.pt", "--require-pdb"])
    with pytest.raises(SystemExit):m.parse_args()
