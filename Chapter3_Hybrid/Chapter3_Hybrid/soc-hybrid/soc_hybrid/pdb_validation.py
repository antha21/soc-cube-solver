"""Offline checks for v2 PDB assets. Full histogram, sampled graph checks, shallow BFS."""
from pathlib import Path
import numpy as np
from deepcube.soc_env import SOCCube, expand_children
from . import _native
from .engine import pack, verify_environment, Engine


def validate_files(directory, samples=10000, seed=20261104, allow_partial=False,
                   exhaustive=False, shallow_depth=3):
    if samples < 1 or shallow_depth not in range(4):
        raise ValueError("samples must be positive; shallow_depth must be 0..3")
    verify_environment()
    directory = Path(directory)
    results = {}
    for name, corners in (("corner_center.pdb", True), ("edge.pdb", False)):
        report = _native.inspect_pdb(str(directory/name), corners, samples, seed, exhaustive)
        results[name] = report
        if not report["complete"] and not allow_partial:
            raise ValueError(f"{name} is incomplete: {report['unknown_entries']} unknown entries. "
                             "Use --allow-partial only for an intentionally partial PDB.")
    # Direct core is intentional: generation calls this before signing a manifest.
    # Standalone public validation first checks manifest/hashes with Engine below.
    core = _native.Core(0, 1, str(directory/"corner_center.pdb"), str(directory/"edge.pdb"))
    seen = {pack(SOCCube()).tobytes()}
    layer = pack(SOCCube())
    checked = 0
    for depth in range(shallow_depth+1):
        bounds = core.evaluate(layer)[:, 1]
        if np.any(bounds > depth):
            raise ValueError(f"PDB overestimates an independent Python BFS state at depth {depth}")
        checked += len(layer)
        if depth == shallow_depth:
            break
        children = expand_children(layer[:, :8], layer[:, 8:16], layer[:, 16:28],
                                   layer[:, 28:40], layer[:, 40])
        packed = np.concatenate([*children[:4], children[4][..., None]], axis=2).astype(np.uint8)
        next_layer = []
        for row in packed.reshape(-1, 41):
            key = row.tobytes()
            if key not in seen:
                seen.add(key)
                next_layer.append(row)
        layer = np.ascontiguousarray(next_layer)
    return {"tables": results, "shallow_full_states": checked, "shallow_depth": shallow_depth,
            "samples_requested": samples, "seed": seed, "exhaustive": exhaustive,
            "complete": all(r["complete"] for r in results.values()),
            "scope": "Full histogram scan; graph edges sampled unless exhaustive=true"}


def validate_directory(directory, **options):
    # Enforce all public provenance checks before inspecting external assets.
    engine = Engine(radius=0, exact_cap=1, pdb_dir=directory)
    del engine
    return validate_files(directory, **options)
