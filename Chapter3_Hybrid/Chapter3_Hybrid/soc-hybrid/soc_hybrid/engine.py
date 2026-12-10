"""Validated public bridge. PDBs are lower bounds; exact cache is full-state BFS."""
from pathlib import Path
import hashlib
import json
import numpy as np
from deepcube.soc_env import SOCCube, ENV_VERSION
from . import _native


def pack(cube: SOCCube) -> np.ndarray:
    raw = np.concatenate([cube.corners, cube.corner_twist, cube.edges,
                          cube.edge_flip, [cube.u_center]])
    if raw.shape != (41,) or not np.issubdtype(raw.dtype, np.integer) or np.any(raw < 0) or np.any(raw > 255):
        raise ValueError("Expected 41 integer state components in uint8 range")
    return np.ascontiguousarray(raw[None], dtype=np.uint8)


def batch(states):
    x = np.asarray(states)
    if x.dtype != np.uint8 or x.ndim != 2 or x.shape[1] != 41:
        raise ValueError("States must be uint8 [N,41]; use pack(cube)")
    return np.ascontiguousarray(x)


def move_hash():
    return hashlib.sha256(_native.move_signature()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_environment():
    expected = b"".join(pack(SOCCube().apply_moves([a])).tobytes() for a in range(18))
    if _native.ENV_VERSION != ENV_VERSION or _native.move_signature() != expected:
        raise RuntimeError("Native/Python move tables differ; rebuild extension")


class Engine:
    def __init__(self, radius=4, exact_cap=1_000_000, pdb_dir=None):
        verify_environment()
        paths = ["", ""]
        if pdb_dir is not None:
            directory = Path(pdb_dir)
            manifest_path = directory / "manifest.json"
            if not manifest_path.is_file():
                raise ValueError("Missing PDB manifest. Legacy uploaded PDBs are incompatible; regenerate using tools/regenerate.py")
            manifest = json.loads(manifest_path.read_text())
            if (manifest.get("format") != "soc-nibbles-v2" or
                manifest.get("env_version") != ENV_VERSION or manifest.get("move_sha256") != move_hash()):
                raise ValueError("PDB format/environment/move fingerprint mismatch")
            for i, name in enumerate(("corner_center.pdb", "edge.pdb")):
                p = directory / name
                if sha256(p) != manifest.get("files", {}).get(name):
                    raise ValueError(f"PDB checksum mismatch: {name}")
                paths[i] = str(p)
        self.pdb_enabled = pdb_dir is not None
        self.native = _native.Core(radius, exact_cap, *paths)

    def evaluate(self, states):
        """int32 [N,2]: exact full-state distance (-1 on miss), admissible lower bound."""
        return self.native.evaluate(batch(states))

    def expand(self, states):
        return _native.expand(batch(states))

    def suffix(self, state):
        return self.native.suffix(batch(state))

    def ida(self, state, **budgets):
        return self.native.ida(batch(state), **budgets)
