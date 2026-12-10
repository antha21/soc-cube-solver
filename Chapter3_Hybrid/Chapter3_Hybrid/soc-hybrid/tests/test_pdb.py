"""Synthetic partial PDB files exercise actual native nibble loading and sentinel rules."""
import json
import numpy as np
import pytest
from soc_hybrid import Engine, pack
from soc_hybrid.engine import move_hash, sha256
from deepcube.soc_env import SOCCube


def make_files(directory):
    sizes = {"corner_center.pdb":352719360//2,"edge.pdb":42577920//2}
    for name,size in sizes.items():
        data = np.memmap(directory/name,mode="w+",dtype=np.uint8,shape=(size,))
        data[:]=255;data[0]=240 # low nibble 0, high nibble sentinel 15
        data.flush();del data
    manifest={"format":"soc-nibbles-v2","env_version":2,"move_sha256":move_hash(),
              "files":{name:sha256(directory/name) for name in sizes}}
    (directory/"manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_partial_sentinel_checksum_and_size(tmp_path):
    manifest=make_files(tmp_path)
    engine=Engine(radius=0,pdb_dir=tmp_path)
    # Unknown is a safe zero PDB contribution, never interpreted as distance 15.
    assert engine.evaluate(pack(SOCCube().apply_moves([0])))[0].tolist()==[-1,1]
    assert engine.evaluate(pack(SOCCube()))[0].tolist()==[0,0]
    hidden = SOCCube()
    hidden.edges[6:9] = [7,8,6]  # legal even permutation, both abstraction IDs are zero
    assert engine.evaluate(pack(hidden))[0].tolist() == [-1,1]
    assert engine.ida(pack(hidden), max_depth=0)["status"] == "depth_exhausted"
    del engine
    with open(tmp_path/"edge.pdb","r+b") as f:f.write(b"\xff")
    with pytest.raises(ValueError,match="checksum"):Engine(radius=0,pdb_dir=tmp_path)
    manifest["files"]["edge.pdb"]=sha256(tmp_path/"edge.pdb")
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError,match="root"):Engine(radius=0,pdb_dir=tmp_path)
    (tmp_path/"edge.pdb").write_bytes(b"\x00")
    manifest["files"]["edge.pdb"]=sha256(tmp_path/"edge.pdb")
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError,match="size"):Engine(radius=0,pdb_dir=tmp_path)
    manifest["move_sha256"]="incorrect"
    (tmp_path/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="fingerprint"):Engine(radius=0,pdb_dir=tmp_path)
