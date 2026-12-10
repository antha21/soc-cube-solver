"""Validate the exact archived input identities before constructing trial states."""
import json,hashlib
from pathlib import Path
from states import SOCCube,pack
BASE=Path(__file__).resolve().parent
def main():
    expected=json.loads((BASE/'evidence_sha256.json').read_text())
    for n,h in expected.items():
        if hashlib.sha256((BASE/'evidence'/n).read_bytes()).hexdigest()!=h:raise ValueError('changed evidence: '+n)
    paired=json.loads((BASE/'evidence/chapter2_paired.cases.json').read_text())
    full=json.loads((BASE/'evidence/chapter2_full.cases.json').read_text())
    assert full[:35]==paired and len(paired)==35 and len(full)==635
    cases=json.loads((BASE/'cases.json').read_text());assert len(cases)==39
    for source,row in zip(paired,cases):
        assert source['case_id']==row['id'] and pack(SOCCube().apply_moves(source['scramble'].split())).hex()==row['state']
    print('PASS: frozen evidence hashes, 35 paired state encodings and full-manifest prefix.')
if __name__=='__main__':main()
