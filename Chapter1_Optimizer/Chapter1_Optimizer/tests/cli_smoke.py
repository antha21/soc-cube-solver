"""CPU CLI regressions using synthetic admissible bounds, NOT a generated PDB.

Usage: python tests/cli_smoke.py --bin-dir build/Release
Temporarily needs about 198 MB disk space; deletes the fixture on exit.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    suffix = ".exe" if sys.platform == "win32" else ""
    exe = args.bin_dir.resolve() / ("soc_cube" + suffix)
    report = dict(
        physics_cases=2000,
        solver_smoke_cases=10,
        failure_cases=3,
        fixture="synthetic admissible 0/1 abstraction bounds, not real PDB generation",
        cuda_compiled=False,
        cuda_generated=False,
        rows=[],
        failures=[],
    )
    subprocess.run(
        [str(args.bin_dir.resolve() / ("soc_selftest" + suffix))], check=True
    )
    with tempfile.TemporaryDirectory(prefix="soc-cli-test-") as tmp:
        for name, size in [("corner_center", 176359680), ("edge", 21288960)]:
            with (Path(tmp) / (name + ".pdb")).open("wb") as f:
                f.write(b"\x10")  # goal nibble = 0, all other distances = 1
                left = size - 1
                block = b"\x11" * (1 << 20)
                while left:
                    n = min(left, len(block))
                    f.write(block[:n])
                    left -= n

        def run(scramble, extra):
            p = subprocess.run(
                [
                    str(exe),
                    "--pdb-dir",
                    tmp,
                    "--scramble",
                    scramble,
                    "--seconds",
                    "30",
                    "--max-depth",
                    "8",
                ]
                + extra,
                capture_output=True,
                text=True,
                timeout=45,
            )
            prefix = "RESULT_JSON: "
            lines = [
                s[len(prefix) :] for s in p.stdout.splitlines() if s.startswith(prefix)
            ]
            if len(lines) != 1:
                raise RuntimeError(p.stdout + p.stderr)
            return p, json.loads(lines[0])

        for scramble in ["", "U", "R B'", "U R F", "U R F D"]:
            for dual in [False, True]:
                p, row = run(scramble, ["--dual"] if dual else [])
                assert p.returncode == 0 and row["status"] == "solved"
                assert row["optimal"] and row["dual"] == dual
                assert len(row["moves"]) == len(scramble.split())
                assert "INDEPENDENT_REPLAY: passed" in p.stdout
                report["rows"].append(dict(scramble=scramble, **row))
        for extra, status, reason in [
            (["--max-depth", "0"], "unsolved", "depth_bound_exhausted"),
            (["--seconds", "1e-12"], "timeout", "time_budget"),
            (["--nodes", "1"], "timeout", "node_budget"),
        ]:
            p, row = run("U R F", extra)
            assert p.returncode == 2 and row["status"] == status
            assert row["reason"] == reason and not row["optimal"] and not row["moves"]
            assert "OPTIMAL: true" not in p.stdout
            report["failures"].append(row)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("PASS: 10 shallow standard/dual solves and 3 explicit failure statuses")


if __name__ == "__main__":
    main()
