"""Generate, validate and publish PDB v2. Existing destinations are never overwritten."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from soc_hybrid.engine import move_hash, sha256, verify_environment
from soc_hybrid.pdb_validation import validate_files


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--generator", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=10000)
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args()
    if args.samples < 1:
        p.error("--samples must be positive")
    verify_environment()
    executable = Path(args.generator).resolve(strict=True)
    destination = Path(args.output).resolve()
    if destination.exists():
        raise FileExistsError("Use a new output directory; existing files are never overwritten")
    signature = subprocess.check_output([str(executable), "--signature"], text=True).strip()
    if hashlib.sha256(bytes.fromhex(signature)).hexdigest() != move_hash():
        raise ValueError("Generator and extension move signatures differ")
    destination.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="soc-pdb-", dir=destination.parent))
    print(f"Generating in {work}; progress also saved to generation.log", flush=True)
    try:
        with open(work/"generation.log", "w", encoding="utf-8") as log:
            with subprocess.Popen([str(executable)], cwd=work, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace") as child:
                try:
                    for line in child.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    status = child.wait()
                    if status:
                        raise subprocess.CalledProcessError(status, str(executable))
                except BaseException:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    raise
        print("Validating full coverage, sampled abstract distances and shallow full states...", flush=True)
        validation = validate_files(work, samples=args.samples, allow_partial=args.allow_partial)
        (work/"validation.json").write_text(json.dumps(validation, indent=2)+"\n")
        names = ("corner_center.pdb", "edge.pdb")
        manifest = {"format": "soc-nibbles-v2", "env_version": 2,
                    "move_sha256": move_hash(), "unknown_nibble": 15,
                    "complete": validation["complete"],
                    "generator_sha256": sha256(executable),
                    "files": {name: sha256(work/name) for name in names}}
        (work/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        from soc_hybrid import Engine
        Engine(radius=0, pdb_dir=work)
        work.rename(destination)
    except BaseException:
        (work/"manifest.json").unlink(missing_ok=True)
        print(f"Generation/validation failed; diagnostic files retained at {work}")
        raise
    print(f"Published validated PDBs: {destination}")


if __name__ == "__main__":
    main()
