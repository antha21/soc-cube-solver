import argparse
import json
from pathlib import Path
from soc_hybrid.pdb_validation import validate_directory


def main():
    p = argparse.ArgumentParser(description="Validate PDB v2 coverage, transitions and shallow bounds")
    p.add_argument("--pdb-dir", required=True)
    p.add_argument("--samples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261104)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--exhaustive", action="store_true", help="Check all abstract edges; can be very slow")
    p.add_argument("--output")
    args = p.parse_args()
    report = validate_directory(args.pdb_dir, samples=args.samples, seed=args.seed,
                                allow_partial=args.allow_partial, exhaustive=args.exhaustive)
    content = json.dumps(report, indent=2)+"\n"
    if args.output:
        Path(args.output).write_text(content)
    print(content)


if __name__ == "__main__":
    main()
