"""CPU-only Python orchestration; no Torch, NumPy or neural dependencies."""

import argparse, collections, datetime, hashlib, json, pathlib, platform, random, subprocess, time, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(p, x):
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(x, indent=2) + "\n", encoding="utf8")
    t.replace(p)


def command(args, cwd, log, allowed=(0,)):
    print("COMMAND:", subprocess.list2cmdline(list(map(str, args))), flush=True)
    with log.open("w", encoding="utf8") as f:
        p = subprocess.Popen(
            list(map(str, args)),
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lines = []
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
            f.flush()
            lines.append(line)
        code = p.wait()
    if code not in allowed:
        raise RuntimeError(f"Exit {code}; see {log}")
    return "".join(lines)


def table_stats(p, n):
    counts = collections.Counter()
    if p.stat().st_size != n // 2:
        raise RuntimeError("Incorrect PDB byte size")
    with p.open("rb") as f:
        first = f.read(1)
        f.seek(0)
        for b in iter(lambda: f.read(1 << 20), b""):
            counts.update(b)
    hist = [0] * 16
    for b, k in counts.items():
        hist[b & 15] += k
        hist[b >> 4] += k
    if hist[15] or hist[0] != 1 or (first[0] & 15) != 0:
        raise RuntimeError("Sentinel/zero check failed")
    return dict(
        bytes=p.stat().st_size,
        sha256=sha(p),
        histogram=hist,
        zero_count=hist[0],
        sentinel_count=hist[15],
        states=n,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", type=pathlib.Path, required=True)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--depths", type=int, nargs="+", default=[4, 8, 12, 14, 16, 18, 20])
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--nodes", type=int, default=10000000)
    ap.add_argument("--max-depth", type=int, default=24)
    a = ap.parse_args()
    if a.samples < 1 or min(a.depths) < 0 or a.seconds <= 0 or a.nodes < 1:
        ap.error("Invalid budgets")
    suffix = ".exe" if sys.platform == "win32" else ""
    bindir = a.bin_dir.resolve()
    exe = bindir / ("soc_cube" + suffix)
    gen = bindir / ("soc_pdb_generate" + suffix)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = ROOT / "runs" / stamp
    out.mkdir(parents=True)
    print("RUN DIRECTORY:", out, flush=True)
    report = dict(
        schema="soc-chapter1-pdb-v2",
        env_version=2,
        metric="HTM",
        status="in_progress",
        created_utc=stamp,
        python=sys.version,
        platform=platform.platform(),
        settings={
            k: str(v) if isinstance(v, pathlib.Path) else v for k, v in vars(a).items()
        },
    )
    try:
        expected = json.loads((ROOT / "SOURCE_SHA256.json").read_text())
        for name, digest in expected.items():
            if sha(ROOT / name) != digest:
                raise RuntimeError("Frozen source changed: " + name)
        report["source_manifest_sha256"] = sha(ROOT / "SOURCE_SHA256.json")
        report["binaries"] = {p.name: sha(p) for p in [exe, gen]}
        command([bindir / ("soc_selftest" + suffix)], out, out / "physics.log")
        signatures = []
        for p in [exe, gen]:
            signatures.append(
                command(
                    [p, "--signature"], out, out / (p.stem + ".signature.log")
                ).strip()
            )
        frozen = (ROOT / "provenance/env_v2_signature.txt").read_text().strip()
        if signatures != [frozen, frozen]:
            raise RuntimeError("Generator/solver/frozen env-v2 mismatch")
        report["move_signature_sha256"] = hashlib.sha256(frozen.encode()).hexdigest()
        t = time.perf_counter()
        command([gen], out, out / "generation.log")
        report["generator_process_wall_seconds"] = time.perf_counter() - t
        report["gpu"] = json.loads((out / "gpu.json").read_text())
        report["tables"] = {}
        for name, n in [("corner_center", 352719360), ("edge", 42577920)]:
            stats = table_stats(out / (name + ".pdb"), n)
            generated = json.loads((out / (name + ".stats.json")).read_text())
            if stats["histogram"] != generated["histogram"] or generated["states"] != n:
                raise RuntimeError("Histogram disagreement")
            stats.update(generated)
            report["tables"][name] = stats
        command([exe, "--pdb-dir", out, "--check-pdb"], out, out / "single_moves.log")
        report["single_move_checks"] = {
            "moves": 18,
            "corner_center_equals_one": True,
            "edge_equals_one": True,
        }
        report["status"] = "verified"
        write(out / "manifest.json", report)
        names = [f + m for f in "UDLRFB" for m in ["", "2", "'"]]
        cases = []
        for k in a.depths:
            for sample in range(a.samples):
                rng = random.Random(20261116 + k * 100000 + sample)
                moves = []
                for _ in range(k):
                    moves.append(
                        rng.choice(
                            [m for m in names if not moves or m[0] != moves[-1][0]]
                        )
                    )
                cases.append(dict(k=k, sample=sample, scramble=" ".join(moves)))
        write(out / "cases.json", cases)
        bench = dict(
            schema="soc-chapter1-benchmark-v1",
            manifest_sha256=sha(out / "manifest.json"),
            settings=report["settings"],
            rows=[],
        )
        for i, case in enumerate(cases):
            # Alternate execution order to reduce systematic warm-cache/order bias.
            for dual in ([False, True] if i % 2 == 0 else [True, False]):
                args = [
                    exe,
                    "--pdb-dir",
                    out,
                    "--scramble",
                    case["scramble"],
                    "--max-depth",
                    a.max_depth,
                    "--seconds",
                    a.seconds,
                    "--nodes",
                    a.nodes,
                ] + (["--dual"] if dual else [])
                text = command(
                    args,
                    out,
                    out / f'case_{i:03}_{"dual" if dual else "standard"}.log',
                    allowed=(0, 2),
                )
                row = json.loads(
                    next(
                        l[len("RESULT_JSON: ") :]
                        for l in text.splitlines()
                        if l.startswith("RESULT_JSON: ")
                    )
                )
                bench["rows"].append(dict(**case, **row))
                write(out / "benchmark.json", bench)
        write(out / "run_status.json", {"status": "complete"})
        print("COMPLETE:", out, flush=True)
    except Exception as e:
        write(out / "run_status.json", {"status": "failed", "error": str(e)})
        if report["status"] != "verified":
            report["status"] = "failed"
            report["error"] = str(e)
            write(out / "manifest.json", report)
        raise


if __name__ == "__main__":
    main()
