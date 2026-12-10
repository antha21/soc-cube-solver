# Chapter III HybridV3

Open `Chapter3_Report.pdf` in this directory for the results and the proofs. The release includes the patched source, frozen 50k checkpoint, both frozen PDBs, case lists, the original uploaded benchmark ZIP, the individual trial records, and the native table builders. The 2 GiB generated B7 and 512 MiB boundary filter are external caches. The full ZIP and the two smaller ZIPs unpack to the same project tree. When using the split download, extract both parts into the same parent directory.

## Run on the RTX 3070

Use an x64 Visual Studio Developer PowerShell with the MSVC C++ tools, OpenMP and CMake available. Activate your existing Chapter II CUDA-enabled Python 3.11+ environment with PyTorch, NumPy and psutil. Run from the extracted folder containing this guide. If starting in Command Prompt, use the following commands.

```bat
cd /d "E:\soc_cube\Chapter3_Hybrid\Chapter3_Hybrid\soc-hybrid\soc_hybrid\anytime"
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
powershell -NoProfile -ExecutionPolicy Bypass -File .\Run-HybridV3.ps1
```

The default covers all 35 paired cases plus the four Superflips. It builds and tests the solver, checks completed contours and sticker replay, runs contour-20 probes on all four lifts of two public asymmetric cubie positions plus one screened project position, and archives the results. To run only the requested 19-case challenge plus those diameter probes, use this command instead.

```bat
powershell -NoProfile -ExecutionPolicy Bypass -File .\Run-HybridV3.ps1 -ChallengeOnly
```

The radius-seven binary is reused when its SHA-256 matches. If it is already in another tree, supply its containing folder, for example `-BallDir "E:\soc_cube\balls"`. `-BoundaryDir` likewise accepts an existing boundary-cache folder. An absent cache is built once and checked against the pinned hash. A mismatched existing cache stops the run and preserves the file for inspection. Builds, preflight tests and separate mathematical probes have their own clocks. Each primary V3 trial has a 60-second fresh-process cap. The old 500-million-visit setting applies only to historical solver modes.

The dated output under `runs\rtx3070_v3_YYYYMMDD-HHMMSS\` includes `comparisons_v3.json`, raw trials, journals, resource peaks, proof records and SHA-256s. The adjacent dated ZIP is the analysis handoff. Challenge-only mode marks the 20 unobserved shallow cases as missing. A comparable 35-case RTX rate requires the default full run.

## Independent checks

These commands assume the runner has built the native tools and prepared the caches. The first check works with standard Python alone, even before installation.

```bat
python verify_fibers8.py
build-v3\Release\audit_ball.exe 7 balls\B7.bin
build-v3\Release\audit_ball.exe 7 balls\B7.bin --fibers
build-v3\Release\fiber_birth.exe balls\B7.bin
python posthoc_k16.py
python check_run.py runs\v3_cpu_reference --skip-partial
```

The last command deterministically checks the complete contours in the bundled 39-row CPU reference run. Omit `--skip-partial` to replay the recorded prefix limits of interrupted contours as well. The archived CPU timings were measured on Linux. On the RTX workstation use the new run's directory in this command. For a single file, use `python check_certificate.py path\to\trial.json`. For the secondary symmetry experiment use `python symmetry_ablation.py --seconds 12 --out runs\my_transport` with a new output name. The four geometric ground-truth paths are in `results/superflip_certificates.json`.

## Reading the results

- The radius-seven closure and fiber recount, four length-eight marked words and a standard-library verifier establish the two birth radii and the project's new diameter upper bound of 28. The report gives the short proof.
- V2's 19 uploaded trials yielded 19 solutions and one native certificate. The 20 shallow V1 certificates belong to their original run. On the V3 CPU configuration, 35/35 paired states solved and 20/35 received native certificates. Its four Superflip paths had lengths 22, 21, 21 and 21. The separate 12-second CPU experiment recovered four 21-turn paths.
- On all five K=16 inputs, V3 exhausted total bound 15. Four archived solver paths provide 16-turn upper witnesses. On the fifth, the inverse construction word gives an offline upper witness. These results establish five exact distances of 16 after the trials. The offline checker is never called by a benchmark worker.
- Twelve targeted CPU decisions at bound 20 produced one path and eleven interruptions. The report makes no diameter-21 exclusion claim. The original CPU diameter logs predate the per-probe memory fields added to the Windows runner.
- Stage one supports FP16 CUDA, width 32,768, four yaw frames, forward/backward horizons 24/14, and a native B7 join on retained forward plies 1 through 16. The runner enables the additional short stabilizer-based lift search. The 512 MiB exact-key transposition table, verified one-sided B8 filter and canonical two-move jobs protect completeness. The separate PDB-only checker is available for a completed diameter exclusion.
- The local CPU matrix, CUDA V2 upload, and future CUDA V3 matrix have different device or timing conditions. No V3 RTX throughput, peak VRAM, 75% certificate rate or fresh 20-turn Superflip discovery is inferred from these measurements.

Build the PDF from the anytime directory using `pdflatex -jobname=Chapter3_Report REPORT.tex` twice. The checked-in tables describe the archived CPU V3 run. Use `python report_tables_v3.py runs\YOUR_RUN --out runs\YOUR_RUN\tables` to create a separate table set after a new benchmark; the device and protocol text in the manuscript identifies the archived run. Full SHA-256 values for shipped files are in the project-level `PACKAGE_SHA256.json`.
