# Chapter III · HybridV4 on Windows

The full release and the union of Parts 1 and 2 have identical file contents. Extract the full ZIP once, or extract both parts into the same destination. Part 1 contains the project, both frozen pattern databases, report and evidence. Part 2 contains the frozen neural checkpoint at its expected path. The release includes the original Windows V3 results ZIP and its extracted, checksum-verified records.

## Run the matched experiment

Open the command window in your existing Chapter II CUDA Python environment. The launcher uses 64-bit MSVC with OpenMP, CMake with a Visual Studio generator, Python 3.11 or later, NumPy, psutil and CUDA-enabled PyTorch. Install pdfLaTeX with the standard AMS, booktabs, geometry, hyperref and Latin Modern packages for automatic PDF output.

```bat
cd /d "E:\soc_cube\Chapter3_Hybrid\Chapter3_Hybrid\soc-hybrid\soc_hybrid\anytime"
powershell -NoProfile -ExecutionPolicy Bypass -File .\Run-HybridV4.ps1
```

The working directory is the folder containing the launcher. When extracting to a fresh folder, point the runner at the two directories containing your existing production caches. For example, if the new working directory has the source and the old working directory still holds the caches, use the following from the new working directory.

```bat
powershell -NoProfile -ExecutionPolicy Bypass -File .\Run-HybridV4.ps1 -BallDir "E:\soc_cube\Chapter3_Hybrid\Chapter3_Hybrid\soc-hybrid\soc_hybrid\anytime\balls" -BoundaryDir "E:\soc_cube\Chapter3_Hybrid\Chapter3_Hybrid\soc-hybrid\soc_hybrid\anytime\boundary-cache"
```

The runner checks the checkpoint, both PDB files, B7.bin and F8.bin against the pinned SHA-256 digests. The large reverse ball and boundary filter reside on your workstation. Only disposable small test balls are built during testing. The native binaries are compiled from source. The default runs 35 paired states and four separate Superflip lifts in fresh processes. Each trial has a 60-second cap. Build, validation, manuscript generation and certificate replay are outside the individual trial budgets.

## What changes during a V4 trial

1. Load and check the exact tables. Run an exact pre-pass for up to two seconds through contour 14. A certified early exit bypasses PyTorch entirely.
2. On unresolved states allow 8.75 seconds for model startup and the upper-bound stage. The width-32,768 FP16 neural beam uses the available distinct yaw frames and batch-probes the retained forward frontier against B7 at plies 1 through 16. CPU two-phase search overlaps this stage. Any accepted word must solve the original input under cubie and sticker replay. Phase timings, accepted sources, explored plies and any overrun are recorded.
3. Resume from the highest *established* lower bound. Compare the admissible frontier on both orientations, then use the remaining time for the selected C++ OpenMP proof tree. Of 270 different-face two-turn words, 243 remain after ordering commuting opposite faces. The 2 GiB table has 134,217,728 exact 16-byte slots before per-task rounding. One bucket replacement can affect speed. Only a complete matching state and search context can justify reuse. Deadline reserves, cold startup, memory initialization and result transfer consume part of the 60 seconds.

## Read or reproduce the outputs

The runner prints the dated archive path under `runs`. Its folder contains the 39 individual rows and journals, protocol, `comparisons_v4.json`, `paired_statistics.json` and CSV, CPU/GPU metadata, paper sources and a SHA-256 manifest. When pdfLaTeX is installed, it also includes `paper\Chapter3_Report_Final.pdf`. Primary tables use 35 states. The four Superflips have their own table. Read `lower`, `upper` and `optimal` together. A timed interval with unequal endpoints records a verified path and the strongest established exclusion. The archived exact Superflip witnesses are reported separately.

The launcher replays every successful path and every completed contour; interrupted contours confer no extra lower bound. To also replay the node-limited partial traces, use the following with your actual run folder and cache paths.

```bat
python check_run.py "runs\YOUR_V4_RUN" --ball-dir balls --boundary-dir boundary-cache --allow-errors
python report_tables_v4.py --run "runs\YOUR_V4_RUN"
pdflatex -halt-on-error -jobname=Chapter3_Report_Final REPORT.tex
pdflatex -halt-on-error -jobname=Chapter3_Report_Final REPORT.tex
```

The optional flags below belong on the initial launcher command. `-RunDiameterProbes` schedules the twelve contour-20 probes. `-RunAblations` schedules eight additional 39-state, one-setting-at-a-time runs. The dated run directory keeps the controls and paired effects alongside the full result. The flags can be combined. Standalone statistical analysis uses `python stats_v4.py --run "runs\YOUR_V4_RUN" --out "runs\YOUR_V4_RUN\stats"`; add `--controls "runs\YOUR_V4_RUN\controls"` when available.

The shipped report uses the measured Windows V3 records. Its V4 rows populate from the fresh Windows run. The 25 known optima across the existing dataset include post-hoc witnesses. Counts of 25, 26 and 27 native V4 certificates are experimental targets. No scramble words, offline witness paths, K labels or case names are passed into timed solver inference.
