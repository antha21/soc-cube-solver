# A Single-Oriented-Center Rubik's Cube: Exact Distance and Hybrid Neural–Symbolic Search
Exact and neural-guided solvers for the Single-Oriented-Center ($H = G \times \mathbb{Z}_4$) 3x3x3 Rubik's Cube: C++/CUDA Dual IDA*, PyTorch Autodidactic Iteration, and Anytime Hybrid V4 Search.

---

## Overview

In an ordinary 3x3x3 Rubik's Cube ($G$), rotating a face center leaves the visible colors unchanged. Marking the white (`U`) center with a directional arrow makes all four orientations distinguishable even when all six face colors are solved, yielding the four-sheeted cover $H = G \times \mathbb{Z}_4$ under the half-turn metric (HTM):

* **Ordinary cube order:** $`\vert{}G\vert{} = 8!\,3^7\,\frac{12!}{2}\,2^{11} = 43{,}252{,}003{,}274{,}489{,}856{,}000`$
* **SOC cube order:** $`\vert{}H\vert{} = 4\vert{}G\vert{} = 173{,}008{,}013{,}097{,}959{,}424{,}000`$
* **Center kernel generator:** $`\Phi((UR)^{105}) = (e_G, 1)`$

This repository organizes the exact group-theoretic census, the three solver families, and the reproducible benchmark artifacts into one workspace. Detailed build instructions, model architectures, and run commands live inside each chapter's own `README.md`.

---

## Repository Structure

| Path | Description | Documentation |
| :--- | :--- | :--- |
| `Chapter1_Optimizer/` | CUDA pattern database generators (corners+arrow, six edges) and C++17 Dual IDA\* exact solver | [Chapter1_Optimizer/README.md](Chapter1_Optimizer/Chapter1_Optimizer/README.md) |
| `Chapter2_Machine_Learning/` | PyTorch `DeepCubeSOCNet` trained with Autodidactic Iteration (ADI) and batched GPU beam search | [Chapter2_Machine_Learning/README.md](Chapter2_Machine_Learning/Chapter2_Machine_Learning/README.md) |
| `Chapter3_Hybrid/` | Three-stage V4 anytime neural–symbolic solver (CPU pre-pass, wide FP16 beam + $`B^H_7`$ join, OpenMP prover with $`F_8`$ and Zobrist TT) | [Chapter3_Hybrid/README.md](Chapter3_Hybrid/Chapter3_Hybrid/soc-hybrid/README.md) |
| `docs/` | Research notes and full paper | - |
| `final_benchmark_artifacts/` | Saved evaluation outputs and benchmark logs | - |
| `LICENSE` | MIT License | [LICENSE](LICENSE) |

---

## Exact Metric Results (HTM)

* **Fiber birth radii:** $`(r_1, r_2, r_3, r_4) = (0, 5, 8, 8)`$
* **Pure-center kernel norms:** $`(c_0, c_1, c_2, c_3) = (0, 14, 10, 14)`$ (maximum marking penalty: **14 moves**, attained at $`e_G`$)
* **Diameter bounds:** $`20 \le \operatorname{diam}(H) \le 28`$
* **All four Superflip lifts:** $`\ell_H(g_{\mathrm{SF}}, k) = 20`$ for $`k \in \{0, 1, 2, 3\}`$

---

## Solver Benchmark Summary (35 Matched States)

Evaluated on 35 matched states (5 scrambles at each generating depth $`K \in \{4, 8, 12, 14, 16, 18, 20\}`$) under a 60 s:

| Solver | Solved | Certified | Mean turns | Mean search (s) | Total process (s) | Visits (M) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Ch. I Dual IDA\* | 20/35 (57.1%) | 20/35 (57.1%) | 9.00<sup>a</sup> | 26.531 | — | 1,997.83 |
| Ch. II ADI beam (1,024) | 35/35 (100%) | 0/35 (0.0%) | 15.29 | 0.752 | 113.51 | — |
| Ch. III beam-only (8,192) | 35/35 (100%) | 0/35 (0.0%) | 14.03 | 4.932 | 269.54 | — |
| Ch. III V1 Fixed hybrid | 35/35 (100%) | 20/35 (57.1%) | 14.97 | 26.248 | 1,024.78 | 2,322.94 |
| Ch. III Hybrid V3 | 35/35 (100%) | 23/35 (65.7%) | 13.43 | 30.173 | 1,247.01 | 9,173.12 |
| **Ch. III Hybrid V4 (final)** | **35/35 (100%)** | **23/35 (65.7%)** | **13.43** | **20.946** | **912.30** | **14,037.88** |
| V4 width-8,192 control | 35/35 (100%) | 24/35 (68.6%) | 13.23 | 19.312 | 853.10 | 13,256.47 |

<sup>a</sup> Dual IDA\* mean turns reflect its 20 solved states; mean search time covers all 35 attempts.

* **Blind Superflip lifts ($`k = 0, 1, 2, 3`$):** Exact distance is `20` for all four lifts. V4 proved `[16, 21]` on all four lifts (53.71 s mean search); disabling $`F_8`$ dropped the certified lower bound to `[15, 21]` (53.75 s).

---

## Setup & Pinned Artifacts

### Environment

* **OS:** Windows 11
* **Hardware tested:** 8-core Intel Core i7-11700K, 32 GB RAM, NVIDIA RTX 3070 (8 GiB VRAM, `sm_86`)
* **Toolchain:** C++17 / OpenMP, CUDA, Python with `torch==2.14.1+cu126` (see `requirements.txt`)

### Restoring Large Binary Assets

Precomputed pattern databases, $`B^H_7`$, $`F_8`$, and trained model weights are excluded from Git history and hosted under **GitHub Release `v1.0.0`**. After cloning, restore them from the repository root:

```powershell
pip install -r requirements.txt
.\restore_artifacts.ps1
```

### Pinned V4 SHA-256 Fingerprints

Stage 1 verifies these hashes (also recorded in `SHA256SUMS.json`) before searching:

| Artifact | SHA-256 |
| :--- | :--- |
| Checkpoint | `dc17dc1f98f512aeee97e735bd7db6c5ba663af16d3d1e68d0f55d0aecf571f0` |
| Corner + center PDB (352,719,360 states, 176,359,680 B) | `7ef556b457ccaa24f3afb618c2a5bee2aa32c90ee93d4365d5402e38c0aaeec6` |
| Six-edges PDB (42,577,920 states, 21,288,960 B) | `a17c2e113cdc363eb69578969ffa8424ca58cc3361dce18dd37945d279d15d42` |
| Reverse ball $`B^H_7`$ | `ae27a04ec136c75573d863dc8910649994da58623b7252a009cfc50163687dbf` |
| Boundary filter $`F_8`$ | `ea10ed90a96d7282b20b0a28a57d80535b9bc4ba54caaf819fbd5bbc4d13f5e4` |
