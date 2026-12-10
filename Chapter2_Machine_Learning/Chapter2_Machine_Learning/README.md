# Chapter II — targeted ADI/search update

This standalone package derives from `Machine Learning Model.zip`. The original model architecture, env-v2 transitions, and 50,000-iteration weights are preserved. No retraining was performed for this deliverable.

Checkpoint SHA-256:
`dc17dc1f98f512aeee97e735bd7db6c5ba663af16d3d1e68d0f55d0aecf571f0`

## Run on your existing CUDA-enabled PyTorch installation

From this folder in PowerShell:

```powershell
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
python -m pip install psutil
python -m deepcube.selftest
$env:OMP_NUM_THREADS = "1"
python -m unittest discover -s tests -v
python -m deepcube.benchmark --device cuda --beam-depth 28 --heldout-per-depth 100 --seconds 60 --max-evaluations 1000000 --output runs/chapter2_results.json
```

Use PyTorch >=2.6 and NumPy. Preserve your working CUDA-enabled torch install; `requirements.txt` is a dependency list, not a CUDA wheel selector. Tests use CPU unless explicitly documented otherwise.

The benchmark runs the exact archived 35 Chapter I scrambles plus 600 new fixed-seed cases (100 each at K=10,12,14,16,18,20). Both regimes therefore produce **1,270 trials**. The time regime alone can take about 10.6 hours at its maximum search allowance, plus process/model-load overhead. For the original cases alone use `--heldout-per-depth 0` (70 trials). For a smoke test add `--limit 1 --seconds 2 --max-evaluations 10000`.

The default retains the original beam-then-MCTS workflow: width 1024, configurable beam depth 28, at most 5000 fallback simulations. Use `--beam-only` to evaluate standalone beam search; record that configuration separately. `--beam-depth 18` permits a matched old-depth ablation. The command-line single-case solver also defaults to 28:

```powershell
python -m deepcube.solve --scramble "R U F2" --beam-depth 28
```

## Budget and measurement definitions

* `fixed`: at most 1,000,000 neural state evaluations, with the configured beam width/depth and MCTS simulation ceilings. This counts evaluated states, including repeats, not unique stored records or Chapter I DFS node visits. A batch is refused if it would exceed the remaining evaluation budget.
* `time`: the same search configuration with a 60-second **search** deadline and no evaluation-count ceiling. Width, depth, and simulation limits still apply; an exhausted search can finish early. Deadline checks occur at iteration boundaries, MCTS descent, and before/after inference chunks. Kernels cannot be preempted, so this is a cooperative cap. Overrun is explicitly logged; a solution returned after the deadline is rejected. Reduce `--eval-chunk` if chunk latency is material.
* Each trial runs in a fresh child process. `process_wall_seconds` includes Python imports, checkpoint loading, search, geometric replay and shutdown. `initialization_wall_seconds`, `search_wall_seconds`, and `worker_wall_seconds` are also reported. Aggregate wall time includes **all failures and errors**, not only successes.
* `peak_rss_bytes` uses the OS process high-water mark where available, plus a 5-ms RSS sampler. CUDA peaks report PyTorch allocator **allocated** and **reserved** bytes, including the loaded model; these are not total device memory including driver/context/non-PyTorch allocations. CPU results use null VRAM fields.
* Every returned path is checked against an independent 54-sticker integer-geometric simulator plus the U-center residue. Failed runs have no path to replay. Neural solutions are never labelled certified optimal merely because their length is <= K.
* The saved `.cases.json` records the evaluation set. Held-out states are distinct by full cubie coordinates and excluded from the Chapter I set. They are held out from this evaluation setup, but absence from historical ADI training samples cannot be established because the original training sample history was not saved.
* Both regimes use identical cases and alternate order. The JSON is atomically saved after each trial. The benchmark verifies the original checkpoint hash before running. Preserve the JSON, its companion case file, and console output.

Chapter I's existing 10-million-node results are not a 60-second comparison: repeat Chapter I with a sufficiently large node cap for a genuinely matched elapsed-time experiment. Do not equate neural evaluation counts with IDA* visits. No RTX 3070 performance claims are made from this package's CPU acceptance tests.

## Resume behavior

Future checkpoints atomically save online weights, target weights, Adam state, NumPy Generator state, legacy NumPy RNG, Python random, Torch CPU RNG, all CUDA RNG streams, iteration and curriculum progress. A partially completed schedule resumes with its original horizon and settings; a completed schedule starts another requested training segment. Changed training settings during a partial schedule are rejected. Constructing networks occurs before RNG restoration.

The supplied legacy checkpoint contains online/target weights but **no optimizer or RNG state**. Its first continuation restores the available target network and warns that optimizer/RNG continuity cannot be reconstructed. Future checkpoint resumes preserve the full state. Bitwise CUDA determinism also depends on matching hardware, software, algorithms, and precision settings; restoring RNG alone does not guarantee that.

To continue training, first make a working copy so the benchmark checkpoint remains unchanged:

```powershell
Copy-Item deepcube_soc_checkpoint.pt deepcube_soc_training_resume.pt
python -c "from deepcube.adi_train import train; train(save_path='deepcube_soc_training_resume.pt', resume=True, iterations=3000, max_k=20, start_k=20)"
```

`iterations` is the length of a new training segment; resuming an incomplete saved segment finishes that segment's original horizon. `stop_after` is available for a deliberate checkpoint boundary/test. Keyboard interruption preserves the last fully saved checkpoint and does not serialize a partially applied iteration. Save periodically to limit lost work.

## Scope

No PDBs or Chapter III hybrid search are included. Existing 64-bit hash pruning, value targets, network architecture, and MCTS selection remain unchanged. This is a Chapter II test candidate pending your GPU logs, not a performance freeze. See `VALIDATION.md` and `SOURCE_SHA256.json`.
