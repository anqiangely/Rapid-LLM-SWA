# ECE201C Project 2: Sliding-Window Attention in RAPID-LLM

This project models SWA in RAPID-LLM and predicts prefill/decode latency, peak memory and maximum fitting batch on an A100. All results are analytical predictions, not GPU measurements.

## Inputs and dependencies

Use **Python 3.13** and install `requirements-project2.txt`, which includes the simulator, plotting and test dependencies. Experiments run on the CPU; no CUDA, model weights or dataset downloads are needed. The one-shot workflow does not require the Graphviz system executable or AstraSim.

Included inputs:

- **Model:** `configs/model-config/course_project/gemma_3_4b_inf.yaml`
- **Hardware:** `configs/hardware-config/course_project/a100_80GB_1gpu.yaml`
- **Required evaluation:** BF16, batch 16, prompt 8192, output 128/256; SWA window 1024, with 29 local and 5 global layers. Dense uses the same model with all-global attention.
- **Case studies:** vary window size, local/global ratio, batch size and context length, with output length 128. Exact sweep values are recorded in the generated `presentation_studies/data/plan.json`.

## Setup and full reproduction

Run these commands from a fresh clone of your fork, at the repository root.

**Windows PowerShell** (`python --version` should report 3.13):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-project2.txt
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m pytest -q -rs
.\.venv\Scripts\python.exe reproduce.py --workers 8
```

**Linux/macOS:**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-project2.txt
PYTHONUTF8=1 .venv/bin/python -m pytest -q -rs
.venv/bin/python reproduce.py --workers 8
```

`reproduce.py` runs all case studies and regenerates their plots, tables and metrics. Allow approximately 20-60 minutes; use `--workers 4` on a smaller machine.

The script prints its output directory: **`artifacts/reproduction/<timestamp>/`**. In the table below, **R** means that directory. Success ends with `Reproduction complete` and writes `R/verification.json`. Stage logs are saved in R.

## Presentation results and outputs

Fresh outputs are listed below. Committed reference results are under `results/final/`: `required/`, `capacity/`, `memory_breakdown/`, `studies/`, `mistral_validation/`, `attention_validation/`, `operators/` and `sampling/`. Fresh runs leave these reference files unchanged.

| Presentation result | Generated output relative to R |
|---|---|
| Required prefill/decode latency, TTFT, throughput and peak memory | `swa_evaluation/summary.csv` and `summary.json` |
| Maximum batch and adjacent failing batch | `max_batch_search/summary.csv` and `summary.json` |
| Memory breakdown | `presentation_prep/memory_breakdown.json`, `.png`, `.svg` |
| Window-size latency and capacity | `presentation_studies/figures/parameters/01_window_latency.*`, `02_window_capacity.*` |
| Local/global-ratio latency and capacity | `presentation_studies/figures/parameters/03_pattern_latency.*`, `04_pattern_capacity.*` |
| Batch-size prefill/decode latency and speedup | `presentation_studies/figures/workloads/05_batch_prefill_latency.*`, `06_batch_decode_latency.*`, `07_batch_latency_benefit.*` |
| Context-length prefill/decode latency and speedup | `presentation_studies/figures/workloads/08_context_prefill_latency.*`, `09_context_decode_latency.*`, `10_context_latency_benefit.*` |
| Decode and full-inference throughput | `presentation_studies/figures/workloads/12_batch_throughput.*` |
| Full study tables | `presentation_studies/data/results.csv`, `comparisons.csv`, `capacities.csv`, plus JSON versions |
| Mistral KV capacity validation | `published_validation/kv_comparison.csv` and `.json` |
| A100 attention-component comparison | `attention_validation/comparison.json`, `.png`, `.svg` |
| Decode operator breakdown | `operators/operators.json`, `.png`, `.svg` |
| Decode sampling comparison | `sampling/sampling.json` |

`*` denotes PNG and SVG. Per-case inputs, metrics and logs are in `presentation_studies/evidence/<case_id>/`. Appendix plots are in `presentation_studies/figures/workloads/appendix/`.

## Reading and checking the results

- Mean decode latency: `1000 * decode_seconds / output_tokens` in ms/token per request. Decode throughput: `batch * output_tokens / decode_seconds`. Full-inference throughput also includes prefill time in the denominator.
- Batch-16 Dense exceeds the modeled 80 GiB capacity; its latency is an infeasible reference. Capacity predictions include the simulator's full-prompt logits buffer and depend on that allocation assumption.
- A fresh local Git clone with an isolated Python 3.13.9 environment passed **180 tests, with 2 optional AstraSim skips**, and reproduced **158 configurations and 36 capacity profiles**. Records are in [results/final/verification](results/final/verification/).

Framework details are in [FRAMEWORK_README.md](FRAMEWORK_README.md); course requirements are in [PROJECTS.md](PROJECTS.md). Before submitting, push to your own course fork, repeat the commands from a fresh clone of that remote fork, and confirm course-staff access.
