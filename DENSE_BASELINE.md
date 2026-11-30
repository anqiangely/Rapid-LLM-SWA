# Historical Project 2 dense baseline

Both required cases completed on the unmodified course simulator, commit
`ce9bfe7dacbc9cfda8a8338afc9d994b16d40c9c`.

The Gemma 3 4B model's `attention.window` block is removed in separate generated
configs. Batch is 16, prompt length is 8192, and output length is 128 or 256.
`seq_len` includes prompt and output, so it is 8320 or 8448 respectively.
The shared A100 80 GB hardware YAML is unchanged. These are analytical simulator
predictions, not measurements from an actual GPU.

| Output tokens | Prefill (s) | Decode (s) | Mean decode (ms/token per sequence) | Peak memory (GiB) | Fits 80 GiB |
| --- | --- | --- | --- | --- | --- |
| 128 | 5.806 | 2.332 | 18.22 | 88.24 | No |
| 256 | 5.806 | 4.681 | 18.28 | 88.24 | No |

The simulator continues after an out-of-memory warning. These timing values are
therefore reference estimates for the specified workload, not feasible serving
results. The prefill peak exceeds capacity by 8.24 GiB. Retain this warning in
subsequent SWA comparisons. Mean decode time is total decode time divided by
output tokens; aggregate batch throughput instead uses batch times output tokens.

The original run used Python 3.13.9 from Anaconda with a virtual environment
inheriting system packages. The historical course checkout passed 36 tests with
two skips. The supplied course branch lacked the `course/regress.py` script
mentioned in the kickoff slides, so the archived dense runs provided the initial
comparison baseline.

## Current dense-only runner

Follow the current [Python 3.12 setup](README.md#setup-and-full-reproduction), then
run `python run_dense_baseline.py` from the submission repository. It archives
console logs, inputs, reports, and metadata under `artifacts/dense_baseline/`.
In the default layout, generated YAMLs go to `configs/model-config/project2/`
and the most recent simulator output is in `output/LLM/`. With an alternative
`RAPID_PROJECT2_ARTIFACTS` root, the runner places generated YAMLs and simulator
output under that root's `dense_baseline/` directory. The `commit` field contains
the checkout revision or `source archive (no Git metadata)`.
