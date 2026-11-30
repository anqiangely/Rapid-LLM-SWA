"""Find the largest batch fitting the course A100 by running RAPID-LLM."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import yaml

from run_swa_evaluation import ARTIFACTS, HARDWARE, ROOT, SOURCE, write_metadata


def find_max_batch(evaluate, initial_batch):
    """Bracket and bisect a monotone feasibility predicate over positive batches."""
    candidate = max(1, int(initial_batch))
    if evaluate(candidate)["fits_memory"]:
        low, high = candidate, candidate + 1
        while evaluate(high)["fits_memory"]:
            low, high = high, high * 2
    else:
        low, high = 0, candidate
    while high - low > 1:
        middle = (low + high) // 2
        if evaluate(middle)["fits_memory"]:
            low = middle
        else:
            high = middle
    return low, high


def initial_guesses():
    """Use a matching batch-16 run only as a seed; boundaries are always rerun."""
    import config
    from inference_timing import TimeCalculationLLMInference
    from memory_estimation import MemoryEstimator

    previous = ARTIFACTS / "swa_evaluation"
    try:
        metadata = json.loads((previous / "metadata.json").read_text(encoding="utf-8"))
        if any(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest
               for name, digest in metadata["source_sha256"].items()):
            return {}
        rows = json.loads((previous / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError):
        return {}
    model = config.parse_config(str(SOURCE), "LLM")
    hardware = config.parse_config(str(HARDWARE), "hardware")
    tc = TimeCalculationLLMInference(hardware, model, "LLM", output_dir=str(previous))
    data = MemoryEstimator(tc).build_memory_data(
        mode="inference", batch_size=1, seq_len=8192, kv_cache_tokens=8192,
    )
    static = (data["weight_mem_per_layer_dense"] * tc.num_layers
              + sum(data["extra_static_bytes_per_device"].values())) / 1024**3
    capacity = hardware.tech_config.DRAM.size / 1024**3
    guesses = {}
    for row in rows:
        per_sequence = (row["peak_memory_gib"] - static) / row["batch"]
        if per_sequence > 0:
            guesses[row["attention"], row["output_tokens"]] = max(
                1, math.floor((capacity - static) / per_sequence),
            )
    return guesses


def main():
    os.chdir(ROOT)
    archive = ARTIFACTS / "max_batch_search"
    configs = archive / "configs"
    archive.mkdir(parents=True, exist_ok=True)
    configs.mkdir(parents=True, exist_ok=True)
    write_metadata(archive)
    metadata_path = archive / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["source_sha256"]["run_max_batch_search.py"] = hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest()
    metadata["search_method"] = "Seed from matching batch-16 results, then bracket and bisect; rerun B and B+1."
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    guesses = initial_guesses()
    def search(case):
            output, attention = case
            cache = {}
            trials = []

            def evaluate(batch):
                if batch in cache:
                    return cache[batch]
                model = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
                params = model["model_param"]
                params.update(global_batch_size=batch, seq_len=8192 + output, decode_len=output)
                if attention == "dense":
                    params["attention"].pop("window")
                case = f"{attention}_o{output}_b{batch}"
                config_path = configs / f"{case}.yaml"
                config_path.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
                case_dir = archive / case
                case_dir.mkdir(parents=True, exist_ok=True)
                print(f"Evaluating {case}", flush=True)
                command = [sys.executable, str(ROOT / "run_swa_evaluation.py"),
                           "--case-config", str(config_path), "--case-dir", str(case_dir)]
                with (case_dir / "console.log").open("w", encoding="utf-8") as log:
                    completed = subprocess.run(
                        command, stdout=log, stderr=subprocess.STDOUT,
                        env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                    )
                if completed.returncode:
                    raise RuntimeError(f"Simulation failed: {case_dir / 'console.log'}")
                row = json.loads((case_dir / "metrics.json").read_text(encoding="utf-8"))
                cache[batch] = row
                trials.append(row)
                (archive / f"{attention}_o{output}_trials.json").write_text(
                    json.dumps(trials, indent=2), encoding="utf-8",
                )
                print(f"  peak={row['peak_memory_gib']:.6f} GiB, fits={row['fits_memory']}", flush=True)
                return row

            largest, first_failure = find_max_batch(evaluate, guesses.get((attention, output), 16))
            if largest == 0:
                raise RuntimeError(f"Even batch 1 is infeasible for {attention}, output={output}")
            assert first_failure == largest + 1
            fitting = evaluate(largest)
            failing = evaluate(first_failure)
            summary = {
                "attention": attention,
                "prompt_tokens": 8192,
                "output_tokens": output,
                "capacity_gib": 80.0,
                "max_batch": largest,
                "peak_at_max_gib": fitting["peak_memory_gib"],
                "first_failing_batch": first_failure,
                "peak_at_next_gib": failing["peak_memory_gib"],
                "prefill_seconds_at_max": fitting["prefill_seconds"],
                "decode_ms_per_token_at_max": fitting["decode_ms_per_token"],
            }
            print(json.dumps(summary), flush=True)
            return summary
    with ThreadPoolExecutor(max_workers=4) as pool:
        summaries = list(pool.map(search, [(output, attention) for output in (128, 256)
                                          for attention in ("dense", "swa")]))
    (archive / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    with (archive / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Saved {archive}", flush=True)


if __name__ == "__main__":
    main()
