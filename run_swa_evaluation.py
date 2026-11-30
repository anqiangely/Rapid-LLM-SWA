"""Reproduce the four required dense/SWA timing and memory comparisons."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir

import yaml


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "configs/model-config/course_project/gemma_3_4b_inf.yaml"
HARDWARE = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
NO_GIT_REVISION = "source archive (no Git metadata)"


def artifact_root():
    return (ROOT / os.environ.get("RAPID_PROJECT2_ARTIFACTS", "artifacts")).resolve()


ARTIFACTS = artifact_root()


def artifact_reference(path):
    """Keep existing repository-relative references and use absolute external paths."""
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def source_revision():
    if not (ROOT / ".git").exists():
        return NO_GIT_REVISION
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "rev-parse", "HEAD"], cwd=ROOT, text=True,
    ).strip()


def write_metadata(archive):
    sources = [
        "config.py", "train_timing.py", "inference_timing.py", "llm_util.py",
        "memory_estimation.py", "simulate_train_graph.py", "simulate_inference_graph.py",
        "run_swa_evaluation.py", str(SOURCE.relative_to(ROOT)), str(HARDWARE.relative_to(ROOT)),
    ]
    metadata = {
        "python": sys.version,
        "base_commit": source_revision(),
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources
        },
    }
    (archive / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def run_case(config_path, case_dir):
    import config
    from inference_timing import TimeCalculationLLMInference

    case_dir.mkdir(parents=True, exist_ok=True)
    model = config.parse_config(str(config_path), "LLM")
    hardware = config.parse_config(str(HARDWARE), "hardware")
    config.validate_configs(hardware, model)
    tc = TimeCalculationLLMInference(hardware, model, "LLM", output_dir=str(case_dir / "LLM"))
    with chdir(case_dir):
        metrics = tc.calc_total_inference_time()
    row = {
        "attention": "swa" if model.model_config.attention.window else "dense",
        "batch": model.model_config.global_batch_size,
        "prompt_tokens": model.model_config.seq_len - model.model_config.decode_len,
        "output_tokens": model.model_config.decode_len,
        "prefill_seconds": metrics["prefill_time"],
        "decode_seconds": metrics["decode_time"],
        "decode_ms_per_token": 1000 * metrics["decode_time"] / model.model_config.decode_len,
        "decode_tokens_per_second": (model.model_config.global_batch_size * model.model_config.decode_len
                                     / metrics["decode_time"]),
        "time_to_first_token_seconds": metrics["time_to_first_token"],
        "total_seconds": metrics["total_inference_time"],
        "peak_memory_gib": tc.memory_peak_gb,
        "fits_memory": not tc.memory_capacity_exceeded,
    }
    report = case_dir / "LLM/memory-summary/memory_capacity_comparison.txt"
    for line in report.read_text(encoding="utf-8").splitlines():
        if line.startswith("Prefill peak memory usage"):
            row["prefill_peak_gib_reported"] = float(line.split(":")[1].split()[0])
        elif line.startswith("Final decode peak memory usage"):
            row["decode_peak_gib_reported"] = float(line.split(":")[1].split()[0])
    row.update({key: value for key, value in metrics.items() if key.startswith("kv_cache_")})
    (case_dir / "metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-config", type=Path)
    parser.add_argument("--case-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.case_config:
        if args.case_dir is None:
            parser.error("--case-dir is required with --case-config")
        run_case(args.case_config.resolve(), args.case_dir.resolve())
        return

    if args.workers < 1:
        parser.error("--workers must be positive")
    archive = ARTIFACTS / "swa_evaluation"
    configs = archive / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    archive.mkdir(parents=True, exist_ok=True)
    write_metadata(archive)
    def evaluate(case):
            output, attention = case
            model = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
            params = model["model_param"]
            params.update(global_batch_size=16, seq_len=8192 + output, decode_len=output)
            if attention == "dense":
                params["attention"].pop("window")
            config_path = configs / f"gemma_3_4b_{attention}_b16_s8192_o{output}.yaml"
            config_path.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
            case_dir = archive / f"{attention}_o{output}"
            case_dir.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(Path(__file__).resolve()),
                       "--case-config", str(config_path), "--case-dir", str(case_dir)]
            print(f"Running {attention}, output={output}", flush=True)
            with (case_dir / "console.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                        env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
            if result.returncode:
                raise SystemExit(f"Run failed: {case_dir / 'console.log'}")
            row = json.loads((case_dir / "metrics.json").read_text(encoding="utf-8"))
            print(json.dumps(row), flush=True)
            return row
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate, [(output, attention) for output in (128, 256)
                                       for attention in ("dense", "swa")]))
    (archive / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (archive / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {archive}", flush=True)


if __name__ == "__main__":
    main()
