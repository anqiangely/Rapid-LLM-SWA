"""Run the complete ECE201C Project 2 experiment and plotting workflow."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from run_swa_evaluation import ROOT, artifact_root


REQUIRED_CASES = {(mode, output) for mode in ("dense", "swa") for output in (128, 256)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_required_cases(path):
    rows = read_json(path)
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected an array of workload records")
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("attention"), str)
                or type(row.get("output_tokens")) is not int):
            raise ValueError(f"{path}: workload records must give attention and integer output_tokens")
    cases = [(row["attention"], row["output_tokens"]) for row in rows]
    counts = Counter(cases)
    missing = REQUIRED_CASES - counts.keys()
    duplicates = {case for case, count in counts.items() if count > 1}
    unexpected = counts.keys() - REQUIRED_CASES
    if missing or duplicates or unexpected:
        raise ValueError(f"{path}: invalid workload coverage. Missing {sorted(missing)}. "
                         f"Duplicate {sorted(duplicates)}. Unexpected {sorted(unexpected)}.")
    return dict(zip(cases, rows))


def verify_required(required_path, capacity_path):
    required = load_required_cases(required_path)
    capacity = load_required_cases(capacity_path)
    archive = ROOT / "tests/fixtures/legacy"
    reference = archive / "required_evaluation.json"
    historical = load_required_cases(reference) if reference.is_file() else None
    matches_historical = True if historical is not None else None
    for case, row in required.items():
        if (row["batch"], row["prompt_tokens"]) != (16, 8192):
            raise ValueError(f"{required_path}: {case} must use batch 16 and prompt 8192")
        if row["fits_memory"] is not (case[0] == "swa"):
            raise ValueError(f"{required_path}: unexpected memory feasibility for {case}")
        for key in ("prefill_seconds", "decode_seconds", "peak_memory_gib"):
            if not math.isfinite(row[key]) or row[key] <= 0:
                raise ValueError(f"{required_path}: invalid {key} for {case}")
        if not math.isclose(row["decode_ms_per_token"],
                            1000 * row["decode_seconds"] / case[1], rel_tol=1e-12):
            raise ValueError(f"{required_path}: inconsistent decode latency for {case}")
        if historical is not None:
            for key in ("prefill_seconds", "decode_seconds", "peak_memory_gib"):
                original = historical[case][key]
                if not math.isclose(row[key], original, rel_tol=1e-12):
                    matches_historical = False
    for case, row in capacity.items():
        expected = 14 if case[0] == "dense" else 17
        if (row["prompt_tokens"], row["capacity_gib"]) != (8192, 80):
            raise ValueError(f"{capacity_path}: {case} must use prompt 8192 and capacity 80 GiB")
        if ((row["max_batch"], row["first_failing_batch"]) != (expected, expected + 1)
                or not row["peak_at_max_gib"] <= 80 < row["peak_at_next_gib"]):
            raise ValueError(f"{capacity_path}: invalid capacity boundary for {case}")
    # Historical timings predate the batch-aware LM head and discrete sum fix.
    # Record differences rather than requiring reproduction of known old behavior.
    return matches_historical


def verify(out):
    matches_archive = verify_required(out / "swa_evaluation/summary.json", out / "max_batch_search/summary.json")
    studies = read_json(out / "presentation_studies/data/checks.json")
    assert studies["new_simulations"] == studies["unique_simulated_or_verified_cases"]
    assert studies["verified_legacy_cases"] == 0
    assert studies["all_capacity_boundaries_verified"] and studies["short_and_full_window_controls"]
    assert studies["infeasible_pair_speedups_are_null"]
    sampling = read_json(out / "sampling/sampling.json")["cases"]
    assert abs(sampling["saturation_aware"]["difference_vs_all_steps_seconds"]) < 1e-12
    assert abs(sampling["endpoint_only"]["difference_vs_all_steps_seconds"]) > 1e-6
    (out / "verification.json").write_text(json.dumps(dict(
        matches_merged_archive=matches_archive, required_capacity_boundaries=True,
        sampling_knee_matches_all_steps=True, performance_studies=studies,
    ), indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1),
                        help="Number of study workers (default: up to eight).")
    parser.add_argument("--name", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
                        help="New directory name under the reproduction output root.")
    parser.add_argument("--output-root", type=Path,
                        help="Parent for named runs (a repository-relative or absolute path).")
    args = parser.parse_args()
    if args.workers < 1 or not args.name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
                                                for c in args.name):
        parser.error("Provide a positive worker count and a name using letters, digits, hyphens or underscores.")
    output_root = (ROOT / args.output_root).resolve() if args.output_root else artifact_root() / "reproduction"
    out = output_root / args.name
    out.mkdir(parents=True, exist_ok=False)
    env = {key: value for key, value in os.environ.items() if not key.startswith("RAPID_")}
    env.update(RAPID_PROJECT2_ARTIFACTS=str(out), PYTHONUTF8="1", PYTHONHASHSEED="0", MPLBACKEND="Agg",
               RAPID_VISUALIZE_GRAPHS="0", RAPID_PERSIST_ARTIFACT_VIZ="0", RAPID_MEMORY_EVENT_LOGS="0")
    print(f"Results directory: {out}", flush=True)

    def run(script, *arguments):
        name = Path(script).stem + (f"_{arguments[0]}" if script == "validate_decode.py" else "")
        log = out / f"{name}.log"
        print(f"Running {script} {' '.join(arguments)} (log: {log.name})", flush=True)
        with log.open("w", encoding="utf-8") as stream:
            command = [sys.executable, "-B", str(ROOT / script), *arguments]
            completed = subprocess.run(command, cwd=out, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise SystemExit(f"{script} exited with code {completed.returncode}. See {log}")
        print(f"Completed {name}", flush=True)

    # The broad study has no dependency on required evaluation or validation outputs.
    with ThreadPoolExecutor(max_workers=1) as pool:
        performance = pool.submit(run, "run_performance_studies.py", "--workers", str(args.workers))
        run("run_swa_evaluation.py", "--workers", str(min(args.workers, 4)))
        run("run_max_batch_search.py")
        run("plot_memory_breakdown.py")
        run("validate_published_kv.py")
        run("attention_reference.py")
        run("validate_decode.py", "operators")
        run("validate_decode.py", "sampling")
        performance.result()
    try:
        verify(out)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Reproduction verification failed: {error}") from error
    print(f"Reproduction complete: {out}", flush=True)


if __name__ == "__main__":
    main()
