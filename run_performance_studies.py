"""Paired latency sweeps and verified capacity searches for SWA performance."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import RLock

import yaml

from run_ablation_studies import decorate_result
from run_max_batch_search import find_max_batch
from run_swa_evaluation import (ARTIFACTS, HARDWARE, NO_GIT_REVISION, ROOT, SOURCE,
                                artifact_reference, source_revision)


ARCHIVE = ARTIFACTS / "performance_studies"
PACKET = ARTIFACTS / "presentation_studies"
CONTEXTS = (512, 1024, 4096, 8192, 16384, 32768, 65536, 131072)
BATCH_CONTEXTS = (1024, 8192, 32768)
BATCHES = (1, 2, 4, 8, 12, 14, 15, 16, 17, 18, 32, 64)
CONTEXT_BATCHES = (1, 4, 8)
PARAMETER_CONTEXTS = (8192, 32768)
WINDOWS = (256, 512, 1024, 2048, 4096, 8192, 65536)
INTERVALS = (2, 4, 6, 12, 35)
AUDIT_CASES = {
    "dense_b1_s512_o128", "w1024_g6_b1_s512_o128",
    "dense_b16_s8192_o128", "w1024_g6_b16_s8192_o128",
    "w65536_g6_b1_s32768_o128",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spec(batch, prompt, window=1024, interval=6):
    prefix = "dense" if window is None else f"w{window}_g{interval}"
    return {"case_id": f"{prefix}_b{batch}_s{prompt}_o128", "batch": batch,
            "prompt_tokens": prompt, "output_tokens": 128, "window_tokens": window,
            "global_interval": 1 if window is None else interval}


def model_for(case, template):
    model = deepcopy(template)
    p = model["model_param"]
    p.update(global_batch_size=case["batch"], seq_len=case["prompt_tokens"] + 128, decode_len=128)
    if case["window_tokens"] is None:
        p["attention"].pop("window", None)
    else:
        p["attention"]["window"] = {"window_size": case["window_tokens"],
                                     "local_global_interval": case["global_interval"],
                                     "last_layer_global": False}
    return model


def make_plan():
    cases = {}
    sweeps = {name: [] for name in ("window", "pattern", "batch", "context")}
    profiles = {}

    def add(sweep, case):
        cases[case["case_id"]] = case
        if case["case_id"] not in sweeps[sweep]:
            sweeps[sweep].append(case["case_id"])

    def capacity(sweep, case):
        key = case["case_id"].replace("_b1_", "_")
        if key not in profiles:
            profiles[key] = {"profile_id": key, "spec_b1": case, "studies": []}
        if sweep not in profiles[key]["studies"]:
            profiles[key]["studies"].append(sweep)

    for prompt in CONTEXTS:
        for batch in CONTEXT_BATCHES:
            # Keep one point beyond the useful domain for each fixed batch.
            if (batch == 4 and prompt > 65536) or (batch == 8 and prompt > 32768):
                continue
            for window in (None, 1024):
                add("context", spec(batch, prompt, window))
        for window in (None, 1024):
            capacity("context", spec(1, prompt, window))
    for prompt in BATCH_CONTEXTS:
        scan = BATCHES if prompt == 1024 else (BATCHES[:-2] if prompt == 8192 else (1, 2, 3, 4, 5))
        for batch in scan:
            for window in (None, 1024):
                add("batch", spec(batch, prompt, window))
    for prompt in PARAMETER_CONTEXTS:
        for window in (None, *WINDOWS):
            case = spec(1, prompt, window)
            add("window", case)
            capacity("window", case)
        add("pattern", spec(1, prompt, None))
        capacity("pattern", spec(1, prompt, None))
        for interval in INTERVALS:
            case = spec(1, prompt, 1024, interval)
            add("pattern", case)
            capacity("pattern", case)
    return {"cases": cases, "sweeps": sweeps, "capacity_profiles": profiles,
            "controls": {"model": "Gemma 3 4B text", "hardware": "course A100 80 GiB",
                         "precision": "BF16", "output_tokens": 128,
                         "latency_parameter_batch": 1,
                         "workload_window": 1024, "workload_global_interval": 6,
                         "latency_domain": "Keep feasible range and adjacent failures; preserve already completed remote theoretical points as supplemental data",
                         "capacity_scope": "full prefill + decode workflow"}}


def metadata():
    runtime = [p for p in ROOT.glob("*.py")
               if not p.name.startswith(("run_", "plot_", "validate_"))]
    runtime += [ROOT / "run_swa_evaluation.py", SOURCE, HARDWARE]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in runtime}
    info = {"python": sys.version, "source_sha256": hashes,
            "base_commit": source_revision(),
            "experiment_source_sha256": {name: digest(ROOT / name) for name in
                                         ("run_performance_studies.py", "plot_performance_studies.py")}}
    info["fingerprint"] = hashlib.sha256(json.dumps(
        {"python": sys.version, "runtime": hashes}, sort_keys=True).encode()).hexdigest()
    return info


def write_table(folder, stem, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (folder / f"{stem}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def legacy_index(info, template):
    """Accept recorded legacy hashes plus unchanged unrecorded tracked dependencies."""
    folder = ARTIFACTS / "ablation_studies"
    if not (folder / "metadata.json").is_file():
        return {}, "No earlier ablation runs in this output directory"
    if info["base_commit"] == NO_GIT_REVISION:
        return {}, "Git metadata unavailable to verify unrecorded runtime dependencies"
    previous = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if previous.get("python") != sys.version or previous.get("base_commit") != info["base_commit"]:
        return {}, "Python/base commit mismatch"
    if any(digest(ROOT / name) != value for name, value in previous["source_sha256"].items()):
        return {}, "Recorded source/configuration hash mismatch"
    changed = subprocess.check_output(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", "diff", "--name-only", "HEAD", "--", "*.py"],
        cwd=ROOT, text=True).splitlines()
    recorded = {name.replace("\\", "/") for name in previous["source_sha256"]}
    runtime_names = {name.replace("\\", "/") for name in info["source_sha256"]}
    if any(name in runtime_names and name not in recorded for name in changed):
        return {}, "A runtime dependency omitted from legacy metadata has changed"
    found = {}
    for row in json.loads((folder / "results.json").read_text(encoding="utf-8")):
        if row["output_tokens"] != 128:
            continue
        case = spec(row["batch"], row["prompt_tokens"], row["window_tokens"], row["global_interval"])
        case_dir = ROOT / row["case_directory"]
        if case_dir.parent.name == "max_batch_search":
            config_path = ARTIFACTS / "max_batch_search/configs" / f"{case_dir.name}.yaml"
        elif case_dir.parent.name == "swa_evaluation":
            config_path = ARTIFACTS / "swa_evaluation/configs" / (
                f"gemma_3_4b_{row['attention']}_b16_s8192_o128.yaml")
        else:
            config_path = ARCHIVE.parent / "ablation_studies/configs" / f"{case['case_id']}.yaml"
        if not config_path.is_file():
            continue
        if yaml.safe_load(config_path.read_text(encoding="utf-8")) != model_for(case, template):
            continue
        if not (case_dir / "metrics.json").is_file():
            continue
        found[case["case_id"]] = (row, case_dir, config_path)
    return found, "Recorded hashes/Python/base commit and exact YAML checked; unrecorded tracked runtime dependencies unchanged"


def comparisons(plan, rows):
    paired = []
    for name, keys in plan["sweeps"].items():
        for key in keys:
            row = rows[key]
            if row["attention"] == "dense":
                continue
            dense = rows[spec(row["batch"], row["prompt_tokens"], None)["case_id"]]
            valid = row["fits_memory"] and dense["fits_memory"]
            paired.append({"study": name, "swa_case": key, "dense_case": dense["case_id"],
                           "batch": row["batch"], "prompt_tokens": row["prompt_tokens"],
                           "window_tokens": row["window_tokens"], "global_interval": row["global_interval"],
                           "both_fit": valid,
                           "prefill_speedup": dense["prefill_seconds"] / row["prefill_seconds"] if valid else None,
                           "decode_speedup": dense["decode_seconds"] / row["decode_seconds"] if valid else None,
                           "dense_fits": dense["fits_memory"], "swa_fits": row["fits_memory"]})
    return paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    os.chdir(ROOT)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    info = metadata()
    fingerprint = info["fingerprint"]
    template = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    plan = make_plan()
    legacy, verification = legacy_index(info, template)
    info["legacy_cache_verification"] = verification
    import config
    from inference_timing import TimeCalculationLLMInference
    from memory_estimation import MemoryEstimator
    hardware = config.parse_config(str(HARDWARE), "hardware")
    kv_precision = hardware.sw_config.precision.kv_cache
    capacity_gib = hardware.tech_config.DRAM.size / 1024**3
    tc = TimeCalculationLLMInference(hardware, config.parse_config(str(SOURCE), "LLM"), "LLM",
                                   output_dir=str(ARCHIVE / "metadata_memory"))
    data = MemoryEstimator(tc).build_memory_data(mode="inference", batch_size=1,
                                               seq_len=8192, kv_cache_tokens=8192)
    static_gib = (data["weight_mem_per_layer_dense"] * tc.num_layers
                  + sum(data["extra_static_bytes_per_device"].values())) / 1024**3
    info.update(capacity_gib=capacity_gib, static_gib_for_search_seed=static_gib)
    (ARCHIVE / "metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (ARCHIVE / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    rows, audits, capacities = {}, [], []
    lock = RLock()

    def save():
        write_table(ARCHIVE, "results", [rows[k] for k in sorted(rows)])

    def ensure(case):
        key = case["case_id"]
        with lock:
            if key in rows:
                return rows[key]
        own = ARCHIVE / "cases" / key
        own.mkdir(parents=True, exist_ok=True)
        configuration = model_for(case, template)
        (own / "model_config.yaml").write_text(yaml.safe_dump(configuration, sort_keys=False), encoding="utf-8")
        resume = own / "metrics.json"
        if resume.is_file():
            old = json.loads(resume.read_text(encoding="utf-8"))
            if old.get("source_fingerprint") == fingerprint:
                assert all(old[field] == case[field] for field in case)
                if key in legacy and old.get("execution_origin") == "new_simulation":
                    for metric in ("prefill_seconds", "decode_seconds", "peak_memory_gib"):
                        assert math.isclose(old[metric], legacy[key][0][metric], rel_tol=1e-12, abs_tol=1e-12)
                    audits.append({"case_id": key, "matches_legacy": True})
                with lock:
                    rows[key] = old
                    return old
        reuse = key in legacy and key not in AUDIT_CASES
        if reuse:
            old, original_dir, original_config = legacy[key]
            row = decorate_result(case, old, template, kv_precision, fingerprint, original_dir,
                                  artifact_reference(original_dir))
            row["case_directory"] = artifact_reference(own)
            row["execution_origin"] = "verified_legacy"
            for name in ("console.log",):
                shutil.copy2(original_dir / name, own / name)
            report = original_dir / "LLM/memory-summary/memory_capacity_comparison.txt"
            shutil.copy2(report, own / "memory_summary.txt")
            assert yaml.safe_load(original_config.read_text(encoding="utf-8")) == configuration
        else:
            env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
                   "RAPID_VISUALIZE_GRAPHS": "0", "RAPID_PERSIST_ARTIFACT_VIZ": "0",
                   "RAPID_DEBUG_MEMORY": "0", "RAPID_MEMORY_EVENT_LOGS": "0"}
            with (own / "console.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run([sys.executable, str(ROOT / "run_swa_evaluation.py"),
                                            "--case-config", str(own / "model_config.yaml"),
                                            "--case-dir", str(own)], cwd=ROOT, env=env,
                                           stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f"Simulation failed: {own / 'console.log'}")
            raw = json.loads(resume.read_text(encoding="utf-8"))
            row = decorate_result(case, raw, template, kv_precision, fingerprint, own)
            row["execution_origin"] = "new_simulation"
            report = own / "LLM/memory-summary/memory_capacity_comparison.txt"
            shutil.copy2(report, own / "memory_summary.txt")
            if key in legacy:
                reference = legacy[key][0]
                for metric in ("prefill_seconds", "decode_seconds", "peak_memory_gib"):
                    assert math.isclose(row[metric], reference[metric], rel_tol=1e-12, abs_tol=1e-12), (key, metric)
                with lock:
                    audits.append({"case_id": key, "matches_legacy": True})
        for field in ("batch", "prompt_tokens", "output_tokens"):
            assert row[field] == case[field]
        assert row["attention"] == ("dense" if case["window_tokens"] is None else "swa")
        assert row["fits_memory"] == (row["peak_memory_gib"] <= capacity_gib)
        assert abs(max(row["prefill_peak_gib_reported"], row["decode_peak_gib_reported"])
                   - row["peak_memory_gib"]) <= .0051
        row["memory_bottleneck_reported"] = ("prefill" if row["prefill_peak_gib_reported"]
                                              >= row["decode_peak_gib_reported"] else "decode")
        resume.write_text(json.dumps(row, indent=2), encoding="utf-8")
        with lock:
            rows[key] = row
            save()
            print(f"[{len(rows)} cases] {key}: prefill={row['prefill_seconds']:.4f}s, "
                  f"decode={row['decode_ms_per_token']:.4f}ms, peak={row['peak_memory_gib']:.3f}GiB "
                  f"({row['execution_origin']})", flush=True)
        return row

    # Retain successful runs from the initial wider design without scheduling more remote OOM points.
    for path in sorted((ARCHIVE / "cases").glob("*/metrics.json")):
        if path.parent.name in plan["cases"]:
            continue
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("source_fingerprint") == fingerprint:
            rows[old["case_id"]] = old
    print(f"Latency design: {len(plan['cases'])} unique cases; capacity design: "
          f"{len(plan['capacity_profiles'])} distinct profiles", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(ensure, case) for case in plan["cases"].values()]
        for job in as_completed(jobs):
            job.result()

    def search(profile):
        base = profile["spec_b1"]
        one = ensure(base)
        per_request = one["peak_memory_gib"] - static_gib
        seed = max(1, math.floor((capacity_gib - static_gib) / per_request))

        def evaluate(batch):
            return ensure(spec(batch, base["prompt_tokens"], base["window_tokens"], base["global_interval"]))

        largest, failure = find_max_batch(evaluate, seed)
        fitting = evaluate(largest) if largest else None
        failing = evaluate(failure)
        assert failure == largest + 1 and not failing["fits_memory"]
        assert fitting is None or fitting["fits_memory"]
        result = {"profile_id": profile["profile_id"], "studies": profile["studies"],
                  "attention": one["attention"], "prompt_tokens": base["prompt_tokens"],
                  "output_tokens": 128, "window_tokens": base["window_tokens"],
                  "global_interval": base["global_interval"],
                  "local_layers": one["local_layers"], "global_layers": one["global_layers"],
                  "capacity_gib": capacity_gib, "max_batch": largest, "first_failing_batch": failure,
                  "peak_at_max_gib": fitting["peak_memory_gib"] if fitting else None,
                  "peak_at_next_gib": failing["peak_memory_gib"],
                  "fitting_case": fitting["case_id"] if fitting else None,
                  "failing_case": failing["case_id"],
                  "limiting_phase_reported": (fitting or failing)["memory_bottleneck_reported"],
                  "boundary_verified": True}
        with lock:
            capacities.append(result)
            write_table(ARCHIVE, "capacities", sorted(capacities, key=lambda r: r["profile_id"]))
            print(f"CAPACITY {profile['profile_id']}: B={largest}, next={failure}, "
                  f"limiter={result['limiting_phase_reported']}", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(search, p) for p in plan["capacity_profiles"].values()]
        for job in as_completed(jobs):
            job.result()

    # Put both modes at each capacity boundary on batch plots for fair paired comparisons.
    additions = []
    for prompt in BATCH_CONTEXTS:
        bounds = [r for r in capacities if r["prompt_tokens"] == prompt and "context" in r["studies"]]
        extra_batches = {r[field] for r in bounds for field in ("max_batch", "first_failing_batch") if r[field] > 0}
        for batch in sorted(extra_batches):
            for window in (None, 1024):
                case = spec(batch, prompt, window)
                plan["cases"][case["case_id"]] = case
                if case["case_id"] not in plan["sweeps"]["batch"]:
                    plan["sweeps"]["batch"].append(case["case_id"])
                additions.append(case)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for job in as_completed([pool.submit(ensure, case) for case in additions]):
            job.result()

    for r in rows.values():
        plan["cases"][r["case_id"]] = {k: r[k] for k in
                                             ("case_id", "batch", "prompt_tokens", "output_tokens",
                                              "window_tokens", "global_interval")}
    paired = comparisons(plan, rows)
    write_table(ARCHIVE, "comparisons", paired)
    (ARCHIVE / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    neutral_pairs = [(spec(1, 512, None), spec(1, 512))]
    neutral_pairs += [(spec(1, s, None), spec(1, s, 65536)) for s in PARAMETER_CONTEXTS]
    for dense, neutral in neutral_pairs:
        for metric in ("prefill_seconds", "decode_seconds", "peak_memory_gib"):
            assert rows[dense["case_id"]][metric] == rows[neutral["case_id"]][metric]
    checks = {"unique_simulated_or_verified_cases": len(rows), "capacity_profiles": len(capacities),
              "new_simulations": sum(r["execution_origin"] == "new_simulation" for r in rows.values()),
              "verified_legacy_cases": sum(r["execution_origin"] == "verified_legacy" for r in rows.values()),
              "input_and_exact_yaml_checks": True, "exact_peak_capacity_flags": True,
              "all_capacity_boundaries_verified": True, "short_and_full_window_controls": True,
              "infeasible_pair_speedups_are_null": all(r["prefill_speedup"] is None and r["decode_speedup"] is None
                                                        for r in paired if not r["both_fit"]),
              "fresh_legacy_audits": audits}
    (ARCHIVE / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    for folder in (PACKET / "data", PACKET / "evidence"):
        folder.mkdir(parents=True, exist_ok=True)
    for name in ("results.json", "results.csv", "capacities.json", "capacities.csv", "comparisons.json",
                 "comparisons.csv", "plan.json", "metadata.json", "checks.json"):
        shutil.copy2(ARCHIVE / name, PACKET / "data" / name)
    for key in rows:
        destination = PACKET / "evidence" / key
        destination.mkdir(parents=True, exist_ok=True)
        for name in ("metrics.json", "model_config.yaml", "console.log", "memory_summary.txt"):
            shutil.copy2(ARCHIVE / "cases" / key / name, destination / name)
    from plot_performance_studies import generate_figures
    generate_figures(PACKET)
    print(json.dumps(checks, indent=2), flush=True)
    print(f"Completed: {PACKET}", flush=True)


if __name__ == "__main__":
    main()
