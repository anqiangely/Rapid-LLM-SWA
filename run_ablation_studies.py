"""Run one-factor SWA studies with source-checked caching and isolated workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from run_swa_evaluation import ARTIFACTS, HARDWARE, ROOT, SOURCE, artifact_reference, write_metadata


ARCHIVE = ARTIFACTS / "ablation_studies"
CONFIGS = ARCHIVE / "configs"


def make_plan():
    cases, sweeps = {}, {name: [] for name in ("context", "window", "pattern", "batch")}

    def add(sweep, batch, prompt, window=1024, interval=6):
        attention = "dense" if window is None else f"w{window}_g{interval}"
        key = f"{attention}_b{batch}_s{prompt}_o128"
        cases[key] = {"case_id": key, "batch": batch, "prompt_tokens": prompt,
                      "output_tokens": 128, "window_tokens": window,
                      "global_interval": 1 if window is None else interval}
        sweeps[sweep].append(key)

    for prompt in (512, 1024, 8192, 32768, 131072):
        add("context", 1, prompt, None)
        add("context", 1, prompt)
    for window in (None, 512, 1024, 4096, 65536):
        add("window", 1, 32768, window)
    add("pattern", 1, 32768, None)
    for interval in (2, 4, 6, 35):
        add("pattern", 1, 32768, 1024, interval)
    for batch in (1, 4, 8, 12, 14, 15, 16, 17, 18, 32, 64):
        add("batch", batch, 8192, None)
        add("batch", batch, 8192)
    return cases, sweeps


def source_fingerprint(hashes):
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def matching_metadata(metadata, hashes):
    return (metadata.get("python") == sys.version
            and all(metadata.get("source_sha256", {}).get(name) == digest
                    for name, digest in hashes.items()))


def previous_results(cases, hashes):
    found = {}
    for name in ("swa_evaluation", "max_batch_search"):
        folder = ARTIFACTS / name
        try:
            metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            if not matching_metadata(metadata, hashes):
                continue
            paths = [folder / "summary.json"] if name == "swa_evaluation" else sorted(folder.glob("*_trials.json"))
            for path in paths:
                for row in json.loads(path.read_text(encoding="utf-8")):
                    prefix = "dense" if row["attention"] == "dense" else "w1024_g6"
                    key = f"{prefix}_b{row['batch']}_s{row['prompt_tokens']}_o{row['output_tokens']}"
                    if key in cases:
                        case_name = f"{row['attention']}_o{row['output_tokens']}"
                        if name == "max_batch_search":
                            case_name += f"_b{row['batch']}"
                        found[key] = (row, folder / case_name, artifact_reference(path))
        except (OSError, ValueError, KeyError):
            continue
    return found


def decorate_result(spec, metrics, template, kv_precision, fingerprint, case_dir, reused_from=None):
    for name in ("batch", "prompt_tokens", "output_tokens"):
        if spec[name] != metrics[name]:
            raise ValueError(f"Cached/result input mismatch for {spec['case_id']}: {name}")
    params = template["model_param"]
    layers = params["num_layers"]
    interval = spec["global_interval"]
    globals_count = sum((i + 1) % interval == 0 for i in range(layers))
    locals_count = layers - globals_count
    context = spec["prompt_tokens"] + spec["output_tokens"]
    local_context = context if spec["window_tokens"] is None else min(context, spec["window_tokens"])
    token_bytes = (2 * spec["batch"] * params["attention"]["kv_heads"]
                   * params["attention"]["head_dim"] * kv_precision)
    row = {**metrics, **spec, "local_layers": locals_count, "global_layers": globals_count,
           "kv_cache_final_gib": token_bytes * (globals_count * context + locals_count * local_context) / 1024**3,
           "decode_tokens_per_second": spec["batch"] * spec["output_tokens"] / metrics["decode_seconds"],
           "output_tokens_per_second_including_prefill": spec["batch"] * spec["output_tokens"] / metrics["total_seconds"],
           "source_fingerprint": fingerprint, "reused_from": reused_from,
           "case_directory": artifact_reference(case_dir)}
    report = case_dir / "LLM/memory-summary/memory_capacity_comparison.txt"
    if report.is_file():
        for line in report.read_text(encoding="utf-8").splitlines():
            if line.startswith("Prefill peak memory usage"):
                row["prefill_peak_gib_reported"] = float(line.split(":")[1].split()[0])
            elif line.startswith("Final decode peak memory usage"):
                row["decode_peak_gib_reported"] = float(line.split(":")[1].split()[0])
    return row


def run_one(spec, template, kv_precision, fingerprint):
    case_dir = ARCHIVE / "cases" / spec["case_id"]
    case_dir.mkdir(parents=True, exist_ok=True)
    model = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    params = model["model_param"]
    params.update(global_batch_size=spec["batch"],
                  seq_len=spec["prompt_tokens"] + spec["output_tokens"], decode_len=spec["output_tokens"])
    if spec["window_tokens"] is None:
        params["attention"].pop("window")
    else:
        params["attention"]["window"] = {
            "window_size": spec["window_tokens"], "local_global_interval": spec["global_interval"],
            "last_layer_global": False,
        }
    config_path = CONFIGS / f"{spec['case_id']}.yaml"
    config_path.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
           "RAPID_VISUALIZE_GRAPHS": "0", "RAPID_PERSIST_ARTIFACT_VIZ": "0",
           "RAPID_DEBUG_MEMORY": "0", "RAPID_MEMORY_EVENT_LOGS": "0"}
    with (case_dir / "console.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [sys.executable, str(ROOT / "run_swa_evaluation.py"), "--case-config", str(config_path),
             "--case-dir", str(case_dir)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"Simulation failed: {case_dir / 'console.log'}")
    metrics = json.loads((case_dir / "metrics.json").read_text(encoding="utf-8"))
    row = decorate_result(spec, metrics, template, kv_precision, fingerprint, case_dir)
    (case_dir / "metrics.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def save_results(rows):
    ordered = [rows[key] for key in sorted(rows)]
    (ARCHIVE / "results.json").write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    fields = list(dict.fromkeys(name for row in ordered for name in row))
    with (ARCHIVE / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(ordered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="Rerun all cases without reusing results")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    os.chdir(ROOT)
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    CONFIGS.mkdir(parents=True, exist_ok=True)
    write_metadata(ARCHIVE)
    metadata_path = ARCHIVE / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    hashes = metadata["source_sha256"]
    fingerprint = source_fingerprint(hashes)
    metadata["experiment_source_sha256"] = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ("run_ablation_studies.py", "plot_ablation_studies.py")
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    cases, sweeps = make_plan()
    (ARCHIVE / "plan.json").write_text(json.dumps({"cases": cases, "sweeps": sweeps}, indent=2), encoding="utf-8")
    template = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    import config
    hardware = config.parse_config(str(HARDWARE), "hardware")
    kv_precision = hardware.sw_config.precision.kv_cache
    rows = {}
    if not args.force:
        for key, (metrics, case_dir, origin) in previous_results(cases, hashes).items():
            rows[key] = decorate_result(cases[key], metrics, template, kv_precision, fingerprint, case_dir, origin)
        for key in cases:
            path = ARCHIVE / "cases" / key / "metrics.json"
            if path.is_file():
                row = json.loads(path.read_text(encoding="utf-8"))
                if row.get("source_fingerprint") == fingerprint:
                    rows[key] = row
    pending = [spec for key, spec in cases.items() if key not in rows]
    print(f"{len(cases)} unique cases; {len(rows)} reused; {len(pending)} to simulate", flush=True)
    if rows:
        save_results(rows)
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, spec, template, kv_precision, fingerprint): spec for spec in pending}
        for future in as_completed(futures):
            spec = futures[future]
            try:
                row = future.result()
                rows[spec["case_id"]] = row
                save_results(rows)
                print(f"[{len(rows)}/{len(cases)}] {row['case_id']}: "
                      f"prefill={row['prefill_seconds']:.3f}s, decode={row['decode_ms_per_token']:.3f}ms, "
                      f"peak={row['peak_memory_gib']:.2f}GiB, fits={row['fits_memory']}", flush=True)
            except Exception as exc:
                errors.append(str(exc))
                print(f"FAILED {spec['case_id']}: {exc}", flush=True)
    if errors:
        raise SystemExit("\n".join(errors))
    assert len(rows) == len(cases)
    capacity = hardware.tech_config.DRAM.size / 1024**3
    assert set(rows) == set(cases)
    assert all(row["fits_memory"] == (row["peak_memory_gib"] <= capacity) for row in rows.values())
    assert all(all(row[field] == cases[key][field] for field in cases[key])
               for key, row in rows.items())
    assert all(abs(max(row["prefill_peak_gib_reported"], row["decode_peak_gib_reported"])
                   - row["peak_memory_gib"]) <= .0051 for row in rows.values())
    # Two neutral controls, checked at the experiment's full model size.
    for keys in (("dense_b1_s512_o128", "w1024_g6_b1_s512_o128"),
                 ("dense_b1_s32768_o128", "w65536_g6_b1_s32768_o128")):
        for metric in ("prefill_seconds", "decode_seconds", "peak_memory_gib"):
            assert rows[keys[0]][metric] == rows[keys[1]][metric], (keys, metric)
    (ARCHIVE / "checks.json").write_text(json.dumps({
        "unique_cases": len(rows), "inputs_match_plan": True,
        "capacity_flags_match_peaks": True, "phase_peaks_match_rounded_reports": True,
        "short_context_dense_equivalence": True, "full_window_dense_equivalence": True,
    }, indent=2), encoding="utf-8")
    from plot_ablation_studies import generate_figures
    generate_figures(ARCHIVE)
    print(f"Completed {ARCHIVE}", flush=True)


if __name__ == "__main__":
    main()
