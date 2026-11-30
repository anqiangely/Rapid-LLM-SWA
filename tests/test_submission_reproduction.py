import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

import reproduce
import run_ablation_studies as ablations
import run_performance_studies as studies
import run_swa_evaluation as evaluation


ROOT = evaluation.ROOT
FINAL = ROOT / "results/final"
HISTORICAL = ROOT / "tests/fixtures/legacy"


def test_dense_cli_from_zip_style_directory(tmp_path):
    source = tmp_path / "source archive"
    external = tmp_path / "external output"
    source.mkdir()
    for path in (ROOT / "run_dense_baseline.py", ROOT / "run_swa_evaluation.py",
                 evaluation.SOURCE, evaluation.HARDWARE):
        target = source / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    # Stand in for simulator computation while exercising the real CLI and filesystem.
    (source / "run_perf.py").write_text(
        "import argparse\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--hardware_config', type=Path)\n"
        "p.add_argument('--model_config', type=Path)\n"
        "a = p.parse_args()\n"
        "assert a.hardware_config.is_file() and a.model_config.is_file()\n"
        "out = Path('output/LLM')\nout.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'report.txt').write_text('simulator stub')\n", encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, "-B", str(source / "run_dense_baseline.py")], cwd=tmp_path,
        env={**os.environ, "RAPID_PROJECT2_ARTIFACTS": str(external)}, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
    archive = external / "dense_baseline"
    assert reproduce.read_json(archive / "metadata.json")["commit"] == evaluation.NO_GIT_REVISION
    for output in (128, 256):
        case = archive / f"output_{output}"
        config = case / f"gemma_3_4b_dense_b16_s8192_o{output}.yaml"
        params = yaml.safe_load(config.read_text(encoding="utf-8"))["model_param"]
        assert (params["global_batch_size"], params["seq_len"], params["decode_len"]) == (16, 8192 + output, output)
        assert "window" not in params["attention"]
        assert (case / "LLM/report.txt").is_file()
    assert not (source / "output").exists()


def test_zip_skips_legacy_cache_that_requires_git(tmp_path, monkeypatch):
    folder = tmp_path / "ablation_studies"
    folder.mkdir()
    (folder / "metadata.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(studies, "ARTIFACTS", tmp_path)
    rows, reason = studies.legacy_index({"base_commit": evaluation.NO_GIT_REVISION}, {})
    assert rows == {}
    assert "Git metadata unavailable" in reason


def test_external_study_output_and_reuse_references(tmp_path, monkeypatch):
    monkeypatch.setattr(ablations, "ARTIFACTS", tmp_path)
    archive = tmp_path / "swa_evaluation"
    archive.mkdir()
    summary = archive / "summary.json"
    summary.write_bytes((FINAL / "required/summary.json").read_bytes())
    (archive / "metadata.json").write_text(json.dumps({"python": sys.version}), encoding="utf-8")
    cases, _ = ablations.make_plan()
    key = "dense_b16_s8192_o128"
    metrics, case_dir, origin = ablations.previous_results(cases, {})[key]
    template = yaml.safe_load(evaluation.SOURCE.read_text(encoding="utf-8"))
    result = ablations.decorate_result(cases[key], metrics, template, 2, "test", case_dir, origin)
    assert Path(result["case_directory"]) == archive / "dense_o128"
    assert Path(result["reused_from"]) == summary
    assert evaluation.artifact_reference(ROOT / "artifacts/example") == str(Path("artifacts/example"))


@pytest.mark.parametrize("kind", ["required", "capacity"])
@pytest.mark.parametrize("problem", ["Missing", "Duplicate", "Unexpected"])
def test_rejects_invalid_required_coverage(tmp_path, kind, problem):
    paths = {name: FINAL / name / "summary.json" for name in ("required", "capacity")}
    rows = reproduce.read_json(paths[kind])
    if problem == "Missing":
        rows.pop()
    elif problem == "Duplicate":
        rows.append(rows[0])
    else:
        rows.append({**rows[0], "output_tokens": 512})
    paths[kind] = tmp_path / f"{kind}.json"
    paths[kind].write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{kind}\.json:.*{problem} \[\('"):
        reproduce.verify_required(paths["required"], paths["capacity"])


@pytest.mark.parametrize("location", ["default", "relative", "external", "environment"])
def test_reproduction_workflow_with_archived_stage_outputs(tmp_path, monkeypatch, location):
    root = tmp_path / "source"
    stages = {
        "run_swa_evaluation.py": ("required/summary.json", "swa_evaluation/summary.json"),
        "run_max_batch_search.py": ("capacity/summary.json", "max_batch_search/summary.json"),
        "run_performance_studies.py": ("studies/data/checks.json", "presentation_studies/data/checks.json"),
        "validate_decode.py sampling": ("sampling/sampling.json", "sampling/sampling.json"),
    }
    seen = []
    argv = ["reproduce.py", "--name", "smoke"]
    output_root = root / "artifacts/reproduction"
    monkeypatch.delenv("RAPID_PROJECT2_ARTIFACTS", raising=False)
    if location == "relative":
        argv += ["--output-root", "other runs"]
        output_root = root / "other runs"
    elif location == "external":
        output_root = tmp_path / "external runs"
        argv += ["--output-root", str(output_root)]
    elif location == "environment":
        output_root = tmp_path / "artifact root" / "reproduction"
        monkeypatch.setenv("RAPID_PROJECT2_ARTIFACTS", str(output_root.parent))
    out = output_root / "smoke"
    historical = root / "tests/fixtures/legacy"
    historical.mkdir(parents=True)
    shutil.copyfile(HISTORICAL / "required_evaluation.json", historical / "required_evaluation.json")

    def run(command, *, cwd, env, **kwargs):
        assert cwd == out
        assert Path(env["RAPID_PROJECT2_ARTIFACTS"]) == out
        assert Path(command[2]).parent == root
        name = Path(command[2]).name
        if name == "validate_decode.py":
            name += f" {command[3]}"
        seen.append(name)
        if name in stages:
            source, destination = stages[name]
            target = cwd / destination
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(FINAL / source, target)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(reproduce, "ROOT", root)
    monkeypatch.setattr(evaluation, "ROOT", root)
    monkeypatch.setattr(reproduce.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", argv)
    reproduce.main()
    assert sorted(seen) == sorted([*stages, "plot_memory_breakdown.py", "validate_published_kv.py",
                                   "attention_reference.py", "validate_decode.py operators"])
    assert reproduce.read_json(out / "verification.json")["matches_merged_archive"] is reproduce.verify_required(
        FINAL / "required/summary.json", FINAL / "capacity/summary.json")


def test_merged_archive_passes_required_verification():
    assert reproduce.verify_required(HISTORICAL / "required_evaluation.json", HISTORICAL / "max_batch.json") is True


def test_corrected_timings_are_reported_as_historical_difference(tmp_path):
    rows = reproduce.read_json(HISTORICAL / "required_evaluation.json")
    rows[0]["decode_seconds"] *= 1.01
    rows[0]["decode_ms_per_token"] = 1000 * rows[0]["decode_seconds"] / rows[0]["output_tokens"]
    required = tmp_path / "required.json"
    required.write_text(json.dumps(rows), encoding="utf-8")
    assert reproduce.verify_required(required, HISTORICAL / "max_batch.json") is False


def test_required_verification_rejects_inconsistent_mean_latency(tmp_path):
    rows = reproduce.read_json(HISTORICAL / "required_evaluation.json")
    rows[0]["decode_ms_per_token"] *= 2
    required = tmp_path / "required.json"
    required.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent decode latency"):
        reproduce.verify_required(required, HISTORICAL / "max_batch.json")
