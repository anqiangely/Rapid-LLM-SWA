"""Check experiment controls and the distinction between latency and throughput."""
import sys
from pathlib import Path

import pytest

from run_ablation_studies import decorate_result, make_plan, matching_metadata


def test_sweeps_change_only_the_named_factor():
    cases, sweeps = make_plan()
    assert len(cases) == 36
    for name, changing in (("context", "prompt_tokens"), ("window", "window_tokens"),
                           ("pattern", "global_interval"), ("batch", "batch")):
        specs = [cases[key] for key in sweeps[name]]
        for field in ("batch", "prompt_tokens", "output_tokens", "window_tokens", "global_interval"):
            # Dense is the reference; window=None/interval=1 identifies that reference.
            active = [row for row in specs if row["window_tokens"] is not None]
            if field != changing:
                assert len({row[field] for row in active}) == 1, (name, field)
        assert any(row["window_tokens"] is None for row in specs)
    assert cases["w65536_g6_b1_s32768_o128"]["window_tokens"] >= 32768 + 128
    assert cases["w1024_g35_b1_s32768_o128"]["global_interval"] > 34


def test_cache_rejects_source_or_python_changes():
    hashes = {"config.py": "original", "inference_timing.py": "original"}
    good = {"python": sys.version, "source_sha256": hashes.copy()}
    assert matching_metadata(good, hashes)
    assert not matching_metadata({**good, "python": "different"}, hashes)
    assert not matching_metadata(good, {**hashes, "config.py": "changed"})


def test_derived_metrics_count_batch_outputs_and_both_kv_tensors(tmp_path):
    spec = {"case_id": "example", "batch": 4, "prompt_tokens": 8192, "output_tokens": 128,
            "window_tokens": 1024, "global_interval": 6}
    metrics = {"batch": 4, "prompt_tokens": 8192, "output_tokens": 128,
               "decode_seconds": 2, "total_seconds": 10}
    template = {"model_param": {"num_layers": 34, "attention": {"kv_heads": 4, "head_dim": 256}}}
    # Use a path under the repository so the saved relative path is meaningful.
    directory = Path(__file__).resolve().parents[1] / "artifacts/ablation_studies/test_unused"
    row = decorate_result(spec, metrics, template, 2, "hash", directory)
    assert row["decode_tokens_per_second"] == 256
    assert row["output_tokens_per_second_including_prefill"] == 51.2
    assert (row["local_layers"], row["global_layers"]) == (29, 5)
    assert row["kv_cache_final_gib"] == 2 * 4 * 4 * 256 * 2 * (29 * 1024 + 5 * 8320) / 1024**3
    with pytest.raises(ValueError, match="input mismatch"):
        decorate_result(spec, {**metrics, "batch": 8}, template, 2, "hash", directory)
