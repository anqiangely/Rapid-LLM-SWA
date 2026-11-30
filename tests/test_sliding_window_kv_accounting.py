"""Independent per-position references for logical KV telemetry, not HBM traffic."""
from types import SimpleNamespace
import json
from pathlib import Path

import pytest

from config import AttentionWindowConfig
from inference_timing import TimeCalculationLLMInference

GIB = 2**30


def timing(*, prompt=8192, decode=128, batch=16, layers=34, window=1024,
           interval=6, last=False, disabled=False, kv_heads=4, precision=2):
    tc = object.__new__(TimeCalculationLLMInference)
    tc.seq_len = prompt + decode
    tc.model = SimpleNamespace(decode_len=decode)
    tc.num_layers, tc.num_heads, tc.kv_heads, tc.head_dim = layers, 8, kv_heads, 256
    tc.hidden_dim, tc.attention_type = 2560, "gqa" if kv_heads != 8 else "mha"
    tc.precision = SimpleNamespace(kv_cache=precision)
    tc.disable_kv_cache = disabled
    tc._effective_transformer_batch = lambda: batch
    tc.calc_time = lambda: (1.25, 0.0)
    tc.calc_decode_time = lambda: (2.5, 0.0, [])
    configured_window = None if window is None else AttentionWindowConfig(window, interval, last)
    tc._raw_model_config = SimpleNamespace(model_config=SimpleNamespace(
        attention=SimpleNamespace(window=configured_window)))
    return tc


def explicit_reference(prompt, decode, batch, layers, window, interval, last, kv_heads=4, precision=2):
    """Enumerate each layer and retained/read position without the closed form."""
    token = 2 * batch * kv_heads * 256 * precision

    def entries(layer, context):
        global_layer = window is None or (layer + 1) % interval == 0 or (last and layer == layers - 1)
        start = 0 if global_layer else max(0, context - window)
        return len(range(start, context))

    return {
        "kv_cache_prefill_resident_bytes": token * sum(entries(i, prompt) for i in range(layers)),
        "kv_cache_final_resident_bytes": token * sum(entries(i, prompt + decode) for i in range(layers)),
        "kv_cache_decode_logical_fetch_bytes": token * sum(
            entries(i, prompt + t + 1) for i in range(layers) for t in range(decode)),
    }


@pytest.mark.parametrize("prompt,decode,window,interval,last", [
    (2, 4, None, 2, False), (2, 4, 4, 2, False),
    (4, 3, 4, 2, False), (8, 3, 4, 2, False),
    (2, 4, 16, 2, False), (2, 4, 4, 1, False),
    (2, 4, 4, 8, False), (2, 4, 4, 2, True),
    (2, 0, 4, 2, False), (0, 4, 2, 2, False),
    (3, 5, 1, 2, False),
])
@pytest.mark.parametrize("kv_heads,precision", [(4, 2), (8, 1)])
def test_matches_independent_position_enumeration(prompt, decode, window, interval, last, kv_heads, precision):
    tc = timing(prompt=prompt, decode=decode, batch=3, layers=5, window=window,
                interval=interval, last=last, kv_heads=kv_heads, precision=precision)
    actual = tc.calc_total_inference_time()
    expected = explicit_reference(prompt, decode, 3, 5, window, interval, last, kv_heads, precision)
    assert {k: actual[k] for k in expected} == expected
    assert actual["kv_cache_prefill_store_bytes"] == 2 * 3 * kv_heads * 256 * precision * prompt * 5
    assert actual["kv_cache_decode_store_bytes"] == 2 * 3 * kv_heads * 256 * precision * decode * 5
    assert (actual["prefill_time"], actual["decode_time"], actual["total_inference_time"]) == (1.25, 2.5, 3.75)


@pytest.mark.parametrize("decode,final_gib,fetch_gib", [
    (128, 4.3515625, 554.51953125), (256, 4.390625, 1114.0390625),
])
def test_course_reference_and_legacy_fields(decode, final_gib, fetch_gib):
    swa = timing(decode=decode).calc_total_inference_time()
    dense = timing(decode=decode, window=None).calc_total_inference_time()
    assert swa["kv_cache_prefill_resident_bytes"] / GIB == 4.3125
    assert swa["kv_cache_final_resident_bytes"] / GIB == final_gib
    assert swa["kv_cache_decode_logical_fetch_bytes"] / GIB == fetch_gib
    assert dense["kv_cache_decode_logical_fetch_bytes"] / GIB == {128: 2193.1328125, 256: 4420.265625}[decode]
    # The original approximate dense field and produced-entry counters stay intact.
    for key in ("kv_cache_decode_fetch_bytes", "kv_cache_prefill_store_bytes", "kv_cache_decode_store_bytes"):
        assert swa[key] == dense[key]
    assert dense["kv_cache_decode_fetch_bytes"] / GIB == {128: 2193.0, 256: 4420.0}[decode]
    assert swa["kv_cache_prefill_store_bytes"] / GIB == 17.0
    assert swa["kv_cache_decode_store_bytes"] / GIB == {128: .265625, 256: .53125}[decode]


@pytest.mark.parametrize("window,interval", [(16384, 6), (1024, 1)])
def test_neutral_accounting_matches_dense_exactly(window, interval):
    assert timing(window=window, interval=interval).calc_total_inference_time() == (
        timing(window=None).calc_total_inference_time())


@pytest.mark.parametrize("window", [None, 1024])
def test_disabled_cache_zeroes_all_byte_counters(window):
    actual = timing(window=window, disabled=True).calc_total_inference_time()
    counters = {k: v for k, v in actual.items() if k.startswith("kv_cache_") and k.endswith("_bytes")}
    assert len(counters) == 6 and all(value == 0 for value in counters.values())


def test_required_runner_exports_kv_fields(tmp_path, monkeypatch):
    from run_swa_evaluation import run_case
    expected = timing().calc_total_inference_time()

    def fake_inference(tc):
        tc.memory_peak_gb = 75.55499267578125
        tc.memory_capacity_exceeded = False
        report = tmp_path / "LLM/memory-summary/memory_capacity_comparison.txt"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("Prefill peak memory usage (per gpu): 75.55 GiB\n"
                          "Final decode peak memory usage (per gpu): 12.44 GiB\n", encoding="utf-8")
        return expected

    monkeypatch.setattr(TimeCalculationLLMInference, "calc_total_inference_time", fake_inference)
    root = Path(__file__).resolve().parents[1]
    run_case(root / "configs/model-config/project2/gemma_3_4b_swa_b16_s8192_o128.yaml", tmp_path)
    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert {k: v for k, v in saved.items() if k.startswith("kv_cache_")} == {
        k: v for k, v in expected.items() if k.startswith("kv_cache_")}
    assert saved["prefill_seconds"] == expected["prefill_time"]
    assert saved["prefill_peak_gib_reported"] == 75.55
    assert saved["decode_peak_gib_reported"] == 12.44
