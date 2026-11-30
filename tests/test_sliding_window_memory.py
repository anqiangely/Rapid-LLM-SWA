"""Independent KV-size checks and integration with graph memory replay."""
from dataclasses import replace
import math
from pathlib import Path

import pytest

import config
import llm_util
from inference_timing import TimeCalculationLLMInference
from llm_execution import LLMExecutionDispatcher
from memory_estimation import MemoryEstimator


ROOT = Path(__file__).resolve().parents[1]
GIB = 1024 ** 3
GLOBAL_LAYERS = {5, 11, 17, 23, 29}


def _timing(tmp_path, *, window=None, tp=1, pp=1):
    model = config.parse_config(
        str(ROOT / "configs/model-config/course_project/gemma_3_4b_inf.yaml"), "LLM",
    )
    model.model_config.global_batch_size = 16
    model.model_config.seq_len = 8448
    model.model_config.decode_len = 256
    model.model_config.attention.window = window
    hardware = config.parse_config(
        str(ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"), "hardware",
    )
    hardware.sch_config.tp = tp
    hardware.sch_config.pp = pp
    return TimeCalculationLLMInference(hardware, model, "LLM", output_dir=str(tmp_path))


def _memory_data(tc, context, *, seq_len=1, mode="inference"):
    shapes = None
    if seq_len == 1:
        shapes = llm_util.process_decode_gemm_shapes(
            tc, batch_size=16, current_seq_len=context or 1, d_model=tc.hidden_dim,
            num_heads=tc.num_heads, kv_heads=tc.kv_heads,
            intermediate_size=tc.intermediate_size, vocab_size=tc.vocab_size,
            model_type=tc.model_type,
        )
    return MemoryEstimator(tc).build_memory_data(
        mode=mode, batch_size=16, seq_len=seq_len, gemm_shapes=shapes,
        kv_cache_tokens=context,
    )


def _replay(tc, context):
    graphs, _ = tc.prepare_decode_graphs(batch_size=16, total_seq_len=context)
    dispatcher = LLMExecutionDispatcher(
        time_calc=tc, pipeline_graph=graphs[0], pipeline_root=graphs[1],
        transformer_graph=graphs[4], transformer_forward_root=graphs[5],
        transformer_backward_root=graphs[6], moe_transformer_graph=graphs[7],
        moe_transformer_forward_root=graphs[8], moe_transformer_backward_root=graphs[9],
        interconnect_params=graphs[10],
    )
    tc.pipeline_graph = graphs[0]
    _, peak = MemoryEstimator(tc).simulate_peak(
        dispatcher.build_flattened_root_for_memory(), _memory_data(tc, context),
        mode="inference",
    )
    return peak, graphs[0].memory_monitor_summary


@pytest.mark.parametrize("context", [512, 1024, 1025, 8192, 8320, 8448])
def test_layer_kv_bytes_match_independent_gqa_formula(tmp_path, context):
    tc = _timing(tmp_path, window=config.AttentionWindowConfig(1024, 6, False))
    data = _memory_data(tc, context)
    # K and V, batch 16, four KV heads (not eight Q heads), head_dim 256, BF16.
    token_bytes = 2 * 16 * 4 * 256 * 2
    expected = [
        token_bytes * (context if i in GLOBAL_LAYERS else min(context, 1024))
        for i in range(34)
    ]
    actual = data.get("kv_cache_bytes_by_layer", [data["kv_cache_bytes_per_layer"]] * 34)
    assert actual == expected


@pytest.mark.parametrize("window", [
    config.AttentionWindowConfig(1024, 1, False),
    config.AttentionWindowConfig(16384, 6, False),
])
def test_neutral_memory_matches_dense_data_and_peak_exactly(tmp_path, window):
    dense = _timing(tmp_path)
    neutral = _timing(tmp_path, window=window)
    assert _memory_data(neutral, 8448) == _memory_data(dense, 8448)
    assert _replay(neutral, 8448) == _replay(dense, 8448)


def test_only_kv_storage_changes_and_local_layers_stop_growing(tmp_path):
    tc = _timing(tmp_path, window=config.AttentionWindowConfig(1024, 6, False))
    first = _memory_data(tc, 8192)
    later = _memory_data(tc, 8448)
    for i in range(34):
        growth = later["kv_cache_bytes_by_layer"][i] - first["kv_cache_bytes_by_layer"][i]
        assert growth == (2 * 16 * 4 * 256 * 2 * 256 if i in GLOBAL_LAYERS else 0)
    dense = _memory_data(_timing(tmp_path), 8192)
    local_sizes = first.pop("kv_cache_bytes_by_layer")
    assert first == dense
    assert sum(local_sizes) / GIB == 4.3125


def test_prefill_and_decode_use_cache_length_not_query_length(tmp_path):
    tc = _timing(tmp_path, window=config.AttentionWindowConfig(1024, 6, False))
    prefill = _memory_data(tc, 8192, seq_len=8192)
    decode = _memory_data(tc, 8192, seq_len=1)
    assert prefill["kv_cache_bytes_by_layer"] == decode["kv_cache_bytes_by_layer"]


def test_kv_precision_and_forced_last_global_are_respected(tmp_path):
    tc = _timing(tmp_path, window=config.AttentionWindowConfig(1024, 6, True))
    original = _memory_data(tc, 8192)["kv_cache_bytes_by_layer"]
    assert original[-1] == 2 * 16 * 4 * 256 * 2 * 8192
    tc.precision = replace(tc.precision, kv_cache=1.0)
    smaller = _memory_data(tc, 8192)["kv_cache_bytes_by_layer"]
    assert smaller == [size / 2 for size in original]


@pytest.mark.parametrize("context", [None, 0])
def test_absent_or_disabled_kv_cache_stays_zero(tmp_path, context):
    data = _memory_data(
        _timing(tmp_path, window=config.AttentionWindowConfig(1024, 6, False)), context,
    )
    assert data["kv_cache_bytes_per_layer"] == 0
    assert "kv_cache_bytes_by_layer" not in data


def test_training_keeps_existing_memory_path(tmp_path):
    window = config.AttentionWindowConfig(1024, 6, False)
    assert _memory_data(_timing(tmp_path, window=window), 8192, mode="training") == (
        _memory_data(_timing(tmp_path), 8192, mode="training")
    )


@pytest.mark.parametrize("tp,pp", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_memory_replay_charges_each_gpu_for_its_own_layer_shards(tmp_path, tp, pp):
    dense_peak, dense = _replay(_timing(tmp_path, tp=tp, pp=pp), 8448)
    swa_peak, swa = _replay(_timing(
        tmp_path, window=config.AttentionWindowConfig(1024, 6, False), tp=tp, pp=pp,
    ), 8448)
    assert len(dense) == len(swa) == tp * pp
    shard_token_bytes = 2 * 16 * math.ceil(4 / tp) * 256 * 2
    for gpu, (before, after) in enumerate(zip(dense, swa)):
        stage = gpu // tp
        layers = range(stage * (34 // pp), (stage + 1) * (34 // pp))
        local_count = sum(i not in GLOBAL_LAYERS for i in layers)
        saved = local_count * shard_token_bytes * (8448 - 1024) / GIB
        assert before["static_gib"] - after["static_gib"] == pytest.approx(saved)
    if tp == pp == 1:
        assert dense_peak - swa_peak == pytest.approx(29 * 65536 * (8448 - 1024) / GIB)
