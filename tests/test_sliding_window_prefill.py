"""Check banded FlashAttention against an explicit causal mask and full runs."""
from pathlib import Path
from types import SimpleNamespace

import pytest

import config
from inference_timing import TimeCalculationLLMInference
from train_timing import TimeCalculationLLM


ROOT = Path(__file__).resolve().parents[1]


def _timing(tmp_path, *, window=None, prompt=20, output=3):
    model = config.parse_config(
        str(ROOT / "configs/model-config/course_project/gemma_3_4b_inf.yaml"), "LLM",
    )
    m = model.model_config
    m.global_batch_size = 2
    m.seq_len = prompt + output
    m.decode_len = output
    m.hidden_dim = 64
    m.intermediate_size = 128
    m.vocab_size = 256
    m.attention.num_heads = 4
    m.attention.kv_heads = 2
    m.attention.head_dim = 16
    m.attention.attention_tile_size = 4
    m.attention.window = window
    m.moe.moe_intermediate_size = 128
    hardware = config.parse_config(
        str(ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"), "hardware",
    )
    config.validate_configs(hardware, model)
    return TimeCalculationLLMInference(hardware, model, "LLM", output_dir=str(tmp_path))


@pytest.mark.parametrize("seq_len", [1, 3, 4, 5, 9, 17])
@pytest.mark.parametrize("window", [1, 2, 4, 5, 8, 32])
def test_flash_tile_work_matches_explicit_window_mask(seq_len, window):
    # Each GEMM tile costs 1; softmax costs 7*4*4. No launch/load overhead.
    fake = SimpleNamespace(
        cp=1, tp=1, head_dim=4, attention_tile_size=4, num_levels=4,
        mode="LLM", O=0, precision=SimpleNamespace(activations=2),
        get_gemm_time=lambda *args, **kwargs: (1,),
        roofline=lambda flops, *args, **kwargs: flops,
    )
    active = {
        (q // 4, k // 4) for q in range(seq_len) for k in range(seq_len)
        if 0 <= q - k < window
    }
    result = TimeCalculationLLM.flash_attention_kernel_forward(
        fake, 1, 4, seq_len, 1, 1, 1, window_size=window,
    )
    assert result[0] == len(active) * (2 + 7 * 4 * 4)
    if window >= seq_len:
        assert result == TimeCalculationLLM.flash_attention_kernel_forward(
            fake, 1, 4, seq_len, 1, 1, 1,
        )


def test_local_prefill_keeps_all_non_attention_operators(tmp_path):
    tc = _timing(tmp_path, window=config.AttentionWindowConfig(4, 6, False))
    global_ops, global_nodes = tc.compute_all_gemm_and_node_times(
        2, tc.vocab_size, tc.hidden_dim, 20, tc.num_heads, tc.kv_heads,
        tc.intermediate_size, tc.hw_config.tech_config.core.num_bundles,
        use_moe_override=False,
    )
    local_ops, local_nodes = tc._build_local_prefill_results(
        global_ops, global_nodes, batch_size=2, seq_len=20, window_size=4,
    )
    for name in global_ops.keys() - {"attention"}:
        assert local_ops[name].to_dict() == global_ops[name].to_dict()
    assert local_ops["attention"].total_forward_time() < global_ops["attention"].total_forward_time()
    assert local_nodes["linear_softmax_f"] == global_nodes["linear_softmax_f"]
    assert local_nodes["embedding_f"] == global_nodes["embedding_f"]


@pytest.mark.parametrize("window", [
    config.AttentionWindowConfig(4, 1, False),
    config.AttentionWindowConfig(64, 6, False),
])
def test_neutral_full_inference_is_exactly_dense(tmp_path, window):
    dense = _timing(tmp_path / "dense")
    neutral = _timing(tmp_path / "neutral", window=window)
    assert neutral.calc_total_inference_time() == dense.calc_total_inference_time()
    assert neutral.memory_peak_gb == dense.memory_peak_gb


def test_full_prefill_applies_local_saving_to_exactly_29_layers(tmp_path):
    dense = _timing(tmp_path / "dense")
    swa = _timing(tmp_path / "swa", window=config.AttentionWindowConfig(4, 6, False))
    dense_time, _ = dense.calc_time()
    swa_time, _ = swa.calc_time()
    layer_times = swa.pipeline_graph.layer_time_f
    assert len(layer_times) == 34
    global_time = layer_times[5]
    local_time = layer_times[0]
    assert local_time < global_time
    assert layer_times == [global_time if i in {5, 11, 17, 23, 29} else local_time for i in range(34)]
    assert dense_time - swa_time == pytest.approx(29 * (global_time - local_time), abs=1e-14)
    assert swa.memory_peak_gb < dense.memory_peak_gb


@pytest.mark.parametrize("prompt", [3, 4])
def test_prefill_within_window_is_exactly_dense(tmp_path, prompt):
    dense = _timing(tmp_path / "dense", prompt=prompt, output=0)
    swa = _timing(tmp_path / "swa", prompt=prompt, output=0,
                  window=config.AttentionWindowConfig(4, 6, False))
    assert swa.calc_time() == dense.calc_time()
    assert swa.memory_peak_gb == dense.memory_peak_gb


@pytest.mark.parametrize("unsupported", ["training", "no_flash", "astra", "cp"])
def test_unsupported_local_attention_configurations_are_rejected(tmp_path, unsupported):
    tc = _timing(tmp_path, window=config.AttentionWindowConfig(4, 6, False))
    model = tc._raw_model_config.model_config
    if unsupported == "training":
        model.run_type = "training"
    elif unsupported == "no_flash":
        model.attention.use_flashattention = False
    elif unsupported == "astra":
        tc.hw_config.execution_backend.model = "astra"
    else:
        tc.hw_config.sch_config.cp = 2
    with pytest.raises(ValueError, match="Sliding-window attention supports"):
        config.validate_model_config(tc.hw_config, tc._raw_model_config)


@pytest.mark.parametrize("size", [0, -1])
def test_nonpositive_window_is_rejected(size):
    with pytest.raises(ValueError, match="window_size"):
        config.AttentionWindowConfig.from_dict({"window_size": size})
