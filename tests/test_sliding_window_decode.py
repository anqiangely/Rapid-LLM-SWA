"""Checks for sliding-window decode shapes, layer timing and sampling."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import config
import llm_util
from inference_timing import TimeCalculationLLMInference
from llm_execution import LLMExecutionDispatcher
from simulate_inference_graph import DecodeGraph, DecodeSample


ROOT = Path(__file__).resolve().parents[1]


def _make_timing(tmp_path, *, window=None, num_experts=1):
    params = yaml.safe_load(
        (ROOT / "configs/model-config/course_project/gemma_3_4b_inf.yaml").read_text()
    )["model_param"]
    params = deepcopy(params)
    params.update(global_batch_size=16, seq_len=8448, decode_len=256)
    params["attention"].pop("window")
    if window is not None:
        params["attention"]["window"] = window
    if num_experts > 1:
        params["moe"].update(num_experts=num_experts, first_k_dense_replace=2)
    model = config.ModelConfig(
        model_config=config.LLMConfig.from_dict(params),
        inference_config=config.LLMInferenceConfig(sample_every=-1),
    )
    hardware = config.parse_config(
        str(ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"),
        config_type="hardware",
    )
    return TimeCalculationLLMInference(hardware, model, "LLM", output_dir=str(tmp_path))


def _window(size=1024, interval=6, last=False):
    return {"window_size": size, "local_global_interval": interval,
            "last_layer_global": last}


def _step(tc, context):
    graphs, _ = tc.prepare_decode_graphs(batch_size=16, total_seq_len=context)
    dispatcher = LLMExecutionDispatcher(
        time_calc=tc, pipeline_graph=graphs[0], pipeline_root=graphs[1],
        transformer_graph=graphs[4], transformer_forward_root=graphs[5],
        transformer_backward_root=graphs[6], moe_transformer_graph=graphs[7],
        moe_transformer_forward_root=graphs[8], moe_transformer_backward_root=graphs[9],
        interconnect_params=graphs[10],
    )
    return dispatcher.run(tc.execution_mode).total_time, graphs[0]


@pytest.mark.parametrize("window", [_window(interval=1), _window(size=16384)])
def test_neutral_window_matches_dense_step_exactly(tmp_path, window):
    dense, _ = _step(_make_timing(tmp_path), 8448)
    neutral, _ = _step(_make_timing(tmp_path, window=window), 8448)
    assert neutral == dense


@pytest.mark.parametrize("context", [1023, 1024])
def test_context_within_window_matches_dense_exactly(tmp_path, context):
    dense, _ = _step(_make_timing(tmp_path), context)
    local, _ = _step(_make_timing(tmp_path, window=_window()), context)
    assert local == dense


@pytest.mark.parametrize("context", [1025, 8193, 8448])
def test_only_local_attention_changes_in_the_executed_graph(tmp_path, context):
    tc = _make_timing(tmp_path, window=_window())
    global_ops, global_nodes = tc._build_decode_transformer_results(
        batch_size=16, total_seq_len=context, use_moe_layer=False,
    )
    local_ops, local_nodes = tc._build_decode_transformer_results(
        batch_size=16, total_seq_len=1024, use_moe_layer=False,
    )
    assert local_ops["attention"].forward.flops < global_ops["attention"].forward.flops
    for name in global_ops.keys() - {"attention", "attention_scale_softmax"}:
        assert local_ops[name].to_dict() == global_ops[name].to_dict()

    # Supplying full-context shapes must not leak those shapes into local layers.
    shapes = llm_util.process_decode_gemm_shapes(
        tc, batch_size=16, current_seq_len=context, d_model=tc.hidden_dim,
        num_heads=tc.num_heads, kv_heads=tc.kv_heads,
        intermediate_size=tc.intermediate_size, vocab_size=tc.vocab_size,
        model_type=tc.model_type,
    )
    supplied, _ = tc.prepare_decode_graphs(
        batch_size=16, total_seq_len=context, gemm_shapes=shapes,
    )
    expected_layers = [
        global_nodes["transformer_time_f"] if i in {5, 11, 17, 23, 29}
        else local_nodes["transformer_time_f"] for i in range(34)
    ]
    assert supplied[0].layer_time_f == expected_layers

    swa, graph = _step(tc, context)
    dense, _ = _step(_make_timing(tmp_path), context)
    assert graph.layer_time_f == expected_layers
    assert swa < dense
    # Independent end-to-end check: exactly 29 layers receive the local saving.
    assert dense - swa == pytest.approx(
        29 * (global_nodes["transformer_time_f"] - local_nodes["transformer_time_f"]),
        rel=1e-10, abs=1e-14,
    )


def test_forced_last_global_and_moe_layer_kinds(tmp_path):
    tc = _make_timing(tmp_path, window=_window(last=True), num_experts=2)
    _, graph = _step(tc, 8193)
    expected = {}
    for is_local in (False, True):
        for is_moe in (False, True):
            _, nodes = tc._build_decode_transformer_results(
                batch_size=16, total_seq_len=1024 if is_local else 8193,
                use_moe_layer=is_moe,
            )
            expected[is_local, is_moe] = nodes["transformer_time_f"]
    assert graph.layer_time_f == [
        expected[i not in {5, 11, 17, 23, 29, 33}, i >= 2] for i in range(34)
    ]


def test_sampling_includes_window_saturation_and_integrates_piecewise_cost():
    # Exercise the real sampling/integration functions with an independent
    # piecewise-linear cost. Contexts 5..10 cross the window of 8 at step 3.
    graph = object.__new__(DecodeGraph)
    graph.config = SimpleNamespace(seq_len=4, decode_len=6, num_layers=34,
                                   sample_every=2**31 - 1)
    graph.model_config = SimpleNamespace(model_config=SimpleNamespace(
        attention=SimpleNamespace(window=config.AttentionWindowConfig(8, 6, False))))
    graph._debug_graphs_enabled = lambda: False
    points = graph._generate_sample_points()
    assert points == [0, 2, 3, 4, 5]
    cost = lambda step: 5 * (5 + step) + 29 * min(5 + step, 8)
    samples = [DecodeSample(i, 5 + i, cost(i), 0, None, 5 + i) for i in points]
    integrated, _ = graph._integrate_decode_samples(samples)
    expected = sum(cost(i) for i in range(6))
    assert integrated == expected


def test_course_swa_configuration_passes_full_validation(tmp_path):
    tc = _make_timing(tmp_path, window=_window())
    config.validate_configs(tc.hw_config, tc._raw_model_config)


@pytest.mark.parametrize("indices", [[0, 1, 2, 3], [0, 3], [0, 2]])
def test_decode_discrete_sum_and_tail(indices):
    graph = object.__new__(DecodeGraph)
    graph.config = SimpleNamespace(decode_len=4)
    graph._debug_graphs_enabled = lambda: False
    # Constant tail extrapolation when the last step was not sampled.
    samples = [DecodeSample(i, i + 1, 2 + 3*i, 5 + 2*i, None, i + 1) for i in indices]
    elapsed, energy = graph._integrate_decode_samples(samples)
    last = indices[-1]
    assert elapsed == sum(2 + 3*min(i, last) for i in range(4))
    assert energy == sum(5 + 2*min(i, last) for i in range(4))


def test_decode_single_step_sum():
    graph = object.__new__(DecodeGraph)
    graph.config = SimpleNamespace(decode_len=1)
    graph._debug_graphs_enabled = lambda: False
    assert graph._integrate_decode_samples([DecodeSample(0, 1, 7, 11, None, 1)]) == (7, 11)


@pytest.mark.parametrize("batch,tokens", [(1, 1), (14, 1), (2, 8)])
def test_vocabulary_projection_flattens_shared_weight_token_rows(tmp_path, monkeypatch, batch, tokens):
    tc = _make_timing(tmp_path)
    observed = []
    original = tc.single_gpu_gemm_forward

    def capture(shape, *args, **kwargs):
        observed.append(shape)
        return original(shape, *args, **kwargs)

    monkeypatch.setattr(tc, "single_gpu_gemm_forward", capture)
    actual, _ = tc.get_linear_softmax_f((batch, tokens, tc.hidden_dim, tc.vocab_size))
    expected, _ = tc.get_linear_softmax_f((1, batch*tokens, tc.hidden_dim, tc.vocab_size))
    assert observed[0] == (batch*tokens, tc.hidden_dim, tc.vocab_size)
    assert actual == expected


@pytest.mark.parametrize("window", [None, config.AttentionWindowConfig(8, 6, False)])
@pytest.mark.parametrize("cadence, expected", [(1, list(range(6))), (2, [0, 1, 2, 3, 4, 5])])
def test_sampling_indices_are_unique(window, cadence, expected):
    graph = object.__new__(DecodeGraph)
    graph.config = SimpleNamespace(seq_len=4, decode_len=6, num_layers=34, sample_every=cadence)
    graph.model_config = SimpleNamespace(model_config=SimpleNamespace(attention=SimpleNamespace(window=window)))
    if window is None and cadence == 2:
        expected = [0, 1, 3, 5]
    assert graph._generate_sample_points() == expected
