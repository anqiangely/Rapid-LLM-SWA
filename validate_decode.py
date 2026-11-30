"""Observe production decode operators and check sampling at window saturation."""

import argparse
from dataclasses import replace
from functools import cache
import json
import math
from unittest.mock import patch

import matplotlib.pyplot as plt
import yaml

from config import parse_config, validate_configs
from inference_timing import TimeCalculationLLMInference
from run_swa_evaluation import ARTIFACTS, HARDWARE, SOURCE, source_revision
from simulate_inference_graph import DecodeGraph
from tile import TiledGEMM


def calculator(out, batch, prompt, output, cadence):
    model = yaml.safe_load(SOURCE.read_text(encoding="utf-8"))
    model["model_param"].update(global_batch_size=batch, seq_len=prompt + output, decode_len=output)
    model["inference_param"]["sample_every"] = cadence
    path = out / f"gemma_b{batch}_p{prompt}_o{output}.yaml"
    path.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
    hardware, config = parse_config(HARDWARE, "hardware"), parse_config(path, "LLM")
    validate_configs(hardware, config)
    return TimeCalculationLLMInference(hardware, config, "LLM", output_dir=str(out))


def selected_kernel(tc, m, k, n, name, result, options):
    """Reprice the chosen RAPID tile and report the dominant modeled resource."""
    elapsed, loop, tiles, traffic = result
    tile = TiledGEMM(loop, (*tiles, (m, k, n)), tc.core, tc.mem_layer, tc.precision_bytes)
    effective_sms = min(tc.core.num_bundle, math.ceil(m / tile.l2_M) * math.ceil(k / tile.l2_K)
                        * math.ceil(n / tile.l2_N))
    volumes = list(traffic)
    volumes[1] /= effective_sms
    waves = tc.mem_layer[1].calc_waves_per_sm(m, k, n, tile.l2_M, tile.l2_K, tile.l2_N)
    util = 1 if waves == -1 else (math.floor(waves) + (waves % 1)**2) / waves
    compute = tile.GEMM_flop / (tc.th * util)
    contenders = [(compute, "compute")]
    for level, (volume, memory) in enumerate(zip(volumes, tc.mem_layer)):
        bandwidth = memory.get_throughput()
        time = volume / bandwidth if bandwidth else math.inf
        if volume > 0 and time > compute:
            label = "HBM bandwidth" if level == 3 else f"L{level} bandwidth"
            contenders.append((time + memory.get_latency(), label))
    limiting_time, bound = max(contenders)
    overhead = 0 if options.get("disable_overhead", False) else tc.O
    assert math.isclose(limiting_time + overhead, elapsed, rel_tol=1e-12), (name, contenders, elapsed)
    return dict(name=name, m=m, k=k, n=n, time_us=elapsed * 1e6, loop=loop, tile_dims=tiles,
                modeled_bytes_by_level=list(traffic), effective_sms=effective_sms,
                sm_utilization=util, flops=tile.GEMM_flop, limiting_resource=bound)


def operators(out):
    rows = []
    for batch in (1, 14):
        tc = calculator(out, batch, 8192, 128, -1)
        window = tc._raw_model_config.model_config.attention.window
        global_count = sum(window.is_global_layer(layer, tc.num_layers) for layer in range(tc.num_layers))
        assert (tc.num_layers - global_count, global_count) == (29, 5)
        original = tc.get_gemm_time
        for kind, context in (("global", 8193), ("local", window.window_size)):
            kernels = []

            def observe(m, k, n, name="", **options):
                result = original(m, k, n, name, **options)
                kernels.append(selected_kernel(tc, m, k, n, name, result, options))
                return result

            with patch.object(tc, "get_gemm_time", observe):
                ops, times = tc._build_decode_transformer_results(
                    batch_size=batch, total_seq_len=context, use_moe_layer=False)

            def microseconds(*names):
                return sum(ops[name].total_forward_time() for name in names) * 1e6

            components = dict(qkv=microseconds("qkv_proj"),
                              attention=microseconds("attention"),
                              output_projection=microseconds("output_proj"),
                              ffn=microseconds("ffn1", "ffn2", "gelu"))
            total = times["transformer_time_f"] * 1e6
            components["other"] = total - sum(components.values())
            rows.append(dict(batch=batch, layer=kind, context=context, components_us=components,
                             attention_softmax_us=microseconds("attention_scale_softmax"),
                             per_layer_us=total, lm_head_us=times["linear_softmax_f"] * 1e6,
                             selected_gemms=kernels))
    result = dict(revision=source_revision(), prompt=8192, output=128, window=1024,
                  step=0, local_layers=29, global_layers=5, rows=rows)
    (out / "operators.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    bottom = [0.] * len(rows)
    for key, label, color in (("attention", "Attention", "#d46e3c"), ("ffn", "FFN + activation", "#487eaa"),
                              ("qkv", "QKV", "#6fa39b"), ("output_projection", "Output projection", "#a68baa"),
                              ("other", "Other", "#aeb5bb")):
        values = [row["components_us"][key] for row in rows]
        bars = ax.bar(range(len(rows)), values, bottom=bottom, label=label, color=color, width=.65)
        if key == "attention":
            ax.bar_label(bars, fmt="%.1f", label_type="center", color="white", fontweight="bold")
        bottom = [start + value for start, value in zip(bottom, values)]
    ax.set_xticks(range(len(rows)), [f"B={r['batch']}\n{r['layer'].title()} layer" for r in rows])
    ax.set_ylabel("Modeled time per layer (µs)")
    ax.set_title("First decode step on the A100, Gemma 3 4B, prompt 8,192")
    ax.legend(loc="upper left", frameon=False)
    for extension in ("png", "svg"):
        fig.savefig(out / f"operators.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
    for row in rows:
        print(row["batch"], row["layer"], row["components_us"], flush=True)


def sampling(out):
    tc = calculator(out, 1, 896, 256, 1)
    integrate = DecodeGraph._integrate_decode_samples
    price = TimeCalculationLLMInference.get_gemm_time
    measurements = {}

    @cache
    def priced_once(args, options):
        return price(tc, *args, **dict(options))

    def reuse_identical_gemm(self, *args, **options):
        # This experiment uses one fixed hardware, precision and timing backend.
        return priced_once(args, tuple(sorted(options.items())))

    def compare(graph, samples):
        by_step = {sample.step_id: sample for sample in samples}
        full = list(range(256))
        assert [sample.step_id for sample in samples] == full
        with patch.object(graph, "config", replace(graph.config, sample_every=2**31 - 1)):
            aware = graph._generate_sample_points()
        assert aware == [0, 126, 127, 128, 255]
        for key, indices in (("endpoint_only", [0, 255]), ("saturation_aware", aware), ("all_steps", full)):
            elapsed, _ = integrate(graph, [by_step[step] for step in indices])
            measurements[key] = dict(sample_indices=indices, decode_seconds=elapsed)
        direct_sum = math.fsum(sample.execution_time for sample in samples)
        assert math.isclose(measurements["all_steps"]["decode_seconds"], direct_sum, rel_tol=1e-12)
        return integrate(graph, samples)

    with patch.object(DecodeGraph, "_integrate_decode_samples", compare), patch.object(
        TimeCalculationLLMInference, "get_gemm_time", reuse_identical_gemm,
    ):
        full_time, _, _ = tc.calc_decode_time()
    for row in measurements.values():
        row["difference_vs_all_steps_seconds"] = row["decode_seconds"] - full_time
    result = dict(revision=source_revision(), batch=1, prompt=896, output=256, window=1024,
                  saturation_step=127, integration="discrete sum with linear interpolation between sampled steps", cases=measurements)
    (out / "sampling.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({key: row["decode_seconds"] for key, row in measurements.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("operators", "sampling"))
    args = parser.parse_args()
    out = ARTIFACTS / args.study
    out.mkdir(parents=True, exist_ok=True)
    (operators if args.study == "operators" else sampling)(out)


if __name__ == "__main__":
    main()
