"""Price the published A100 Flash-Decoding shapes using RAPID decode operators."""

import json

import matplotlib.pyplot as plt

from config import parse_config, validate_configs
from inference_timing import TimeCalculationLLMInference
from run_swa_evaluation import ARTIFACTS, HARDWARE, SOURCE, source_revision
from train_timing import GemmType


URL = "https://pytorch.org/blog/flash-decoding/#component-level-micro-benchmarks"


def main():
    out = ARTIFACTS / "attention_validation"
    out.mkdir(parents=True, exist_ok=True)
    hardware = parse_config(HARDWARE, "hardware")
    model = parse_config(SOURCE, "LLM")
    validate_configs(hardware, model)
    timing = TimeCalculationLLMInference(hardware, model, "LLM", output_dir=str(out))
    rows = []
    for length, measured, earlier in ((65536, 64.4, 63.889), (131072, 106.6, 100.277)):
        score = (2, 8, 128, length)
        value = (2, 8, length, 128)
        qk = timing.parallelism_gemm_forward(
            score, "decode_attention_score_f", gemm_type=GemmType.ATTENTION_SCORE, decode=True)[0]
        softmax = timing.get_scale_softmax_f(score)
        av = timing.parallelism_gemm_forward(
            value, "decode_attention_output_f", gemm_type=GemmType.ATTENTION_OUTPUT, decode=True)[0]
        rows.append(dict(kv_length=length, score_shape=score, value_shape=value,
                         rapid_score_us=qk * 1e6, rapid_softmax_us=softmax * 1e6,
                         rapid_value_us=av * 1e6, rapid_total_attention_us=(qk + softmax + av) * 1e6,
                         published_flash_decoding_us=measured, independent_reference_us=earlier))
    result = dict(revision=source_revision(), source_url=URL, hardware="A100", batch=1,
                  query_tokens=1, query_heads=16, kv_heads=2, head_dim=128,
                  published_precision="FP16", rapid_precision="BF16",
                  rapid_path="separate QK, scale/softmax and AV", cases=rows)
    (out / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for offset, key, label, color in (
        (-.19, "published_flash_decoding_us", "Published Flash-Decoding (FP16)", "#356e9d"),
        (.19, "rapid_total_attention_us", "RAPID QK + softmax + AV (BF16)", "#d26938"),
    ):
        bars = ax.bar([offset, 1 + offset], [row[key] for row in rows], width=.34, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=4)
    ax.set(ylim=(0, 135), ylabel="Attention latency (µs)", xlabel="KV context (tokens)")
    ax.set_xticks([0, 1], [f"{row['kv_length']:,}" for row in rows])
    ax.set_title("A100 decode attention at batch 1, one query token")
    ax.legend(loc="upper left", frameon=False)
    for extension in ("png", "svg"):
        fig.savefig(out / f"comparison.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
