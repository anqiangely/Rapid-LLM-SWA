"""Explain the current simulator's prefill memory peak for presentation study."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from inference_timing import TimeCalculationLLMInference
from memory_estimation import MemoryEstimator, MemKind
from run_swa_evaluation import ARTIFACTS, HARDWARE, SOURCE


def main():
    directory = ARTIFACTS / "presentation_prep"
    directory.mkdir(parents=True, exist_ok=True)
    hw = config.parse_config(str(HARDWARE), "hardware")
    model = config.parse_config(str(SOURCE), "LLM")
    model.model_config.global_batch_size = 16
    model.model_config.seq_len = 8320
    model.model_config.decode_len = 128
    tc = TimeCalculationLLMInference(hw, model, "LLM", output_dir=str(directory))
    memory = MemoryEstimator(tc).build_memory_data(
        mode="inference", batch_size=16, seq_len=8192, kv_cache_tokens=8192,
    )
    weights = (memory["weight_mem_per_layer_dense"] * tc.num_layers
               + sum(memory["extra_static_bytes_per_device"].values())) / 1024**3
    buffer = memory["transient_bytes_by_kind"][MemKind.SOFTMAX] / 1024**3
    kv = [memory["kv_cache_bytes_per_layer"] * tc.num_layers / 1024**3,
          sum(memory["kv_cache_bytes_by_layer"]) / 1024**3]
    totals = [weights + value + buffer for value in kv]
    previous = json.loads((ARTIFACTS / "swa_evaluation/summary.json").read_text(encoding="utf-8"))
    for i, mode in enumerate(("dense", "swa")):
        reference = next(row for row in previous if row["attention"] == mode and row["output_tokens"] == 128)
        assert totals[i] == reference["peak_memory_gib"]
    evidence = {
        "batch": 16, "prompt_tokens": 8192, "output_tokens": 128,
        "weights_gib": weights, "dense_prefill_kv_gib": kv[0], "swa_prefill_kv_gib": kv[1],
        "prefill_vocabulary_output_buffer_gib": buffer,
        "dense_prefill_peak_gib": totals[0], "swa_prefill_peak_gib": totals[1],
        "buffer_formula": "batch * prompt_tokens * vocab_size * activation_bytes",
        "buffer_shape": [16, 8192, 262208], "activation_bytes": 2,
        "scope": "Current RAPID-LLM full-prompt output-buffer assumption; real framework allocation has not been validated.",
    }
    (directory / "memory_breakdown.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(10, 6.6))
    bottom = [0., 0.]
    components = [("Weights", [weights] * 2, "#316a9b"),
                  ("KV cache", kv, "#d96627"),
                  ("Prefill vocabulary output buffer", [buffer] * 2, "#b9c5d2")]
    for name, values, color in components:
        ax.bar([0, 1], values, bottom=bottom, width=.48, color=color, label=name)
        for i, value in enumerate(values):
            ax.text(i, bottom[i] + value / 2, f"{value:.2f} GiB", ha="center", va="center",
                    color="white" if name == "Weights" else "#202020", fontsize=12)
        bottom = [bottom[i] + values[i] for i in (0, 1)]
    ax.axhline(80, color="#555555", linestyle="--", linewidth=1.5)
    ax.text(1.37, 80.8, "80 GiB capacity", ha="right", fontsize=10, color="#555555")
    for i, value in enumerate(totals):
        ax.text(i, value + 1.2, f"Total {value:.2f} GiB", ha="center", fontweight="bold")
    ax.set_xticks([0, 1], ["Dense", "SWA (5 local : 1 global, w=1024)"])
    ax.set(ylabel="Prefill peak memory (GiB)", ylim=(0, 100), xlim=(-.55, 1.55))
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.11), fontsize=10, ncol=2)
    fig.suptitle("KV-cache savings and the remaining prefill buffer", fontsize=17, fontweight="bold")
    fig.text(.5, .07, "Gemma 3 4B text | BF16 | batch 16 | prompt 8192 | RAPID-LLM predictions",
             ha="center", fontsize=10)
    fig.text(.5, .025, "The full-prompt vocabulary output buffer is a simulator assumption, not a measured framework allocation.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .14, 1, .94))
    for extension in ("png", "svg"):
        fig.savefig(directory / f"memory_breakdown.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
