"""Export standalone figures and numerical findings for the SWA studies."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"dense": "#2563a6", "swa": "#d85e20"}
NOTE = "RAPID-LLM predictions | Gemma 3 4B text | BF16 | 1 x A100 80 GiB | output 128 tokens"


def _setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": .18, "legend.frameon": False,
        "figure.facecolor": "white", "svg.fonttype": "none",
    })


def _series(ax, rows, x_field, y_field, label, color):
    rows = sorted(rows, key=lambda row: row[x_field])
    x = np.array([row[x_field] for row in rows], dtype=float)
    y = np.array([row[y_field] for row in rows], dtype=float)
    fits = np.array([row["fits_memory"] for row in rows], dtype=bool)
    if (~fits).any():
        ax.plot(x, y, "--", color=color, alpha=.45, linewidth=1.5)
    ax.plot(x, np.where(fits, y, np.nan), "o-", color=color, label=label, linewidth=2, markersize=5)
    if (~fits).any():
        ax.scatter(x[~fits], y[~fits], marker="x", color=color, s=55, linewidths=2)


def _save(fig, directory, name, subtitle, note):
    fig.suptitle(subtitle, fontsize=16, fontweight="bold", y=.99)
    fig.text(.5, .035, NOTE, ha="center", fontsize=9, color="#404040")
    fig.text(.5, .012, note, ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, .07, 1, .95), h_pad=2, w_pad=2)
    for suffix in ("png", "svg"):
        fig.savefig(directory / f"{name}.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


def _comparison(dense, swa):
    return {"prompt_tokens": dense["prompt_tokens"],
            "prefill_speedup": dense["prefill_seconds"] / swa["prefill_seconds"],
            "decode_speedup": dense["decode_seconds"] / swa["decode_seconds"],
            "kv_reduction_ratio": dense["kv_cache_final_gib"] / swa["kv_cache_final_gib"],
            "dense_peak_gib": dense["peak_memory_gib"], "swa_peak_gib": swa["peak_memory_gib"],
            "dense_fits": dense["fits_memory"], "swa_fits": swa["fits_memory"]}


def generate_figures(archive):
    archive = Path(archive)
    _setup()
    rows = {row["case_id"]: row for row in json.loads((archive / "results.json").read_text(encoding="utf-8"))}
    plan = json.loads((archive / "plan.json").read_text(encoding="utf-8"))
    figures = archive / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    sweeps = {name: [rows[key] for key in keys] for name, keys in plan["sweeps"].items()}
    panels = [("prefill_seconds", "Prefill time (s)"),
              ("decode_ms_per_token", "Mean decode latency (ms/token/request)"),
              ("kv_cache_final_gib", "Final KV-cache storage (GiB)"),
              ("peak_memory_gib", "Total peak memory (GiB)")]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.3))
    for ax, (field, title) in zip(axes.flat, panels):
        for mode, label in (("dense", "Dense"), ("swa", "SWA: w=1024, pattern 5:1")):
            _series(ax, [r for r in sweeps["context"] if r["attention"] == mode],
                    "prompt_tokens", field, label, COLORS[mode])
        ax.set(xlabel="Prompt tokens per request", ylabel=title)
        ax.set_xscale("log", base=2)
        ax.set_xticks([512, 1024, 8192, 32768, 131072], ["512", "1K", "8K", "32K", "128K"])
    axes[0, 0].legend(loc="upper left")
    axes[1, 1].axhline(80, color="#666666", linestyle=":", linewidth=1.4)
    axes[1, 1].text(600, 81, "80 GiB capacity", color="#666666", fontsize=9)
    _save(fig, figures, "01_context", "Context length: latency and memory (batch 1)",
          "Circles/solid lines: fits capacity. Crosses/dashed continuation: exceeds capacity.")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.3))
    dense = next(r for r in sweeps["window"] if r["attention"] == "dense")
    local = [r for r in sweeps["window"] if r["attention"] == "swa"]
    for ax, (field, title) in zip(axes.flat, panels):
        _series(ax, local, "window_tokens", field, "SWA: pattern 5:1", COLORS["swa"])
        ax.axhline(dense[field], color=COLORS["dense"], linestyle=":", label="Dense baseline", linewidth=2)
        ax.set(xlabel="Window tokens", ylabel=title)
        ax.set_xscale("log", base=2)
        ax.set_xticks([512, 1024, 4096, 65536], ["512", "1K", "4K", "64K\n(full context)"])
    axes[0, 0].legend(loc="best")
    _save(fig, figures, "02_window", "Window size: latency and memory (batch 1, prompt 32K)",
          "The 64K window covers prompt + output and exactly reproduces the dense baseline.")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.3))
    pattern = sweeps["pattern"]
    names = ["Dense", "1:1", "3:1", "5:1", "All local"]
    labels = [f"{name}\n{row['local_layers']}L / {row['global_layers']}G" for name, row in zip(names, pattern)]
    colors = [COLORS["dense"], "#8db5d8", "#f3c2a3", COLORS["swa"], "#72904c"]
    for ax, (field, title) in zip(axes.flat, panels):
        ax.bar(np.arange(len(pattern)), [r[field] for r in pattern], color=colors, width=.65)
        ax.set_xticks(np.arange(len(pattern)), labels)
        ax.set(ylabel=title, xlabel="Intended local:global pattern; actual layer counts below")
        ax.grid(axis="x", visible=False)
    _save(fig, figures, "03_layer_pattern", "Layer pattern: latency and memory (batch 1, prompt 32K, w=1024)",
          "All patterns fit capacity here. Receptive fields differ; text quality is not modeled.")

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.3))
    batch_panels = [("decode_ms_per_token", "Mean decode latency (ms/token/request)"),
                    ("decode_tokens_per_second", "Aggregate decode throughput (output tok/s)"),
                    ("output_tokens_per_second_including_prefill", "Output tok/s including prefill time"),
                    ("peak_memory_gib", "Total peak memory (GiB)")]
    best = {}
    for mode in ("dense", "swa"):
        valid = [r for r in sweeps["batch"] if r["attention"] == mode and r["fits_memory"]]
        best[mode] = max(valid, key=lambda row: row["decode_tokens_per_second"])
    for ax, (field, title) in zip(axes.flat, batch_panels):
        for mode, label in (("dense", "Dense"), ("swa", "SWA: w=1024, pattern 5:1")):
            _series(ax, [r for r in sweeps["batch"] if r["attention"] == mode],
                    "batch", field, label, COLORS[mode])
        ax.set(xlabel="Batch (concurrent requests)", ylabel=title)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 8, 16, 32, 64], ["1", "4", "8", "16", "32", "64"])
    axes[0, 0].legend(loc="best")
    axes[1, 1].axhline(80, color="#666666", linestyle=":", linewidth=1.4)
    for mode in ("dense", "swa"):
        row = best[mode]
        axes[0, 1].annotate(f"B={row['batch']}",
                           (row["batch"], row["decode_tokens_per_second"]),
                           xytext=(-27, 9 if mode == "swa" else -17), textcoords="offset points",
                           color=COLORS[mode], fontsize=9)
    _save(fig, figures, "04_batch", "Batch size: latency, throughput and capacity (prompt 8K)",
          "Crosses/dashed lines exceed 80 GiB: theoretical timings, not feasible serving points.")

    fig, axes = plt.subplots(2, 2, figsize=(16, 11.6))
    for ax, name in zip(axes.flat, ("01_context", "02_window", "03_layer_pattern", "04_batch")):
        ax.imshow(plt.imread(figures / f"{name}.png"))
        ax.axis("off")
    fig.tight_layout(pad=.2)
    fig.savefig(figures / "overview.png", dpi=150, facecolor="white")
    plt.close(fig)

    context_findings = []
    for prompt in sorted({r["prompt_tokens"] for r in sweeps["context"]}):
        pair = [r for r in sweeps["context"] if r["prompt_tokens"] == prompt]
        context_findings.append(_comparison(next(r for r in pair if r["attention"] == "dense"),
                                            next(r for r in pair if r["attention"] == "swa")))
    findings = {"unique_cases": len(rows), "context": context_findings,
                "window": sweeps["window"], "pattern": sweeps["pattern"],
                "best_feasible_sampled_batch": best,
                "scope": "Analytical predictions; quality and independently measured latency are not evaluated."}
    (archive / "findings.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
    print(f"Saved four PNG/SVG figures and overview to {figures}", flush=True)


if __name__ == "__main__":
    from run_swa_evaluation import ARTIFACTS

    generate_figures(ARTIFACTS / "ablation_studies")
