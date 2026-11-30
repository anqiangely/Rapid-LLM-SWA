"""Render latency, throughput, and maximum-batch figures from paired SWA studies."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


BLUE, ORANGE = "#2563a6", "#d85e20"
SHADES = ("#d85e20", "#8d3510", "#c58a16")
COMMON = "RAPID-LLM analytical predictions | Gemma 3 4B text | A100 80 GiB | BF16 | output 128"


def token_label(value):
    return f"{value // 1024}K" if value >= 1024 else str(value)


def setup():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.labelsize": 11, "axes.titlesize": 13,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18, "legend.frameon": False,
                         "figure.facecolor": "white", "svg.fonttype": "none"})


def save(fig, folder, stem, title, conditions, note):
    fig.suptitle(title, fontsize=18, fontweight="bold", y=.98)
    fig.text(.5, .09, conditions, ha="center", fontsize=10)
    fig.text(.5, .052, COMMON, ha="center", fontsize=9, color="#444444")
    fig.text(.5, .016, note, ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .14, 1, .90), pad=1.3, h_pad=2.5, w_pad=2)
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(folder / f"{stem}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)


def series(ax, rows, x_field, y_field, color, label):
    rows = sorted(rows, key=lambda r: r[x_field])
    x = np.array([r[x_field] for r in rows])
    y = np.array([r[y_field] for r in rows])
    fit = np.array([r["fits_memory"] for r in rows])
    if (~fit).any():
        ax.plot(x, y, "--", color=color, alpha=.35, linewidth=1.5)
    ax.plot(x, np.where(fit, y, np.nan), "o-", color=color, label=label, linewidth=2.3, markersize=6)
    if (~fit).any():
        ax.scatter(x[~fit], y[~fit], marker="x", s=65, linewidths=2, color=color)


def generate_figures(packet):
    packet = Path(packet)
    data = packet / "data"
    rows = {r["case_id"]: r for r in json.loads((data / "results.json").read_text(encoding="utf-8"))}
    plan = json.loads((data / "plan.json").read_text(encoding="utf-8"))
    capacities = json.loads((data / "capacities.json").read_text(encoding="utf-8"))
    paired = json.loads((data / "comparisons.json").read_text(encoding="utf-8"))
    sweeps = {name: [rows[k] for k in keys] for name, keys in plan["sweeps"].items()}
    parameters, workloads = packet / "figures/parameters", packet / "figures/workloads"
    setup()
    contexts = (8192, 32768)
    fields = (("prefill_seconds", "Prefill latency (s)", "Prefill"),
              ("decode_ms_per_token", "Mean decode latency (ms/token/request)", "Decode"))

    def capacity(prompt, window, interval=6):
        return next(r for r in capacities if r["prompt_tokens"] == prompt
                    and r["window_tokens"] == window
                    and r["global_interval"] == (1 if window is None else interval))

    # Parameter studies: identical format for window and layer pattern.
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    windows = (256, 512, 1024, 2048, 4096, 8192, 65536)
    for i, prompt in enumerate(contexts):
        subset = [r for r in sweeps["window"] if r["prompt_tokens"] == prompt]
        dense = next(r for r in subset if r["attention"] == "dense")
        for ax, (field, ylabel, label) in zip(axes[i], fields):
            series(ax, [r for r in subset if r["attention"] == "swa"], "window_tokens", field, ORANGE, "SWA (5:1)")
            ax.axhline(dense[field], color=BLUE, linestyle=":", linewidth=2, label="Dense")
            ax.set(title=f"{label} | prompt {token_label(prompt)}", xlabel="Window tokens", ylabel=ylabel)
            ax.set_xscale("log", base=2)
            ax.set_xticks(windows, [token_label(w) for w in windows])
            ax.legend(fontsize=9)
    save(fig, parameters, "01_window_latency", "How window size affects prefill and decode latency",
         "Same-batch comparison: B=1 | local:global pattern 5:1",
         "All points fit capacity. The 64K window covers prompt + output and recovers Dense.")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8))
    for ax, prompt in zip(axes, contexts):
        values = [capacity(prompt, w)["max_batch"] for w in windows]
        dense = capacity(prompt, None)["max_batch"]
        ax.plot(windows, values, "o-", color=ORANGE, linewidth=2.3, label="SWA (5:1)")
        ax.axhline(dense, color=BLUE, linestyle=":", linewidth=2, label=f"Dense: B={dense}")
        for x, y in zip(windows, values):
            ax.annotate(str(y), (x, y), xytext=(0, 7), textcoords="offset points", ha="center", color=ORANGE)
        ax.set_xscale("log", base=2)
        ax.set_xticks(windows, [token_label(w) for w in windows])
        ax.set(title=f"Prompt {token_label(prompt)}", xlabel="Window tokens", ylabel="Maximum feasible batch",
               ylim=(0, max(values + [dense]) * 1.23))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=9, loc="lower left")
    save(fig, parameters, "02_window_capacity", "How window size affects maximum batch",
         "For each window: search B while fixing prompt, output, precision and layer pattern",
         "Full-workflow capacity; B fits and B+1 fails in complete simulations. No latency target imposed.")

    intervals = (2, 4, 6, 12, 35)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    for i, prompt in enumerate(contexts):
        subset = [next(r for r in sweeps["pattern"] if r["prompt_tokens"] == prompt and r["attention"] == "dense")]
        subset += [next(r for r in sweeps["pattern"] if r["prompt_tokens"] == prompt and r["global_interval"] == g)
                   for g in intervals]
        labels = [f"{name}\n{r['local_layers']}L/{r['global_layers']}G" for name, r in
                  zip(("Dense", "1:1", "3:1", "5:1", "11:1", "All local"), subset)]
        for ax, (field, ylabel, label) in zip(axes[i], fields):
            bars = ax.bar(range(6), [r[field] for r in subset], color=[BLUE] + [ORANGE] * 5, width=.65)
            ax.bar_label(bars, fmt="%.3f" if field == "prefill_seconds" else "%.2f", padding=4, fontsize=9)
            ax.set_xticks(range(6), labels, fontsize=9)
            ax.set(title=f"{label} | prompt {token_label(prompt)}", ylabel=ylabel,
                   ylim=(0, max(r[field] for r in subset) * 1.22))
            ax.grid(axis="x", visible=False)
    save(fig, parameters, "03_pattern_latency", "How local/global composition affects latency",
         "Same-batch comparison: B=1 | w=1024 | labels show actual counts in 34 layers",
         "All points fit. This is a cost sensitivity study; generation quality is not evaluated.")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8))
    for ax, prompt in zip(axes, contexts):
        subset = [capacity(prompt, None)] + [capacity(prompt, 1024, g) for g in intervals]
        labels = [f"{name}\n{r['local_layers']}L/{r['global_layers']}G" for name, r in
                  zip(("Dense", "1:1", "3:1", "5:1", "11:1", "All local"), subset)]
        values = [r["max_batch"] for r in subset]
        bars = ax.bar(range(6), values, color=[BLUE] + [ORANGE] * 5, width=.65)
        ax.bar_label(bars, padding=5)
        ax.set_xticks(range(6), labels, fontsize=9)
        ax.set(title=f"Prompt {token_label(prompt)}", ylabel="Maximum feasible batch", ylim=(0, max(values) * 1.23))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="x", visible=False)
    save(fig, parameters, "04_pattern_capacity", "How local/global composition affects maximum batch",
         "For each pattern: search B | w=1024 | same prompt and output",
         "Full-workflow B/B+1 boundaries. Capacity plateaus can persist as KV storage decreases.")

    # Workload studies: raw stage latency plus same-input feasible speedups.
    for field, ylabel, stage in fields:
        number = "05" if stage == "Prefill" else "06"
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8))
        for ax, prompt in zip(axes, (1024, 8192, 32768)):
            bound = max(capacity(prompt, None)["max_batch"], capacity(prompt, 1024)["max_batch"])
            for mode, color in (("dense", BLUE), ("swa", ORANGE)):
                subset = [r for r in sweeps["batch"] if r["prompt_tokens"] == prompt
                          and r["attention"] == mode and r["batch"] <= bound + 1]
                name = "Dense" if mode == "dense" else "SWA"
                limit = capacity(prompt, None if mode == "dense" else 1024)["max_batch"]
                series(ax, subset, "batch", field, color, f"{name} (max B={limit})")
            ax.set_xscale("log", base=2)
            ticks = [v for v in (1, 2, 4, 8, 16, 32, 64, 128) if v <= (bound + 1) * 1.1]
            ax.set_xticks(ticks, [str(v) for v in ticks])
            ax.set(title=f"Prompt {token_label(prompt)}", xlabel="Batch (concurrent requests)", ylabel=ylabel)
            ax.legend(fontsize=9)
        save(fig, workloads / "appendix", f"{number}_batch_{stage.lower()}_latency_multicontext", f"{stage} latency as batch size changes",
             "SWA: w=1024, local:global 5:1 | paired Dense/SWA inputs",
             "Circles fit full-workflow memory; crosses/dashed tails exceed it. Each panel stops at the SWA boundary + 1.")

        # Presentation main figures: one fixed context, one stage, exactly two data curves.
        fig, ax = plt.subplots(figsize=(10, 6))
        plotted = {}
        for mode, color, label in (("dense", BLUE, "Without SWA (Dense)"), ("swa", ORANGE, "With SWA")):
            subset = sorted([r for r in sweeps["batch"] if r["prompt_tokens"] == 8192
                             and r["attention"] == mode and r["fits_memory"]], key=lambda r: r["batch"])
            ax.plot([r["batch"] for r in subset], [r[field] for r in subset], "o-",
                    color=color, linewidth=2.5, markersize=7, label=label)
            last = subset[-1]
            assert last["batch"] == capacity(8192, None if mode == "dense" else 1024)["max_batch"]
            ax.annotate(f"B={last['batch']}", (last["batch"], last[field]), xytext=(0, 10),
                        textcoords="offset points", ha="center", color=color, fontsize=10)
            plotted[mode] = [r["case_id"] for r in subset]
        assert len(fig.axes) == 1 and len(ax.lines) == 2
        ax.set(xlabel="Batch size (concurrent requests)", ylabel=ylabel, xlim=(.5, 18), ylim=(0, None))
        ax.set_xticks([1, 2, 4, 8, 12, 14, 16, 17])
        ax.legend(loc="upper left", fontsize=11)
        save(fig, workloads, f"{number}_batch_{stage.lower()}_latency", f"{stage} latency vs batch size",
             "Fixed context (prompt): 8192 tokens | SWA w=1024, local:global 5:1",
             "Feasible full workflows only. Without SWA ends at B=14; with SWA ends at B=17.")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8))
    points = [r for r in sweeps["batch"] if r["prompt_tokens"] == 8192 and r["fits_memory"]]
    throughput_fields = (("decode_tokens_per_second", "Decode output tokens/s"),
                         ("output_tokens_per_second_including_prefill", "Output tokens/s including prefill"))
    for ax, (field, label) in zip(axes, throughput_fields):
        for mode, color, name in (("dense", BLUE, "Dense"), ("swa", ORANGE, "SWA")):
            subset = [r for r in points if r["attention"] == mode]
            series(ax, subset, "batch", field, color, name)
            best = max(subset, key=lambda r: r[field])
            ax.annotate(f"{best[field]:.0f} at B={best['batch']}", (best["batch"], best[field]),
                        xytext=(-5, 8), textcoords="offset points", ha="right", color=color)
        ax.set(xlabel="Batch size (concurrent requests)", ylabel=label, xlim=(.5, 18), ylim=(0, None))
        ax.set_xticks([1, 2, 4, 8, 12, 14, 16, 17])
    axes[0].legend(loc="upper left")
    save(fig, workloads, "12_batch_throughput", "Output throughput vs batch size",
         "Fixed prompt: 8192 tokens | SWA w=1024, local:global 5:1",
         "Each point counts all output tokens in the batch. The curves show feasible full workflows.")

    for study, x_field, groups, group_field, number, xlabel in (
        ("batch", "batch", (1024, 8192, 32768), "prompt_tokens", "07", "Batch (concurrent requests)"),
        ("context", "prompt_tokens", (1, 4, 8), "batch", "10", "Prompt tokens per request"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8))
        for ax, metric, stage in zip(axes, ("prefill_speedup", "decode_speedup"), ("Prefill", "Decode")):
            for group, color, marker in zip(groups, SHADES, ("o", "s", "^")):
                subset = sorted([r for r in paired if r["study"] == study and r[group_field] == group and r["both_fit"]],
                                key=lambda r: r[x_field])
                label = f"Prompt {token_label(group)}" if study == "batch" else f"B={group}"
                ax.plot([r[x_field] for r in subset], [r[metric] for r in subset], marker=marker,
                        color=color, linewidth=2.2, label=label)
            ax.axhline(1, color=BLUE, linestyle=":", linewidth=1.6)
            ax.set_xscale("log", base=2)
            if study == "batch":
                ticks = (1, 2, 4, 8, 16, 32, 64, 128)
                ax.set_xticks(ticks, [str(v) for v in ticks])
            else:
                ticks = (512, 1024, 4096, 8192, 16384, 32768, 65536)
                ax.set_xticks(ticks, [token_label(v) for v in ticks], rotation=20)
            ax.set(title=stage, xlabel=xlabel, ylabel="Latency speedup (Dense / SWA)")
            ax.set_ylim(bottom=.95)
            ax.legend(fontsize=9)
        save(fig, workloads, f"{number}_{study}_latency_benefit", f"When does SWA help more? {study.capitalize()} dependence",
             "Same B, prompt and output in every pair | SWA w=1024, pattern 5:1",
             "Only pairs where BOTH full workflows fit capacity are shown. Higher speedup means lower SWA latency.")

    for field, ylabel, stage in fields:
        number = "08" if stage == "Prefill" else "09"
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.8))
        for ax, batch in zip(axes, (1, 4, 8)):
            for mode, color in (("dense", BLUE), ("swa", ORANGE)):
                subset = [r for r in sweeps["context"] if r["batch"] == batch and r["attention"] == mode]
                series(ax, subset, "prompt_tokens", field, color, "Dense" if mode == "dense" else "SWA")
            ax.set_xscale("log", base=2)
            ticks = (512, 1024, 4096, 8192, 16384, 32768, 65536, 131072)
            ax.set_xticks(ticks, [token_label(v) for v in ticks], rotation=35)
            if stage == "Prefill":
                ax.set_yscale("log")
            ax.set(title=f"B={batch}", xlabel="Prompt tokens per request", ylabel=ylabel)
            ax.legend(fontsize=9)
        save(fig, workloads / "appendix", f"{number}_context_{stage.lower()}_latency_multibatch", f"{stage} latency as context length changes",
             "SWA: w=1024, local:global 5:1 | " + ("Prefill uses a logarithmic latency axis" if stage == "Prefill" else "Decode latency uses a linear axis"),
             "Crosses/dashed tails exceed full-workflow capacity and are theoretical timing references.")

        # Match the batch main figures: one stage, fixed workload condition, two curves.
        fig, ax = plt.subplots(figsize=(10, 6))
        for mode, color, label in (("dense", BLUE, "Without SWA (Dense)"), ("swa", ORANGE, "With SWA")):
            subset = sorted([r for r in sweeps["context"] if r["batch"] == 1
                             and r["attention"] == mode and r["fits_memory"]],
                            key=lambda r: r["prompt_tokens"])
            ax.plot([r["prompt_tokens"] for r in subset], [r[field] for r in subset], "o-",
                    color=color, linewidth=2.5, markersize=7, label=label)
            last = subset[-1]
            ax.annotate(token_label(last["prompt_tokens"]), (last["prompt_tokens"], last[field]),
                        xytext=(0, 10), textcoords="offset points", ha="center", color=color, fontsize=10)
        assert len(fig.axes) == 1 and len(ax.lines) == 2
        ax.set_xscale("log", base=2)
        ticks = (512, 1024, 4096, 8192, 16384, 32768, 65536, 131072)
        ax.set_xticks(ticks, [token_label(v) for v in ticks])
        ax.set(xlabel="Context length (prompt tokens per request)", ylabel=ylabel, ylim=(0, None))
        ax.legend(loc="upper left", fontsize=11)
        save(fig, workloads, f"{number}_context_{stage.lower()}_latency", f"{stage} latency vs context length",
             "Fixed batch size: 1 | SWA w=1024, local:global 5:1 | Context axis: log2; latency axis: linear",
             "Feasible full workflows only. Without SWA ends at 64K; with SWA reaches 128K in this sweep.")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8))
    prompts = sorted({r["prompt_tokens"] for r in capacities if "context" in r["studies"]})
    dense_values = [capacity(s, None)["max_batch"] for s in prompts]
    swa_values = [capacity(s, 1024)["max_batch"] for s in prompts]
    for values, color, label in ((dense_values, BLUE, "Dense"), (swa_values, ORANGE, "SWA")):
        axes[0].plot(prompts, values, "o-", color=color, label=label, linewidth=2.3)
    for s, d, w in zip(prompts, dense_values, swa_values):
        if d == w:
            axes[0].annotate(str(d), (s, d), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
        else:
            axes[0].annotate(str(d), (s, d), xytext=(-8, 5), textcoords="offset points", ha="right", color=BLUE, fontsize=9,
                             bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": .3})
            axes[0].annotate(str(w), (s, w), xytext=(8, 15), textcoords="offset points", ha="left", color=ORANGE, fontsize=9)
    ratios = [w/d if d else np.nan for d, w in zip(dense_values, swa_values)]
    axes[1].plot(prompts, ratios, "o-", color=ORANGE, linewidth=2.3)
    axes[1].axhline(1, color=BLUE, linestyle=":")
    for s, ratio in zip(prompts, ratios):
        if np.isfinite(ratio):
            axes[1].annotate(f"{ratio:.2f}x", (s, ratio), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
    if any(d == 0 for d in dense_values):
        axes[1].text(.03, .88, "At 128K: Dense cannot fit B=1;\nSWA/Dense capacity ratio is undefined.",
                     transform=axes[1].transAxes, ha="left", va="top", fontsize=9, color="#555555")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(prompts, [token_label(s) for s in prompts], rotation=30)
        ax.set_xlabel("Prompt tokens per request")
    axes[0].set(title="Full-workflow capacity", ylabel="Maximum feasible batch", ylim=(0, max(swa_values) * 1.18))
    axes[0].legend(fontsize=9)
    axes[1].set(title="Capacity benefit", ylabel="Maximum-batch ratio (SWA / Dense)", ylim=(.9, np.nanmax(ratios) * 1.18))
    save(fig, workloads / "appendix", "11_context_capacity_with_ratio", "How SWA changes capacity across context lengths",
         "SWA w=1024, pattern 5:1 | zero means even batch 1 does not fit",
         "Every boundary is verified with complete B/B+1 simulations. Capacity depends on current allocation assumptions.")

    findings = {"capacity_context": [{"prompt_tokens": s, "dense_max_batch": d, "swa_max_batch": w,
                                      "capacity_ratio": w/d if d else None}
                                     for s, d, w in zip(prompts, dense_values, swa_values)],
                "capacity_window": [r for r in capacities if "window" in r["studies"]],
                "capacity_pattern": [r for r in capacities if "pattern" in r["studies"]],
                "all_capacity_limiters_reported": sorted({r["limiting_phase_reported"] for r in capacities}),
                "feasible_latency_comparisons": [r for r in paired if r["both_fit"]],
                "figure_pairs": 16, "main_figure_pairs": 11, "appendix_figure_pairs": 5,
                "plot_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "batch_main_context_tokens": 8192,
                "batch_main_scope": "Single axes per stage; without/with SWA; only feasible full workflows",
                "context_main_batch_size": 1,
                "context_main_scope": "Single axes per stage; without/with SWA; feasible full workflows; log2 context axis and linear latency axis",
                "context_capacity_scope": "Supporting data and appendix only; no standalone context-capacity main figure",
                "scope": "Analytical predictions; whole-workflow feasibility; no quality evaluation"}
    (data / "findings.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
    print(f"Saved eleven main-directory and five appendix PNG/SVG pairs to {packet / 'figures'}", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    generate_figures(parser.parse_args().packet)
