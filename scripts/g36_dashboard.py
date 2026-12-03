"""Render a four-version dashboard from the three real dev runs per version."""
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    versions = ["M0+A0", "M1+A0", "M0+A1", "M1+A1"]
    metrics = [
        ("score", "Composite score"),
        ("tokens_per_turn", "Tokens per turn"),
        ("latency_p50_ms", "Median latency (ms)"),
        ("ungrounded_rate", "Turns with ungrounded citations (%)"),
    ]
    by_version = {}
    for version in versions:
        summaries = []
        for seed in (13, 42, 2026):
            path = Path(f"results/G36_{version}_dev_s{seed}.json")
            run = json.loads(path.read_text())
            if run["backend"] != "hf" or run["seed"] != seed or run["config"] != version:
                raise ValueError(f"Invalid dashboard input: {path}")
            summaries.append(run["summary"])
        by_version[version] = summaries

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    fig.suptitle("G36 QanoonArena practice set · mean over three seeds")
    for ax, (key, label) in zip(axes.flat, metrics):
        factor = 100 if key == "ungrounded_rate" else 1
        values = [mean(run[key] for run in by_version[v]) * factor for v in versions]
        bars = ax.bar(versions, values, color=["#607589", "#337c78", "#5a6899", "#35624f"])
        ax.set_title(label, loc="left")
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_ylim(0, max(1, max(values) * 1.17))
        ax.spines[["top", "right"]].set_visible(False)
    Path("report").mkdir(exist_ok=True)
    fig.savefig("report/dashboard.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
