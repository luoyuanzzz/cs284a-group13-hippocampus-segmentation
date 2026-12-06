"""Plot held-out, seed-averaged paired differences from the frozen comparison."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def validated_results(directory):
    evaluation = directory / "evaluation"
    protocol = json.loads((directory / "protocol.json").read_text())
    frozen = json.loads((directory / "frozen_evaluation.json").read_text())
    summary = json.loads((evaluation / "summary.json").read_text())
    if frozen["protocol_sha256"] != hashlib.sha256((directory / "protocol.json").read_bytes()).hexdigest():
        raise ValueError("Frozen protocol digest differs from the actual protocol")
    with (evaluation / "paired_dice.csv").open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    seeds = protocol["seeds"]
    cases = summary["test_case_ids"]
    expected = {(str(seed), case) for seed in seeds for case in cases}
    found = {(row["seed"], row["case_id"]) for row in rows}
    if found != expected or len(rows) != len(expected) or len(cases) != protocol["counts"]["test"]:
        raise ValueError("Held-out results do not cover every planned seed and volume exactly once")
    if len(frozen["checkpoints"]) != 2 * len(seeds):
        raise ValueError("Incomplete checkpoint list")
    training_seconds = 0
    for seed in seeds:
        pair = [c for c in frozen["checkpoints"] if c["seed"] == seed]
        if {c["mode"] for c in pair} != {"single", "context"} or len({c["initial_sha256"] for c in pair}) != 1:
            raise ValueError(f"Seed {seed} is not a matched pair")
        for c in pair:
            checkpoint = directory / c["checkpoint"]
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != c["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint digest mismatch: {checkpoint}")
            history = json.loads((checkpoint.parent / "history.json").read_text())
            if len(history) != protocol["epochs"]:
                raise ValueError(f"Incomplete training history: {checkpoint.parent}")
            winner = max(history, key=lambda row: row["val_macro_dice"])
            if (winner["epoch"], winner["val_macro_dice"]) != (c["epoch"], c["validation_macro_dice"]):
                raise ValueError(f"Selected epoch does not match held-out validation: {checkpoint}")
            training_seconds += sum(r["seconds"] for r in history)
    values = {}
    for metric in ("anterior", "posterior", "macro"):
        values[metric] = []
        for case in cases:
            result = [float(r[f"delta_{metric}"]) for r in rows if r["case_id"] == case and r[f"delta_{metric}"]]
            values[metric].append(float(np.mean(result)) if result else np.nan)
        expected_mean = summary["seed_averaged_per_volume_delta"][metric]["mean"]
        if not np.isclose(np.nanmean(values[metric]), expected_mean, rtol=1e-10, atol=1e-13):
            raise ValueError(f"Per-case rows do not agree with summary for {metric}")
    return evaluation, protocol, summary, values, training_seconds


def plot(evaluation, protocol, summary, values):
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#263444",
                         "xtick.color": "#405166", "ytick.color": "#405166"})
    palette = {"gain": "#176d80", "loss": "#ae5136", "muted": "#53677b", "line": "#c3ced9"}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.2, 4.05),
                                 gridspec_kw={"width_ratios": [1.55, 1]}, layout="constrained")
    diffs = np.sort(100 * np.asarray(values["macro"]))
    diffs = diffs[np.isfinite(diffs)]
    ranks = np.arange(1, len(diffs) + 1)
    colors = [palette["gain"] if d >= 0 else palette["loss"] for d in diffs]
    ax.axhline(0, color=palette["muted"], linewidth=.9)
    ax.vlines(ranks, 0, diffs, color=colors, alpha=.7, linewidth=1.2)
    ax.scatter(ranks, diffs, color=colors, s=16, zorder=3)
    ax.set(xlabel="Held-out MRI volumes, ranked", ylabel="Macro Dice change (pp)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.grid(axis="y", color="#e7edf3", linewidth=.7)
    ax.set_axisbelow(True)
    ax.set_title("Change by volume", loc="left", fontweight="semibold")

    for y, name in enumerate(("macro", "posterior", "anterior")):
        v = summary["seed_averaged_per_volume_delta"][name]
        mean = 100 * v["mean"]
        interval = v["bootstrap_95_ci"]
        if interval:
            low, high = (100 * i for i in interval)
            bx.hlines(y, low, high, color=palette["muted"], linewidth=1.7, zorder=2)
        color = palette["gain"] if mean >= 0 else palette["loss"]
        bx.scatter([mean], [y], color=color, s=55, zorder=3)
    bx.axvline(0, color=palette["muted"], linewidth=.9, zorder=1)
    bx.set_yticks([0, 1, 2], labels=["Macro", "Posterior", "Anterior"])
    bx.set(xlabel="Mean paired Dice change (pp)", ylim=(-.55, 2.55))
    bx.grid(axis="x", color="#e7edf3", linewidth=.7)
    bx.set_axisbelow(True)
    bx.set_title("Mean and volume-resampling interval", loc="left", fontweight="semibold")
    fig.suptitle(f"Adjacent minus single slice  |  {len(diffs)} held-out volumes, {len(protocol['seeds'])} paired seeds",
                 x=.015, ha="left", fontweight="semibold", color="#132337")
    fig.savefig(evaluation / "paired_changes.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(evaluation / "paired_changes.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=Path("results/paired"))
    args = parser.parse_args()
    evaluation, protocol, summary, values, seconds = validated_results(args.result_dir)
    plot(evaluation, protocol, summary, values)
    print(f"Verified {len(summary['test_case_ids'])} test volumes, {len(protocol['seeds'])} seed pairs, "
          f"and all selected checkpoints. Summed epoch wall time: {seconds:.1f} s.")


if __name__ == "__main__":
    main()
