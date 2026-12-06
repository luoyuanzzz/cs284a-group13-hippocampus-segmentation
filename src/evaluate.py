"""Paired internal-test evaluation for single-slice and context models.

The cache manifest stores unique case IDs in splits.train, splits.val and
splits.test. Cached masks and predictions are hard labels 0 (background),
1 (anterior) and 2 (posterior) on the same unpadded (Y, Z, X) RAS grid.
Prediction files are placed at <pred-dir>/<seed>/<mode>/<case-id>.npz.
Only the manifest's test cases are scored. A missing prediction is an error.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


MODES = ("single", "context")
METRICS = ("anterior", "posterior", "macro")
DEFAULT_SEEDS = (11, 22, 33)
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 2026


def dice_by_class(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Return foreground Dice for labels 1 and 2, with NaN for both empty.

    A class present in only one of the two arrays has Dice zero. The caller
    must supply aligned hard-label arrays. This function is also used during
    validation and accepts either an entire volume or an individual slice.
    """
    pred, target = np.asarray(pred), np.asarray(target)
    if pred.shape != target.shape:
        raise ValueError(f"Prediction shape {pred.shape} != target shape {target.shape}")
    scores = []
    for label in (1, 2):
        guess, truth = pred == label, target == label
        total = np.count_nonzero(guess) + np.count_nonzero(truth)
        scores.append(2.0 * np.count_nonzero(guess & truth) / total if total else float("nan"))
    return scores[0], scores[1]


def _dice_vector(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    classes = dice_by_class(pred, target)
    valid = [score for score in classes if np.isfinite(score)]
    return np.array([*classes, float(np.mean(valid)) if valid else np.nan])


def _load_test_ids(cache_dir: Path) -> list[str]:
    path = cache_dir / "manifest.json"
    with path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    splits = manifest.get("splits") if isinstance(manifest, dict) else None
    if not isinstance(splits, dict):
        raise ValueError(f"{path} must contain a 'splits' mapping")
    seen = set()
    for split in ("train", "val", "test"):
        case_ids = splits.get(split)
        if not isinstance(case_ids, list):
            raise ValueError(f"{path} must contain a list of case IDs for '{split}'")
        for case in case_ids:
            if not isinstance(case, str) or case in ("", ".", "..") or any(c in case for c in "/\\\0"):
                raise ValueError(f"Invalid case ID in '{split}' of {path}: {case!r}")
            if case in seen:
                raise ValueError(f"Duplicate case ID in {path}: {case!r}")
            seen.add(case)
    if not splits["test"]:
        raise ValueError(f"No test cases in {path}")
    return splits["test"]


def _array(path: Path, key: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as contents:
        if key not in contents:
            raise ValueError(f"{path} does not contain '{key}'")
        return contents[key]


def _labels(path: Path, key: str) -> np.ndarray:
    array = _array(path, key)
    if array.ndim != 3 or not array.size:
        raise ValueError(f"{path} '{key}' must have a nonempty 3D shape, got {array.shape}")
    if array.dtype.kind in "biu":
        valid = array.min() >= 0 and array.max() <= 2
    elif array.dtype.kind == "f":
        valid = bool(np.all((array == 0) | (array == 1) | (array == 2)))
    else:
        valid = False
    if not valid:
        raise ValueError(f"{path} '{key}' must contain only hard labels 0, 1 and 2")
    return array


def _pred_path(pred_dir: Path, seed: int, mode: str, case: str) -> Path:
    return pred_dir / str(seed) / mode / f"{case}.npz"


def _statistics(values: np.ndarray) -> dict:
    values = values[np.isfinite(values)]
    return {
        "n": int(values.size),
        "mean": float(values.mean()) if values.size else None,
        "sd": float(values.std(ddof=1)) if values.size > 1 else None,
        "median": float(np.median(values)) if values.size else None,
    }


def _summarize(values: np.ndarray) -> dict:
    return {metric: _statistics(values[..., index]) for index, metric in enumerate(METRICS)}


def _finite_mean(values: np.ndarray, axis: int) -> np.ndarray:
    valid = np.isfinite(values)
    n = valid.sum(axis=axis)
    totals = np.where(valid, values, 0.0).sum(axis=axis)
    return np.divide(totals, n, out=np.full(totals.shape, np.nan), where=n > 0)


def _bootstrap_interval(values: np.ndarray) -> list[float] | None:
    """Resample paired volume deltas after averaging over the evaluated seeds."""
    values = values[np.isfinite(values)]
    if values.size < 2:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.empty(BOOTSTRAP_DRAWS, dtype=np.float64)
    for start in range(0, BOOTSTRAP_DRAWS, 256):
        stop = min(start + 256, BOOTSTRAP_DRAWS)
        sampled = rng.integers(values.size, size=(stop - start, values.size))
        means[start:stop] = values[sampled].mean(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def _select_slice(
    single: np.ndarray, context: np.ndarray, target: np.ndarray, high: bool
) -> tuple[int, float]:
    """Select a coronal slice using the most extreme finite signed Dice delta."""
    # Background-only agreement is not informative. Only score slices with
    # foreground in any of the three segmentations.
    roi = np.any((single != 0) | (context != 0) | (target != 0), axis=(1, 2))
    indices = np.flatnonzero(roi)
    if not len(indices):
        return target.shape[0] // 2, float("nan")
    candidates = []
    fallback = []
    for s in indices:
        delta = _dice_vector(context[s], target[s])[-1] - _dice_vector(single[s], target[s])[-1]
        foreground = int(np.count_nonzero(target[s]))
        rank = delta if high else -delta
        if np.isfinite(delta):
            candidates.append((rank, foreground, -int(s), float(delta)))
        else:
            error_reduction = np.count_nonzero(single[s] != target[s]) - np.count_nonzero(context[s] != target[s])
            fallback.append((error_reduction if high else -error_reduction, foreground, -int(s), float("nan")))
    _, _, negative_index, delta = max(candidates or fallback)
    return -negative_index, delta


def _render_overlay(
    path: Path,
    case: str,
    seed: int,
    image: np.ndarray,
    single: np.ndarray,
    context: np.ndarray,
    target: np.ndarray,
    *,
    high: bool,
    case_delta: float,
    seed_scores: dict,
) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    s, slice_delta = _select_slice(single, context, target, high)
    finite = image[np.isfinite(image)].astype(np.float64, copy=False)
    sample = finite[finite != 0]
    if not sample.size:
        sample = finite
    lo, hi = np.percentile(sample, (1, 99)) if sample.size else (0.0, 1.0)
    if lo >= hi:
        lo, hi = lo - 0.5, hi + 0.5
    # The palette is shared across ground truth and both model predictions.
    colors = ((1.0, 0.67, 0.16, 0.57), (0.16, 0.83, 0.93, 0.57))
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.25))
    for ax, title, mask in zip(
        axes, ("MRI", "Reference", "Single slice", "Slice context"), (None, target, single, context)
    ):
        ax.imshow(image[s], cmap="gray", origin="lower", vmin=lo, vmax=hi, interpolation="nearest")
        if mask is not None:
            overlay = np.zeros((*mask.shape[1:], 4), dtype=np.float32)
            for label, color in enumerate(colors, 1):
                overlay[mask[s] == label] = color
            ax.imshow(overlay, origin="lower", interpolation="nearest")
        ax.set_title(title)
        ax.set_axis_off()
    ranking = "Highest" if high else "Lowest"
    fig.suptitle(f"{ranking} paired volume Dice delta  ·  {case}", fontsize=15, fontweight="bold")
    fig.text(
        0.5, 0.87,
        f"Across seeds {case_delta:+.3f}  |  Seed {seed} {seed_scores['delta']:+.3f}  |  Coronal slice {s}",
        ha="center", fontsize=11,
    )
    legend = [Patch(facecolor=rgba[:3], label=label.capitalize()) for rgba, label in zip(colors, METRICS[:2])]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.12, top=0.82, wspace=0.09)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    return {
        "file": path.name,
        "case_id": case,
        "seed": seed,
        "coronal_slice_zero_based": s,
        "seed_averaged_volume_macro_delta": case_delta,
        "representative_seed_volume_macro": seed_scores,
        "slice_macro_delta": slice_delta if np.isfinite(slice_delta) else None,
    }


def evaluate(cache_dir: Path, pred_dir: Path, out_dir: Path, seeds: tuple[int, ...]) -> dict:
    """Score all requested seed pairs, write the report assets, and return the summary."""
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise ValueError("Provide at least one seed, with no duplicates or negative seeds")
    case_ids = _load_test_ids(cache_dir)
    scores = {mode: np.full((len(seeds), len(case_ids), len(METRICS)), np.nan) for mode in MODES}
    for case_index, case in enumerate(case_ids):
        target = _labels(cache_dir / "cases" / f"{case}.npz", "mask")
        for seed_index, seed in enumerate(seeds):
            for mode in MODES:
                path = _pred_path(pred_dir, seed, mode, case)
                pred = _labels(path, "pred")
                if pred.shape != target.shape:
                    raise ValueError(f"{path} shape {pred.shape} != unpadded mask shape {target.shape}")
                scores[mode][seed_index, case_index] = _dice_vector(pred, target)
    scores["delta"] = scores["context"] - scores["single"]
    case_deltas = _finite_mean(scores["delta"], axis=0)
    seed_deltas = _finite_mean(scores["delta"], axis=1)
    case_summary = _summarize(case_deltas)
    for index, metric in enumerate(METRICS):
        case_summary[metric]["bootstrap_95_ci"] = _bootstrap_interval(case_deltas[:, index])
    summary = {
        "test_case_count": len(case_ids),
        "test_case_ids": case_ids,
        "seeds": list(seeds),
        "definitions": {
            "labels": {"1": "anterior", "2": "posterior"},
            "dice": "2 * intersection / (reference count + prediction count), using full unpadded volumes.",
            "empty_masks": "Both empty for a class is undefined and excluded; exactly one empty gives zero.",
            "macro": "Mean of defined foreground classes per model and volume; undefined if neither is defined.",
            "delta": "Context minus single-slice. Each pair contributes only if both model values are defined for that metric.",
            "pooled": "Summaries of all defined seed-volume values; the same volume can contribute once per seed.",
            "seed_averaged_per_volume_delta": "Average each volume's defined paired deltas across seeds, then weight each volume equally.",
            "across_seed_mean_delta": "Summarize the equally weighted per-seed mean paired deltas; SD is across seeds.",
            "bootstrap": (
                f"Descriptive percentile interval from {BOOTSTRAP_DRAWS} resamples of volume-level paired deltas "
                f"with replacement (RNG seed {BOOTSTRAP_SEED}), conditional on the chosen seeds. "
                "No patient linkage is assumed or tested, so these are not subject-level intervals and do not "
                "establish independence or significance. Interval omitted when fewer than two deltas are defined."
            ),
            "overlays": (
                "Select the highest and lowest volumes by mean paired macro Dice delta across seeds, even when "
                "both have the same sign. Pick the seed closest to the selected volume's mean. Pick a coronal "
                "slice by highest or lowest defined paired slice Dice delta, then larger reference foreground, "
                "then smaller slice index. If all foreground slices have undefined paired Dice, use signed voxel "
                "error reduction instead. With only one ranked volume, it can appear in both example slots."
            ),
        },
        "overall": {name: _summarize(block) for name, block in scores.items()},
        "per_seed": {
            str(seed): {name: _summarize(block[i]) for name, block in scores.items()}
            for i, seed in enumerate(seeds)
        },
        "across_seed_mean_delta": _summarize(seed_deltas),
        "seed_averaged_per_volume_delta": case_summary,
        "overlay_examples": {},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    ranked = np.flatnonzero(np.isfinite(case_deltas[:, -1]))
    for rank, high in (("high_gain", True), ("low_gain", False)):
        if not ranked.size:
            summary["overlay_examples"][rank] = None
            continue
        # Use case ID order for reproducible tie breaking, and when possible
        # use two distinct examples even if every case has the same delta.
        by_delta = sorted(ranked, key=lambda j: (case_deltas[j, -1], case_ids[j]))
        case_index = by_delta[-1] if high else by_delta[0]
        case, case_delta = case_ids[case_index], float(case_deltas[case_index, -1])
        valid_seeds = np.flatnonzero(np.isfinite(scores["delta"][:, case_index, -1]))
        seed_index = min(valid_seeds, key=lambda i: (abs(scores["delta"][i, case_index, -1] - case_delta), seeds[i]))
        seed = seeds[seed_index]
        cache_path = cache_dir / "cases" / f"{case}.npz"
        target = _labels(cache_path, "mask")
        image = _array(cache_path, "image")
        if image.shape != target.shape or image.dtype.kind not in "fiub":
            raise ValueError(f"{cache_path} 'image' must be numeric and match mask shape {target.shape}")
        masks = [_labels(_pred_path(pred_dir, seed, mode, case), "pred") for mode in MODES]
        seed_scores = {name: float(block[seed_index, case_index, -1]) for name, block in scores.items()}
        summary["overlay_examples"][rank] = _render_overlay(
            out_dir / f"overlay_{rank}.png", case, seed, image, *masks, target,
            high=high, case_delta=case_delta, seed_scores=seed_scores,
        )
    with (out_dir / "paired_dice.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "case_id", *(f"{name}_{metric}" for name in scores for metric in METRICS)])
        for i, seed in enumerate(seeds):
            for j, case in enumerate(case_ids):
                vals = [float(v) if np.isfinite(v) else "" for block in scores.values() for v in block[i, j]]
                writer.writerow([seed, case, *vals])
    with (out_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    args = parser.parse_args()
    summary = evaluate(args.cache_dir, args.pred_dir, args.out_dir, tuple(args.seeds))
    delta = summary["seed_averaged_per_volume_delta"]["macro"]["mean"]
    text = f"{delta:+.4f}" if delta is not None else "undefined"
    print(f"Scored {summary['test_case_count']} paired test volumes over {len(args.seeds)} seed(s).")
    print(f"Average paired macro Dice delta (context minus single): {text}")
    print(f"Wrote evaluation results to {args.out_dir}")


if __name__ == "__main__":
    main()
