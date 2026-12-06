"""Build a labeled, volume-disjoint cache for MSD Task04_Hippocampus."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
import random
import re
import tempfile

import numpy as np


SPLIT_NAMES = ("train", "val", "test")
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
LABELS = {0: "background", 1: "anterior", 2: "posterior"}
AFFINE_TOLERANCE_MM = 1e-4


@dataclass(frozen=True)
class Case:
    case_id: str
    image: Path
    mask: Path


def nifti_id(name: str) -> str:
    suffix = next((s for s in (".nii.gz", ".nii") if name.endswith(s)), None)
    case_id = name.removesuffix(suffix) if suffix else ""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", case_id):
        raise ValueError(f"Invalid NIfTI case filename: {name!r}")
    return case_id


def inventory(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise ValueError(f"Missing dataset directory: {directory}")
    result = {}
    for path in sorted(directory.iterdir()):
        if (
            path.name.startswith(".")
            or not path.is_file()
            or not path.name.endswith((".nii.gz", ".nii"))
        ):
            continue
        case_id = nifti_id(path.name)
        if case_id in result:
            raise ValueError(f"Duplicate case ID {case_id!r} in {directory}")
        result[case_id] = path
    return result


def metadata_path(root: Path, value: object, directory: str) -> Path:
    if not isinstance(value, str):
        raise ValueError(f"Expected a metadata path in {directory}, got {value!r}")
    path = Path(value)
    # Only direct paths in the named labeled directory are allowed.
    if path.parent != Path(directory):
        raise ValueError(f"Expected {directory}/<case>.nii.gz, got {value!r}")
    nifti_id(path.name)
    return root / path


def find_cases(root: Path) -> tuple[list[Case], dict]:
    images = inventory(root / "imagesTr")
    masks = inventory(root / "labelsTr")
    if images.keys() != masks.keys():
        raise ValueError(
            f"Unpaired labeled files: images without masks={sorted(images.keys() - masks.keys())}; "
            f"masks without images={sorted(masks.keys() - images.keys())}"
        )
    if not images:
        raise ValueError(f"No labeled NIfTI volumes found at {root}")
    metadata_file = root / "dataset.json"
    excluded_path = root / "imagesTs"
    excluded = inventory(excluded_path) if excluded_path.is_dir() else {}
    audit = {
        "pairing_source": "imagesTr/labelsTr filename stem inventory",
        "labeled_case_count": len(images),
        "imagesTs_excluded": True,
        "imagesTs_present_on_disk": excluded_path.is_dir(),
        "imagesTs_nifti_count_on_disk": len(excluded),
    }
    if metadata_file.is_file():
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or not isinstance(metadata.get("training"), list):
            raise ValueError(f"{metadata_file} does not contain a training list")
        if "numTraining" in metadata and metadata["numTraining"] != len(metadata["training"]):
            raise ValueError(f"{metadata_file} numTraining does not match its training list")
        # MSD describes this single-channel task as T1 MRI. Labels are checked
        # numerically below rather than depending on the casing of metadata.
        annotated = set()
        for entry in metadata["training"]:
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid training entry in {metadata_file}: {entry!r}")
            image = metadata_path(root, entry.get("image"), "imagesTr")
            mask = metadata_path(root, entry.get("label"), "labelsTr")
            case_id = nifti_id(image.name)
            if (
                case_id in annotated
                or images.get(case_id) != image
                or masks.get(case_id) != mask
            ):
                raise ValueError(f"Invalid, missing, or repeated labeled pair: {entry!r}")
            annotated.add(case_id)
        if annotated != set(images):
            raise ValueError(
                "Visible labeled pairs absent from dataset.json: "
                f"{sorted(set(images) - annotated)}"
            )
        test_entries = metadata.get("test")
        audit.update(
            pairing_source="dataset.json training list cross-checked against imagesTr/labelsTr",
            dataset_json_sha256=file_digest(metadata_file),
            dataset_json_num_training=metadata.get("numTraining"),
            dataset_json_num_test=metadata.get("numTest"),
            dataset_json_test_entries=len(test_entries) if isinstance(test_entries, list) else None,
        )
    return [Case(i, images[i], masks[i]) for i in sorted(images)], audit


def read_participant_map(path: Path, case_ids: set[str]) -> dict[str, str]:
    """Read an optional authoritative case-to-participant linkage file."""
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"case_id", "participant_id"}.issubset(reader.fieldnames or ()):
            raise ValueError("Participant CSV must contain case_id and participant_id columns")
        for row in reader:
            case_id = (row["case_id"] or "").strip()
            participant_id = (row["participant_id"] or "").strip()
            if case_id not in case_ids or case_id in result or not participant_id:
                raise ValueError(f"Invalid or repeated participant mapping for case {case_id!r}")
            result[case_id] = participant_id
    if result.keys() != case_ids:
        raise ValueError(f"Participant mapping is missing cases: {sorted(case_ids - result.keys())}")
    return result


def split_cases(
    case_ids: list[str], seed: int, participants: dict[str, str] | None = None
) -> tuple[dict[str, list[str]], dict[str, int]]:
    groups: dict[str, list[str]] = {}
    for case_id in sorted(case_ids):
        group = case_id if participants is None else participants[case_id]
        groups.setdefault(group, []).append(case_id)
    group_ids = sorted(groups)
    if len(group_ids) < len(SPLIT_NAMES):
        raise ValueError("At least three independent split units are required")
    random.Random(seed).shuffle(group_ids)
    boundaries = [0, *itertools.accumulate(len(groups[g]) for g in group_ids)]
    targets = [len(case_ids) * f for f in SPLIT_FRACTIONS]
    # Use whole groups and choose the nearest counts along the seeded order.
    # The extra tie-breaks make equal-rounded counts deterministic.
    def score(cuts: tuple[int, int]) -> tuple[float, float, int, int]:
        left, right = cuts
        counts = (
            boundaries[left],
            boundaries[right] - boundaries[left],
            boundaries[-1] - boundaries[right],
        )
        residuals = [n - t for n, t in zip(counts, targets)]
        return (
            round(sum(x * x for x in residuals), 10),
            abs(counts[1] - counts[2]),
            left,
            right,
        )

    left, right = min(itertools.combinations(range(1, len(group_ids)), 2), key=score)
    units = dict(
        zip(SPLIT_NAMES, (group_ids[:left], group_ids[left:right], group_ids[right:]))
    )
    splits = {
        name: sorted(case for group in group_list for case in groups[group])
        for name, group_list in units.items()
    }
    flattened = [case for values in splits.values() for case in values]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(case_ids):
        raise RuntimeError("Volume allocation has an overlap or missing case")
    if len({g for groups_in_split in units.values() for g in groups_in_split}) != len(group_ids):
        raise RuntimeError("Split-unit allocation has an overlap or missing unit")
    return splits, {name: len(values) for name, values in units.items()}


def file_digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_geometry(image, mask, case_id: str, space: str) -> None:
    if len(image.shape) != 3 or image.shape != mask.shape or any(s < 1 for s in image.shape):
        raise ValueError(
            f"{case_id} {space}: expected matching 3D shapes, got {image.shape}, {mask.shape}"
        )
    for kind, vol in (("image", image), ("mask", mask)):
        affine = vol.affine
        if (
            affine is None
            or not np.isfinite(affine).all()
            or not np.array_equal(affine[3], [0, 0, 0, 1])
            or np.linalg.matrix_rank(affine[:3, :3]) != 3
        ):
            raise ValueError(f"{case_id} {space}: invalid {kind} affine")
    # Compare voxel world positions at every extreme instead of relying on
    # elementwise affine tolerances that could accumulate across a volume.
    corners = np.array(list(itertools.product(*((0, max(1, n - 1)) for n in image.shape))))
    delta = image.affine - mask.affine
    distance = np.linalg.norm(corners @ delta[:3, :3].T + delta[:3, 3], axis=1).max()
    if distance > AFFINE_TOLERANCE_MM:
        raise ValueError(
            f"{case_id} {space}: image/mask geometry differs by {distance:.6g} world units"
        )


def prepare_case(case: Case, nib) -> tuple[dict[str, np.ndarray], dict]:
    image_on_disk = nib.load(case.image)
    mask_on_disk = nib.load(case.mask)
    verify_geometry(image_on_disk, mask_on_disk, case.case_id, "original")
    image_ras = nib.as_closest_canonical(image_on_disk)
    mask_ras = nib.as_closest_canonical(mask_on_disk)
    verify_geometry(image_ras, mask_ras, case.case_id, "RAS")
    if nib.aff2axcodes(image_ras.affine) != ("R", "A", "S"):
        raise ValueError(f"{case.case_id}: canonical voxel axes are not RAS")

    image = image_ras.get_fdata(dtype=np.float32, caching="unchanged")
    labels = mask_ras.get_fdata(dtype=np.float64, caching="unchanged")
    if not np.isfinite(image).all():
        raise ValueError(f"{case.case_id}: image contains non-finite intensities")
    label_values, label_counts = np.unique(labels, return_counts=True)
    if not np.isin(label_values, list(LABELS)).all():
        raise ValueError(f"{case.case_id}: invalid mask label values {label_values.tolist()}")
    if not np.any(label_values > 0):
        raise ValueError(f"{case.case_id}: no foreground in labeled volume")

    mean = float(image.mean(dtype=np.float64))
    std = float(image.std(dtype=np.float64))
    if std <= 1e-8 or not np.isfinite(std):
        raise ValueError(f"{case.case_id}: image intensity has zero or invalid variance")
    image_data_hash = hashlib.sha256(
        np.ascontiguousarray(image, dtype="<f4").tobytes()
    ).hexdigest()
    normalized = (image.astype(np.float64) - mean) / std
    # Canonical NIfTI uses (X, Y, Z); index the coronal normal Y first.
    image_shw = np.ascontiguousarray(normalized.transpose(1, 2, 0), dtype=np.float32)
    mask_shw = np.ascontiguousarray(labels.transpose(1, 2, 0), dtype=np.uint8)
    arrays = {
        "image": image_shw,
        "mask": mask_shw,
        "affine_ras": np.asarray(image_ras.affine, dtype=np.float64),
    }
    stats = {
        "shape_shw": list(image_shw.shape),
        "original_shape_xyz": list(image_on_disk.shape),
        "original_axis_codes": list(nib.aff2axcodes(image_on_disk.affine)),
        "voxel_spacing_xyz": nib.affines.voxel_sizes(image_ras.affine).tolist(),
        "label_voxels": {str(k): int(dict(zip(label_values, label_counts)).get(k, 0)) for k in LABELS},
        "foreground_slices": int(np.count_nonzero(np.any(mask_shw > 0, axis=(1, 2)))),
        "image_mean": mean,
        "image_std": std,
        "image_sha256": file_digest(case.image),
        "mask_sha256": file_digest(case.mask),
        "canonical_image_voxels_sha256": image_data_hash,
    }
    return arrays, stats


def build_cache(
    data_root: Path, cache_dir: Path, split_seed: int, participant_map: Path | None = None
) -> dict:
    import nibabel as nib

    data_root = data_root.expanduser().resolve()
    cache_dir = cache_dir.expanduser().resolve()
    cases, inventory_audit = find_cases(data_root)
    case_ids = [case.case_id for case in cases]
    participants = (
        read_participant_map(participant_map, set(case_ids)) if participant_map else None
    )
    splits, split_unit_counts = split_cases(case_ids, split_seed, participants)
    assigned_split = {
        case_id: split for split, values in splits.items() for case_id in values
    }
    split_stats = {
        split: {
            "cases": len(splits[split]),
            "coronal_slices": 0,
            "foreground_slices": 0,
            "label_voxels": {str(k): 0 for k in LABELS},
        }
        for split in SPLIT_NAMES
    }
    manifest = {
        "schema_version": 1,
        "dataset": "MSD Task04_Hippocampus",
        "inventory": inventory_audit,
        "data_root": str(data_root),
        "labels": {str(k): v for k, v in LABELS.items()},
        "preprocessing": {
            "orientation": "nearest RAS voxel order (axis permutations/flips only)",
            "coronal_array_axes": ["Y", "Z", "X"],
            "affine_ras_input_axes": ["X", "Y", "Z"],
            "resampling": "none",
            "image_dtype": "float32",
            "mask_dtype": "uint8",
            "normalization": "per-volume z-score over all voxels (population standard deviation)",
            "max_image_mask_corner_disagreement_mm": AFFINE_TOLERANCE_MM,
            "nibabel_version": nib.__version__,
            "numpy_version": np.__version__,
        },
        "split_seed": split_seed,
        "split_target_fractions": dict(zip(SPLIT_NAMES, SPLIT_FRACTIONS)),
        "split_method": "seeded shuffle of sorted split units, then nearest joint target counts",
        "split_unit": "volume" if participants is None else "participant",
        "participant_linkage": (
            {
                "verified": False,
                "caveat": "No authoritative case-to-participant linkage was supplied. "
                "Splits are volume-disjoint, not verified participant-disjoint. Case filename "
                "suffixes were not interpreted as participant or hemisphere identifiers. "
                "Different volumes may come from the same participant.",
            }
            if participants is None
            else {
                "verified": False,
                "source": "user-supplied case-to-participant mapping",
                "mapping_sha256": file_digest(participant_map),
                "caveat": "Splits are participant-disjoint conditional on the supplied linkage. "
                "This script checked its coverage, not its provenance.",
            }
        ),
        "splits": splits,
        "split_counts": {name: len(values) for name, values in splits.items()},
        "split_unit_counts": split_unit_counts,
        "split_stats": split_stats,
        "cases": {},
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Avoid leaving a partly prepared new cache behind if any volume fails.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=cache_dir) as directory:
        stage = Path(directory)
        seen_images: dict[tuple[tuple[int, ...], str], tuple[str, str]] = {}
        same_split_duplicates = []
        for case in cases:
            arrays, stats = prepare_case(case, nib)
            split = assigned_split[case.case_id]
            image_key = (tuple(stats["shape_shw"]), stats["canonical_image_voxels_sha256"])
            if image_key in seen_images:
                other_id, other_split = seen_images[image_key]
                if other_split != split:
                    raise ValueError(
                        f"Exact canonical image duplicates span splits: {other_id} ({other_split}) "
                        f"and {case.case_id} ({split}). Investigate the source inventory."
                    )
                same_split_duplicates.append([other_id, case.case_id])
            else:
                seen_images[image_key] = (case.case_id, split)
            filename = f"{case.case_id}.npz"
            stats.update(
                image_path=str(case.image.relative_to(data_root)),
                mask_path=str(case.mask.relative_to(data_root)),
                cache_path=f"cases/{filename}",
                split=split,
            )
            stats_for_split = split_stats[split]
            stats_for_split["coronal_slices"] += stats["shape_shw"][0]
            stats_for_split["foreground_slices"] += stats["foreground_slices"]
            for label, count in stats["label_voxels"].items():
                stats_for_split["label_voxels"][label] += count
            manifest["cases"][case.case_id] = stats
            np.savez_compressed(stage / filename, **arrays)
        manifest["exact_image_duplicate_audit"] = {
            "cross_split_count": 0,
            "same_split_case_pairs": same_split_duplicates,
        }
        staged_manifest = stage / "manifest.json"
        staged_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        cases_dir = cache_dir / "cases"
        cases_dir.mkdir(exist_ok=True)
        for case_id in case_ids:
            filename = f"{case_id}.npz"
            (stage / filename).replace(cases_dir / filename)
        staged_manifest.replace(cache_dir / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path, help="Extracted Task04_Hippocampus")
    parser.add_argument("--cache-dir", required=True, type=Path, help="Destination for prepared data")
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument(
        "--participant-map",
        type=Path,
        help="Optional authoritative CSV with case_id,participant_id for every labeled volume",
    )
    args = parser.parse_args()
    try:
        manifest = build_cache(args.data_root, args.cache_dir, args.split_seed, args.participant_map)
    except ModuleNotFoundError as error:
        if error.name != "nibabel":
            raise
        parser.exit(1, "Data preparation requires nibabel. Install the project dependencies.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")
    summary = ", ".join(f"{name}={count}" for name, count in manifest["split_counts"].items())
    print(f"Prepared {sum(manifest['split_counts'].values())} labeled volumes ({summary}).")
    print(f"Manifest: {(args.cache_dir / 'manifest.json').resolve()}")
    print(manifest["participant_linkage"]["caveat"])


if __name__ == "__main__":
    main()
