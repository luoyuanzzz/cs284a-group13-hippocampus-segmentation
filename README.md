# Adjacent Slice Context for Hippocampus Segmentation

CS 184A/284A, Fall 2026, Group 13. Sen Wang, Zijie Li, and Luoyuan Zhang.

A paired experiment on 39 held-out MRI volumes found mean foreground macro Dice of 85.784% with a repeated center slice and 86.429% with adjacent slices, a gain of 0.645 percentage points. This is an internal, volume-disjoint comparison, not a clinical-performance claim.

## Quick demo

For a read-only view with the saved outputs and plots, download and open `project.html` in your browser. GitHub does not render HTML files as web pages from the repository file view.

To run the demo, start Jupyter in the repository directory with Python 3.12. Install dependencies once and launch the notebook:

```sh
python -m pip install -r requirements.txt
python -m notebook project.ipynb
```

Run all cells. The notebook runs CPU inference on the two included held-out volumes with the included checkpoints. It does not train a model or use the network once dependencies are installed. The final notebook table reads the saved 39-volume results. It is not calculated from the two examples. See `data/README.md` for the sample data's provenance and license.

## Files

| Path | Contents |
| --- | --- |
| `README.md` | Demo instructions, file inventory, and full-run notes. |
| `.gitignore` | Excludes Python caches, environments, and large working copies. |
| `requirements.txt` | Python package requirements for the demo and source scripts. |
| `project.ipynb` | Executed notebook comparing both inputs on two held-out volumes. |
| `project.html` | Static notebook export with all displayed results and plots. |
| `demo_config.json` | Test canvas dimensions, case selection, model paths and checkpoint checksums. |
| `data/README.md` | Data provenance, preprocessing and license. |
| `data/hippocampus_090.npz` | Prepared test volume and mask illustrating a larger gain. |
| `data/hippocampus_091.npz` | Prepared test volume and mask illustrating a failure case. |
| `models/11_single.pt` | Seed 11 frozen single-slice checkpoint. |
| `models/11_context.pt` | Seed 11 frozen adjacent-slice checkpoint. |
| `models/22_single.pt` | Seed 22 frozen single-slice checkpoint. |
| `models/22_context.pt` | Seed 22 frozen adjacent-slice checkpoint. |
| `models/33_single.pt` | Seed 33 frozen single-slice checkpoint. |
| `models/33_context.pt` | Seed 33 frozen adjacent-slice checkpoint. |
| `results/protocol.json` | Training budget, random seeds, software versions and checkpoint rule. |
| `results/split-manifest.json` | Frozen split IDs, data inventory, and participant linkage caveat. |
| `results/paired_dice.csv` | All 117 paired seed/volume scores from the full run. |
| `results/summary.json` | Full run metrics, descriptive intervals and representative overlays. |
| `src/data_prep.py` | Audits NIfTI pairs, standardizes orientation and creates the frozen split. |
| `src/train.py` | U-Net, paired training, validation checkpoint choice, and test inference. |
| `src/evaluate.py` | Computes 3D Dice and builds comparison tables and overlays. |
| `src/plot_results.py` | Verifies frozen-run provenance and plots paired differences. |

## Reproduce the full experiment

Full reproduction is separate from the quick demo and retrains six models. Install the same dependencies and download the complete dataset before running the steps below. Use the [official Task04_Hippocampus archive](https://msd-for-monai.s3-us-west-2.amazonaws.com/Task04_Hippocampus.tar), MD5 `9d24dba78a72977dbd1d2e110310f31b`. Place the extracted directory under `work/data/`. From this project directory:

```sh
python src/data_prep.py --data-root work/data/Task04_Hippocampus --cache-dir work/cache --split-seed 2026
python src/train.py --cache-dir work/cache --out-dir work/paired --device auto
python src/evaluate.py --cache-dir work/cache --pred-dir work/paired/predictions --out-dir work/paired/evaluation --seeds 11 22 33
python src/plot_results.py --result-dir work/paired
```

The official archive contains 260 labeled volumes and 130 unlabeled challenge volumes. The run uses 182/39/39 labeled volumes for train/validation/internal test. No reliable subject identifiers were available, so the separation is verified at the volume level. The two displayed cases illustrate behavior and do not estimate the average effect. Use the full 39-volume results for that comparison. The commands write new checkpoints, predictions, evaluation files, and figures under `work/`. Published tables in `results/` are the saved outputs from the original run. Exact numerical matches across hardware and software versions are not guaranteed.
