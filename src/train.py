"""Run paired 2D U-Net experiments, then predict on the frozen held-out set."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("single", "context")
IGNORE = 255


class ConvBlock(nn.Sequential):
    def __init__(self, c_in, c_out):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(4, c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(4, c_out),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.enc0 = ConvBlock(3, width)
        self.enc1 = ConvBlock(width, 2 * width)
        self.middle = ConvBlock(2 * width, 4 * width)
        self.dec1 = ConvBlock(6 * width, 2 * width)
        self.dec0 = ConvBlock(3 * width, width)
        self.head = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        a = self.enc0(x)
        b = self.enc1(F.max_pool2d(a, 2))
        deep = self.middle(F.max_pool2d(b, 2))
        middle = self.dec1(torch.cat((F.interpolate(deep, scale_factor=2), b), 1))
        high = self.dec0(torch.cat((F.interpolate(middle, scale_factor=2), a), 1))
        return self.head(high)


class SliceSet:
    """Store coronal slices and neighbor indices without crossing volume bounds."""

    def __init__(self, cache, keys):
        cases = []
        for key in keys:
            with np.load(cache / "cases" / f"{key}.npz", allow_pickle=False) as case:
                image = np.asarray(case["image"], dtype=np.float32)
                mask = np.asarray(case["mask"], dtype=np.uint8)
            if image.ndim != 3 or image.shape != mask.shape or not np.isfinite(image).all():
                raise ValueError(f"Bad case arrays: {key}")
            if not np.all(mask <= 2):
                raise ValueError(f"Unexpected mask labels: {key}")
            cases.append((key, image, mask))
        count = sum(i.shape[0] for _, i, _ in cases)
        height = math.ceil(max(i.shape[1] for _, i, _ in cases) / 4) * 4
        width = math.ceil(max(i.shape[2] for _, i, _ in cases) / 4) * 4
        self.images = np.zeros((count, height, width), dtype=np.float32)
        self.masks = np.full((count, height, width), IGNORE, dtype=np.uint8)
        self.adjacent = np.empty((count, 3), dtype=np.int32)
        self.cases = []
        start = 0
        for key, image, mask in cases:
            n, h, w = image.shape
            end = start + n
            self.images[start:end, :h, :w] = image
            self.masks[start:end, :h, :w] = mask
            center = np.arange(start, end, dtype=np.int32)
            self.adjacent[start:end] = np.column_stack((
                np.maximum(center - 1, start), center, np.minimum(center + 1, end - 1)
            ))
            self.cases.append((key, start, end, h, w))
            start = end
        for _, start, end, _, _ in self.cases:
            idx = self.adjacent[start:end]
            if idx.min() < start or idx.max() >= end or idx[0, 0] != start or idx[-1, -1] != end - 1:
                raise RuntimeError("Neighbor indices violate volume or endpoint boundaries")
            if not np.array_equal(idx[:, 1], np.arange(start, end)):
                raise RuntimeError("Center-slice order changed")

    def __len__(self):
        return len(self.images)

    def batch(self, indexes, mode, device, targets):
        if mode == "single":
            pixels = np.repeat(self.images[indexes, None], 3, axis=1)
        elif mode == "context":
            pixels = self.images[self.adjacent[indexes]]
        else:
            raise ValueError(mode)
        x = torch.from_numpy(pixels).to(device=device, memory_format=torch.channels_last)
        if not targets:
            return x
        y = torch.from_numpy(self.masks[indexes]).to(device=device, dtype=torch.long)
        return x, y


def loss_fn(logits, target):
    ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
    p = logits.softmax(1)[:, 1:] * (target != IGNORE).unsqueeze(1)
    actual = torch.stack((target == 1, target == 2), dim=1).to(p.dtype)
    axes = (0, 2, 3)
    overlap = (p * actual).sum(axes)
    dice = ((2 * overlap + 1e-5) / (p.sum(axes) + actual.sum(axes) + 1e-5)).mean()
    return ce + 1 - dice


def init_model(seed, width, device):
    torch.manual_seed(seed)
    model = UNet(width)
    digest = hashlib.sha256()
    for p in model.state_dict().values():
        digest.update(p.detach().numpy().tobytes())
    return model.to(device=device, memory_format=torch.channels_last), digest.hexdigest()


def step(model, opt, data, indexes, mode, device):
    x, y = data.batch(indexes, mode, device, targets=True)
    opt.zero_grad(set_to_none=True)
    loss = loss_fn(model(x), y)
    loss.backward()
    opt.step()
    return loss.detach()


@torch.inference_mode()
def predict(model, data, mode, batch, device):
    model.eval()
    out = np.empty(data.masks.shape, dtype=np.uint8)
    for start in range(0, len(data), batch):
        end = min(len(data), start + batch)
        x = data.batch(np.arange(start, end), mode, device, targets=False)
        out[start:end] = model(x).argmax(dim=1).to(torch.uint8).cpu().numpy()
    return out


def validation_dice(preds, data):
    scores = []
    for _, start, end, h, w in data.cases:
        p, y = preds[start:end, :h, :w], data.masks[start:end, :h, :w]
        values = []
        for label in (1, 2):
            pp, yy = p == label, y == label
            denominator = pp.sum() + yy.sum()
            if denominator:
                values.append(float(2 * (pp & yy).sum() / denominator))
        if values:
            scores.append(sum(values) / len(values))
    if not scores:
        raise ValueError("Validation set has no evaluable foreground")
    return sum(scores) / len(scores)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def atomic_torch(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def benchmark(train, val, args, device):
    model, _ = init_model(args.seeds[0], args.width, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    rng = np.random.default_rng(2026)
    for i in range(4 + args.benchmark_steps):
        if i == 4:
            if device.type == "mps":
                torch.mps.synchronize()
            elif device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
        ix = rng.choice(len(train), size=min(args.batch_size, len(train)), replace=False)
        last = step(model, opt, train, ix, "context", device)
    loss = float(last.cpu())
    if not math.isfinite(loss):
        raise ValueError("Nonfinite training loss")
    seconds_per_batch = (time.perf_counter() - start) / args.benchmark_steps
    start = time.perf_counter()
    vd = validation_dice(predict(model, val, "context", args.batch_size, device), val)
    validation_seconds = time.perf_counter() - start
    epoch_seconds = seconds_per_batch * math.ceil(len(train) / args.batch_size) + validation_seconds
    print(f"BENCHMARK batch={seconds_per_batch:.3f}s validation={validation_seconds:.1f}s "
          f"epoch≈{epoch_seconds:.1f}s six_runs≈{epoch_seconds * args.epochs * len(args.seeds) * 2 / 60:.1f}min "
          f"(pilot val={vd:.4f}; excluded from results)", flush=True)


def train_one(train, val, seed, mode, args, device):
    model, initial = init_model(seed, args.width, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    dest = args.out_dir / "checkpoints" / str(seed) / mode
    dest.mkdir(parents=True, exist_ok=True)
    best_path, last_path = dest / "best.pt", dest / "last.pt"
    best, best_epoch, begin, history = -1.0, 0, 1, []
    if last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=True)
        if state["initial_sha256"] != initial:
            raise ValueError(f"Checkpoint initialization mismatch: {last_path}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        best, best_epoch, begin, history = state["best"], state["best_epoch"], state["epoch"] + 1, state["history"]
    for epoch in range(begin, args.epochs + 1):
        start = time.perf_counter()
        model.train()
        permutation = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(len(train))
        average = torch.zeros((), device=device)
        for offset in range(0, len(train), args.batch_size):
            ids = permutation[offset:offset+args.batch_size]
            average += len(ids) * step(model, opt, train, ids, mode, device)
        average = float(average.cpu()) / len(train)
        if not math.isfinite(average):
            raise ValueError(f"Nonfinite loss at seed={seed}, mode={mode}, epoch={epoch}")
        val_dice = validation_dice(predict(model, val, mode, args.batch_size, device), val)
        dt = time.perf_counter() - start
        history.append(dict(epoch=epoch, train_loss=average, val_macro_dice=val_dice, seconds=dt))
        if val_dice > best:
            best, best_epoch = val_dice, epoch
            atomic_torch(best_path, {"model": model.state_dict(), "epoch": epoch,
                                    "val_macro_dice": val_dice, "initial_sha256": initial})
        atomic_torch(last_path, {"model": model.state_dict(), "optimizer": opt.state_dict(),
                                "epoch": epoch, "initial_sha256": initial,
                                "best": best, "best_epoch": best_epoch, "history": history})
        atomic_json(dest / "history.json", history)
        print(f"seed={seed:2d} {mode:7s} epoch={epoch:02d}/{args.epochs} loss={average:.5f} "
              f"val={val_dice:.5f} best={best:.5f}@{best_epoch} {dt:.1f}s", flush=True)
    if not best_path.is_file() or len(history) != args.epochs:
        raise RuntimeError(f"Missing complete checkpoint or epoch history in {dest}")
    return {"seed": seed, "mode": mode, "initial_sha256": initial, "epoch": best_epoch,
            "validation_macro_dice": best, "checkpoint": str(best_path.relative_to(args.out_dir)),
            "checkpoint_sha256": sha256(best_path)}


def run(args):
    torch.set_num_threads(args.threads)
    device = (torch.device("cuda" if torch.cuda.is_available() else
                           "mps" if torch.backends.mps.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    manifest_path = args.cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    groups = manifest["splits"]
    ids = [key for name in ("train", "val", "test") for key in groups[name]]
    if len(ids) != len(set(ids)):
        raise ValueError("Case ID overlap across splits")
    if len(args.seeds) != len(set(args.seeds)):
        raise ValueError("Each paired seed must be unique")
    train = SliceSet(args.cache_dir, groups["train"])
    val = SliceSet(args.cache_dir, groups["val"])
    protocol = {
        "manifest_sha256": sha256(manifest_path), "trainer_sha256": sha256(Path(__file__)),
        "counts": {k: len(groups[k]) for k in ("train", "val", "test")},
        "train_slices": len(train), "validation_slices": len(val),
        "torch": str(torch.__version__), "numpy": str(np.__version__),
        "device": str(device), "threads": args.threads, "seeds": args.seeds,
        "architecture": f"2D U-Net widths {args.width}/{2*args.width}/{4*args.width}",
        "width": args.width, "epochs": args.epochs, "batch_size": args.batch_size,
        "optimizer": "AdamW", "learning_rate": args.learning_rate,
        "loss": "cross entropy plus foreground soft Dice; padding masked",
        "seed_pairing": "identical initialization hash and epoch permutations per arm",
        "selection": "highest validation volume-level foreground macro Dice; earliest tie",
        "inference": "argmax center-slice prediction; cropped and reconstructed before metrics",
    }
    print(f"device={device}, cases={protocol['counts']}, train_slices={len(train)}, "
          f"val_slices={len(val)}, padded_train={train.images.shape[1:]}", flush=True)
    if args.benchmark_steps:
        benchmark(train, val, args, device)
        return
    locked = args.out_dir / "protocol.json"
    if locked.exists() and json.loads(locked.read_text()) != protocol:
        raise ValueError("Protocol or data changed; use a new result directory")
    atomic_json(locked, protocol)
    choices = []
    for seed in args.seeds:
        pair = [train_one(train, val, seed, mode, args, device) for mode in MODES]
        if pair[0]["initial_sha256"] != pair[1]["initial_sha256"]:
            raise RuntimeError("Paired runs started from different weights")
        choices.extend(pair)
    freeze = args.out_dir / "frozen_evaluation.json"
    atomic_json(freeze, {"protocol_sha256": sha256(locked), "checkpoints": choices})
    print("FROZEN: all checkpoints selected without loading test arrays; predicting now.", flush=True)
    test = SliceSet(args.cache_dir, groups["test"])
    for choice in choices:
        seed, mode = choice["seed"], choice["mode"]
        path = args.out_dir / choice["checkpoint"]
        if sha256(path) != choice["checkpoint_sha256"]:
            raise RuntimeError("Selected checkpoint changed")
        model, _ = init_model(seed, args.width, device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True)["model"])
        prediction = predict(model, test, mode, args.batch_size, device)
        out = args.out_dir / "predictions" / str(seed) / mode
        out.mkdir(parents=True, exist_ok=True)
        for key, start, end, h, w in test.cases:
            np.savez_compressed(out / f"{key}.npz", pred=prediction[start:end, :h, :w])
        print(f"Test masks exported: seed={seed} mode={mode} volumes={len(test.cases)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/paired"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--learning-rate", type=float, default=0.001)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    ap.add_argument("--benchmark-steps", type=int, default=0)
    run(ap.parse_args())
