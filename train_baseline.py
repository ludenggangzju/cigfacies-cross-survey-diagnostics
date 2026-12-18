# -*- coding: utf-8 -*-
"""
Standalone reproduction of cigFacies baseline training.

Based on Gao et al., 2025 (ESSD): .dat (int32, 128x128, 0/1 skeleton) ->
per-sample normalisation -> ResNet-50 -> 5-class seismic facies classification.
Does not depend on the official notebook (whose release omits model.py); uses a
torchvision ResNet-50 with a single-channel conv1.

Usage:
  python train_baseline.py --epochs 2 --subset-per-class 100   # smoke test
  python train_baseline.py --epochs 200                        # full reproduction
"""
import os
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision

# ---------------- Configuration ----------------
_HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = (os.environ.get("CIG_DATA_ROOT")
             or os.path.join(_HERE, "Input_Data", "benchmark_skeleton"))
CLASSES = ["parallel", "clinoform", "fill", "hummocky", "chaotic"]
CLASS_DIRS = {
    "parallel": "parallel_class",
    "clinoform": "clinoform_class",
    "fill": "fill_class",
    "hummocky": "hummocky_class",
    "chaotic": "chaotic_class",
}

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--subset-per-class", type=int, default=0,
                   help="Use only the first N samples per class (0 = all); for smoke testing")
    p.add_argument("--arch", type=str, default="resnet50", choices=["resnet18", "resnet50"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="./runs")
    p.add_argument("--valid-ratio", type=float, default=0.2)
    return p.parse_args()

# ---------------- Data ----------------
def load_sample(path):
    """Read a .dat file: int32 binary 128x128, transpose, {0,1} skeleton -> float32 per-sample normalisation."""
    s = np.fromfile(path, dtype=np.int32)
    if s.size != 128 * 128:
        raise ValueError(f"{path}: size={s.size}")
    s = s.reshape(128, 128).T.astype(np.float32)
    sd = s.std()
    if sd > 0:
        s = (s - s.mean()) / sd
    return s[np.newaxis, :, :]  # (1,128,128)

class CigFaciesDataset(Dataset):
    def __init__(self, items):
        self.items = items  # list of (path, label_idx)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        x = torch.from_numpy(load_sample(path))
        y = torch.zeros(5)
        y[label] = 1.0
        return x, y

def augment(x):
    """Random horizontal flip + random translation (training only; matches the flip/translation augmentation in the reference study)."""
    if random.random() < 0.5:
        x = torch.flip(x, dims=[2])
    if random.random() < 0.5:
        dx = random.randint(-8, 8)
        x = torch.roll(x, shifts=dx, dims=2)
    return x

def build_items(args):
    rng = random.Random(args.seed)
    train_items, valid_items = [], []
    for ci, cls in enumerate(CLASSES):
        d = os.path.join(DATA_ROOT, CLASS_DIRS[cls])
        files = sorted(glob_dat(d), key=lambda n: int(os.path.splitext(n)[0]))
        if args.subset_per_class > 0:
            files = files[:args.subset_per_class]
        rng.shuffle(files)
        n_valid = int(len(files) * args.valid_ratio)
        valid_items += [(os.path.join(d, f), ci) for f in files[:n_valid]]
        train_items += [(os.path.join(d, f), ci) for f in files[n_valid:]]
    rng.shuffle(train_items)
    return train_items, valid_items

def glob_dat(d):
    return [f for f in os.listdir(d) if f.endswith(".dat")]

# ---------------- Model ----------------
def build_model(arch):
    if arch == "resnet50":
        m = torchvision.models.resnet50(weights=None, num_classes=5)
    else:
        m = torchvision.models.resnet18(weights=None, num_classes=5)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    return m

# ---------------- Training ----------------
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device} torch={torch.__version__} arch={args.arch}")

    train_items, valid_items = build_items(args)
    print(f"[data] train={len(train_items)} valid={len(valid_items)} "
          f"(subset_per_class={args.subset_per_class or 'ALL'})")

    train_ds = CigFaciesDataset(train_items)
    valid_ds = CigFaciesDataset(valid_items)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, drop_last=False)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model(args.arch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    loss_fn = nn.CrossEntropyLoss()

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.txt")
    best_acc, history = 0.0, []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            xb = augment(xb).to(device)
            yb = yb.argmax(dim=1).to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(xb)
        tr_loss /= len(train_ds)

        model.eval()
        va_loss, correct = 0.0, 0
        with torch.no_grad():
            for xb, yb in valid_loader:
                xb, yb = xb.to(device), yb.argmax(dim=1).to(device)
                pred = model(xb)
                va_loss += loss_fn(pred, yb).item() * len(xb)
                correct += (pred.argmax(1) == yb).sum().item()
        va_loss /= len(valid_ds)
        va_acc = correct / len(valid_ds)
        scheduler.step(va_loss)
        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0
        history.append((epoch, tr_loss, va_loss, va_acc, lr_now, dt))
        line = (f"epoch {epoch:03d} | train_loss {tr_loss:.4f} | valid_loss {va_loss:.4f} "
                f"| valid_acc {va_acc*100:.2f}% | lr {lr_now:.2e} | {dt:.0f}s")
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(model.state_dict(), os.path.join(args.out, "best_model.pt"))

    # Per-class accuracy
    print(f"[done] best_valid_acc={best_acc*100:.2f}%, model saved to {args.out}/best_model.pt")
    model.load_state_dict(torch.load(os.path.join(args.out, "best_model.pt"), map_location=device))
    model.eval()
    per_class = {c: [0, 0] for c in CLASSES}
    with torch.no_grad():
        for path, label in valid_items:
            x = torch.from_numpy(load_sample(path))[None].to(device)
            p = model(x).argmax(1).item()
            per_class[CLASSES[label]][1] += 1
            if p == label:
                per_class[CLASSES[label]][0] += 1
    with open(os.path.join(args.out, "per_class_acc.txt"), "w", encoding="utf-8") as f:
        for c in CLASSES:
            hit, tot = per_class[c]
            pct = hit / tot * 100 if tot else 0
            s = f"{c}: {hit}/{tot} = {pct:.2f}%"
            print(s)
            f.write(s + "\n")

if __name__ == "__main__":
    main()
