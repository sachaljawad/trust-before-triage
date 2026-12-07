"""Training. Run as a module so two GPUs (Kaggle T4 x2) can train in parallel:

    python -m ttt.train --backbone effb0 --seeds 42 123 2024
    CUDA_VISIBLE_DEVICES=1 python -m ttt.train --backbone convnext_t --seeds 123 2024
"""
import argparse
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from . import config as C
from .data import load_split
from .model import DRNet

train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(), transforms.Normalize(C.MEAN, C.STD),
])
eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(C.MEAN, C.STD)])


class DRDataset(Dataset):
    def __init__(self, df, cache_dir, tf):
        self.ids, self.y = df["id_code"].tolist(), df["diagnosis"].astype(int).tolist()
        self.cache_dir, self.tf = Path(cache_dir), tf

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(self.cache_dir / f"{self.ids[i]}.jpg").convert("RGB")
        return self.tf(img), self.y[i]


def make_loader(df, train=False, seed=0, bs=32, workers=2):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(DRDataset(df, C.locate("cache"), train_tf if train else eval_tf), batch_size=bs,
                      shuffle=train, drop_last=train, generator=g, num_workers=workers, pin_memory=True)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def class_weights(train_df):
    counts = np.bincount(train_df["diagnosis"], minlength=5)
    w = (counts.sum() / (5 * counts)) ** (0.5 if C.WEIGHTING == "sqrt" else 1.0)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def train_model(backbone, seed):
    """Fixed cosine schedule, last epoch kept (val is the calibration set, never used for selection).
    Saves resumable state every epoch."""
    cfg = C.BACKBONES[backbone]
    out_dir = C.paths()["ckpt"]
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / f"{backbone}_seed{seed}.pth"
    resume = out_dir / f"{backbone}_seed{seed}_resume.pth"
    if final.exists():
        print(f"[{backbone} {seed}] already trained", flush=True)
        return
    train_df, val_df = load_split("train"), load_split("val")
    set_seed(seed)
    dev = "cuda"
    model = DRNet(backbone).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.CrossEntropyLoss(weight=class_weights(train_df).to(dev), label_smoothing=C.LABEL_SMOOTHING)
    start = 0
    if resume.exists():
        s = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"]); scaler.load_state_dict(s["scaler"]); start = s["epoch"]
        print(f"[{backbone} {seed}] resuming at epoch {start}", flush=True)

    tl = make_loader(train_df, train=True, seed=seed, bs=cfg["bs"])
    vl = make_loader(val_df, bs=64)
    for ep in range(start, cfg["epochs"]):
        t0 = time.time()
        model.train()
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()
        model.eval()
        preds = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for x, _ in vl:
                preds.append(model(x.to(dev)).argmax(1).cpu())
        qwk = cohen_kappa_score(val_df["diagnosis"], torch.cat(preds), weights="quadratic")
        print(f"[{backbone} {seed}] ep {ep + 1:02d}/{cfg['epochs']} loss {loss.item():.3f} "
              f"val QWK {qwk:.4f} (monitor only) {time.time() - t0:.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep + 1}, resume)
    torch.save(model.state_dict(), final)
    resume.unlink()


def launch_parallel(jobs_per_gpu, log_dir=None):
    """jobs_per_gpu: {gpu_id: [(backbone, [seeds]), ...]}. Runs one process per GPU, waits for all."""
    log_dir = Path(log_dir or C.paths()["work"] / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    for gpu, jobs in jobs_per_gpu.items():
        cmd = " && ".join(f"{sys.executable} -m ttt.train --backbone {b} --seeds {' '.join(map(str, s))}"
                          for b, s in jobs)
        log = open(log_dir / f"gpu{gpu}.log", "a")
        procs.append(subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT,
                                      cwd=str(Path(__file__).resolve().parents[1]),
                                      env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": str(gpu)}))
    while any(p.poll() is None for p in procs):
        time.sleep(60)
        for f in sorted(log_dir.glob("gpu*.log")):
            lines = f.read_text().strip().splitlines()
            print(f.name, "|", lines[-1] if lines else "(starting)", flush=True)
    codes = [p.returncode for p in procs]
    if any(codes):
        raise RuntimeError(f"Training process failed: exit codes {codes}. See {log_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=list(C.BACKBONES))
    ap.add_argument("--seeds", type=int, nargs="+", default=C.SEEDS)
    a = ap.parse_args()
    for s in a.seeds:
        train_model(a.backbone, s)
