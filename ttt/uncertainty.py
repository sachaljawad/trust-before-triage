"""Turn trained checkpoints into the four uncertainty methods.

GPU work happens once, in extract_all(): each model's pooled features and head weights are
saved to results/features_<backbone>.npz. Everything after that is NumPy only, so the
analysis is cheap, reproducible and runs on a CPU.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from . import config as C


# ---------------------------------------------------------------- GPU step
def available_splits(splits=C.ALL_SPLITS):
    """Splits whose CSV exists (Messidor-2 is optional until its images arrive)."""
    found = []
    for s in splits:
        try:
            C.locate_file("results", f"split_{s}.csv")
            found.append(s)
        except FileNotFoundError:
            print(f"split '{s}' not available, skipping")
    return found


def extract_all(backbone, splits=None, device="cuda"):
    import torch
    from .data import load_split
    from .model import load_model
    from .train import make_loader
    splits = splits or available_splits()

    out = {}
    for s in C.SEEDS:
        m = load_model(backbone, s, device)
        out[f"W_{s}"] = m.head[1].weight.detach().cpu().numpy()
        out[f"b_{s}"] = m.head[1].bias.detach().cpu().numpy()
        for split in splits:
            df = load_split(split)
            feats = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for x, _ in make_loader(df, bs=64):
                    feats.append(m.backbone(x.to(device)).float().cpu())
            out[f"feats_{split}_{s}"] = torch.cat(feats).numpy()
            out[f"y_{split}"] = df["diagnosis"].values
        del m
        torch.cuda.empty_cache()
    path = C.paths()["results"] / f"features_{backbone}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return path


# ---------------------------------------------------------------- NumPy from here on
def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def entropy(p):
    return -(p * np.log(p + 1e-12)).sum(-1)


def from_probs(p):
    return p, {"maxprob": 1 - p.max(-1), "entropy": entropy(p)}


def from_samples(samples):  # [S, N, 5]
    mean = samples.mean(0)
    total = entropy(mean)
    return mean, {"maxprob": 1 - mean.max(-1), "entropy": total, "mi": total - entropy(samples).mean(0)}


def fit_temperature(logits, y):
    """Minimise NLL over log T on the calibration split."""
    def nll(logt):
        p = softmax(logits, np.exp(logt))
        return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def mc_dropout(feats, W, b, T=C.MC_PASSES, p=C.P_DROP, seed=0):
    """Exact MC-Dropout for a dropout-then-linear head: sample masks on the pooled features."""
    rng = np.random.default_rng(seed)
    out = np.empty((T, len(feats), W.shape[0]), dtype=np.float64)
    for t in range(T):
        mask = (rng.random(feats.shape) >= p) / (1 - p)
        out[t] = softmax((feats * mask) @ W.T + b)
    return out


class Bundle:
    """Holds one backbone's features and computes every method for every split."""

    def __init__(self, npz_path_or_dict):
        src = npz_path_or_dict
        self.d = dict(src) if isinstance(src, dict) else dict(np.load(src))
        self.splits = sorted({k.split("_", 1)[1] for k in self.d if k.startswith("y_")})
        self.T = fit_temperature(self.logits("val", C.SEEDS[0]), self.y("val"))

    def y(self, split):
        return self.d[f"y_{split}"]

    def logits(self, split, seed):
        return self.d[f"feats_{split}_{seed}"] @ self.d[f"W_{seed}"].T + self.d[f"b_{seed}"]

    def methods(self, split, T_override=None):
        s0 = C.SEEDS[0]
        lg = self.logits(split, s0)
        T = self.T if T_override is None else T_override
        return {
            "Softmax": from_probs(softmax(lg)),
            "Temp Scaling": from_probs(softmax(lg, T)),
            "MC-Dropout": from_samples(mc_dropout(self.d[f"feats_{split}_{s0}"], self.d[f"W_{s0}"], self.d[f"b_{s0}"])),
            "Deep Ensemble": from_samples(np.stack([softmax(self.logits(split, s)) for s in C.SEEDS])),
        }
