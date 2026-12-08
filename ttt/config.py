"""Single source of truth for every experimental constant.

Anything listed here is pre-registered: changing it after the first IDRiD or
Messidor-2 evaluation must be recorded in results/deviations.md.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- models
BACKBONES = {
    # name: timm id, optimiser settings. Both use a 256x256 input and an explicit dropout head.
    "effb0": dict(timm_name="efficientnet_b0", lr=3e-4, wd=1e-4, epochs=12, bs=32),
    "convnext_t": dict(timm_name="convnext_tiny.fb_in22k_ft_in1k", lr=1e-4, wd=0.05, epochs=12, bs=32),
}
SEEDS = [42, 123, 2024]          # seed 42 is the single-model baseline for Softmax / TS / MC-Dropout
IMG_SIZE = 256
P_DROP = 0.3
MC_PASSES = 30
WEIGHTING = "sqrt"               # "sqrt" or "balanced" inverse-frequency class weights
LABEL_SMOOTHING = 0.0            # 0.1 only as an optional extra run
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# ---------------------------------------------------------------- methods and sites
METHODS = ["Softmax", "Temp Scaling", "MC-Dropout", "Deep Ensemble"]
INTERNAL = ["val", "test"]                  # APTOS calibration and test splits
EXTERNAL_SITES = ["idrid", "messidor2"]     # never used for training or for locking anything
ALL_SPLITS = INTERNAL + EXTERNAL_SITES
GRADES = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 Proliferative"]

# ---------------------------------------------------------------- referral policy
TARGET_SENS = 0.95    # P(referable) threshold set for this sensitivity on the calibration split
EXTRA_DEFER = 0.10    # additionally refer this fraction of the most uncertain remaining cases
SENS_FLOOR = 0.90     # "acceptable" sensitivity used in the local-recalibration analysis

# ---------------------------------------------------------------- statistics
BOOT = 1000
N_LOCAL = [25, 50, 100, 200]
RECAL_REPS = 50
# Practical-equivalence margins (pre-registered). A difference whose paired 95% CI lies
# entirely inside [-margin, +margin] is reported as a TIE (equivalent), not as a loss or a win.
TIE_MARGIN = {"AURC": 0.010, "ECE": 0.020, "RefSensitivity": 0.030, "RefAUC": 0.020}
LOWER_IS_BETTER = {"AURC": True, "ECE": True, "RefSensitivity": False, "RefAUC": False}


# ---------------------------------------------------------------- paths
def env_name():
    if os.environ.get("TTT_ENV"):
        return os.environ["TTT_ENV"]
    if Path("/kaggle/input").exists():
        return "kaggle"
    if Path("/content").exists():
        return "colab"
    return "local"


def paths():
    """Where inputs live and where outputs go, per environment. Override any key with TTT_<KEY>."""
    env = env_name()
    if env == "kaggle":
        p = dict(inputs=Path("/kaggle/input"), work=Path("/kaggle/working"))
        p.update(cache=p["work"] / "cache", ckpt=p["work"] / "checkpoints", results=p["work"] / "results")
    elif env == "colab":
        drive = Path("/content/drive/MyDrive/trust_before_triage")
        local = Path("/content/local")
        p = dict(inputs=local / "raw", work=local, cache=local / "cache",
                 ckpt=drive / "checkpoints", results=drive / "results")
    else:
        root = Path(os.environ.get("TTT_ROOT", "./ttt_data"))
        p = dict(inputs=root / "raw", work=root, cache=root / "cache",
                 ckpt=root / "checkpoints", results=root / "results")
    for k in list(p):
        if os.environ.get(f"TTT_{k.upper()}"):
            p[k] = Path(os.environ[f"TTT_{k.upper()}"])
    p["env"] = env
    return p


def _candidates(subdir):
    p = paths()
    configured = {"cache": p["cache"], "checkpoints": p["ckpt"], "results": p["results"]}.get(subdir)
    c = ([configured] if configured else []) + [p["work"] / subdir]
    for depth in range(1, 5):   # Kaggle may mount outputs as /kaggle/input/<slug>/ or /kaggle/input/notebooks/<user>/<slug>/
        c += sorted(p["inputs"].glob("/".join(["*"] * depth + [subdir])))
    return c


def locate(subdir):
    """Find a folder produced by an earlier notebook. On Kaggle, earlier notebook outputs are
    mounted under /kaggle/input/<slug>/; on Colab they sit on Drive or local disk."""
    for c in _candidates(subdir):
        if c.exists() and any(c.iterdir()):
            return c
    raise FileNotFoundError(f"Could not find a non-empty '{subdir}' folder")


def locate_file(subdir, filename):
    """Return the first candidate '<subdir>/<filename>' that exists."""
    for c in _candidates(subdir):
        if (c / filename).exists():
            return c / filename
    raise FileNotFoundError(f"Could not find {subdir}/{filename}")
