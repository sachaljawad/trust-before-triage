"""Builds a larger, decision-level parity set for web/parity.html, using the exported ONNX model.
No GPU, no Kaggle. Run from the repo root after prepare_deploy.py:

    pip install onnxruntime opencv-python-headless pandas datasets
    python tools/make_parity_samples.py --n 20

For each sampled IDRiD image (CC BY 4.0) it stores, per seed:
  * the Python reference probabilities (raw file -> preprocess -> ONNX -> head)
  * the same after a JPEG quality-95 round trip of the preprocessed image (training saw images
    this way), i.e. how much Python itself moves on harmless re-encoding: the noise scale.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TTT_ENV", "local")
os.environ.setdefault("TTT_ROOT", str(ROOT / "ttt_data"))
from ttt import config as C                                   # noqa: E402
from ttt.data import load_idrid, preprocess_array, read_rgb   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

import onnxruntime as ort   # noqa: E402

web = ROOT / "web"
cfg = json.loads((web / "config.json").read_text())
heads = json.loads((web / "heads.json").read_text())
sessions = {}
for s, name in cfg["model_files"].items():
    for cand in [web / "models" / name, ROOT / "hf_upload" / name]:
        if cand.exists():
            sessions[s] = ort.InferenceSession(str(cand), providers=["CPUExecutionProvider"])
            break
    else:
        sys.exit(f"Model {name} not found in web/models or hf_upload")


def probs(rgb):
    x = (rgb.astype(np.float32) / 255 - np.array(C.MEAN, np.float32)) / np.array(C.STD, np.float32)
    x = x.transpose(2, 0, 1)[None]
    out = {}
    for s, sess in sessions.items():
        f = sess.run(None, {"input": x})[0][0]
        z = np.array(heads[s]["W"]) @ f + np.array(heads[s]["b"])
        e = np.exp(z - z.max())
        out[s] = (e / e.sum()).round(6).tolist()
    return out


def jpeg_roundtrip(rgb):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


df = load_idrid().sample(a.n, random_state=a.seed)
samples = web / "samples"
for old in samples.glob("*"):
    if old.name != "expected.json":
        old.unlink()
expected, roundtrip, grades = {}, {}, {}
for i, (_, r) in enumerate(df.iterrows(), 1):
    name = f"{r['id_code']}{Path(r['src']).suffix.lower()}"
    shutil.copy(r["src"], samples / name)
    rgb = preprocess_array(read_rgb(r["src"]))
    expected[name] = probs(rgb)
    grades[name] = int(r["diagnosis"])       # specialist (ground-truth) grade
    rt = probs(jpeg_roundtrip(rgb))
    roundtrip[name] = {s: float(np.abs(np.array(expected[name][s]) - np.array(rt[s])).max()) for s in rt}
    print(f"{i:2d}/{a.n} {name}  python jpeg-roundtrip max|dp| = {max(roundtrip[name].values()):.4f}")

json.dump({"note": "IDRiD images, CC BY 4.0 (Porwal et al. 2018). Python reference via the exported ONNX model.",
           "expected": expected, "python_jpeg_roundtrip_max_dp": roundtrip, "specialist_grade": grades},
          open(samples / "expected.json", "w"), indent=2)
print(f"\nWrote {a.n} parity samples to web/samples. Python's own re-encoding noise: "
      f"median {np.median([max(v.values()) for v in roundtrip.values()]):.4f}, "
      f"max {max(max(v.values()) for v in roundtrip.values()):.4f}")
