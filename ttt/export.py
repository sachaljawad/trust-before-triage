"""Milestone M5: export the deployed configuration for the static web app (web/).

Writes into web/:
  models/<backbone>_seed<seed>_<hash>.onnx   image -> pooled features (one per seed needed)
  heads.json        per-seed linear head weights (the dropout head runs in JavaScript)
  config.json       method, temperature, uncertainty score, locked thresholds, file names
  samples/          3 IDRiD images (CC BY 4.0) for the parity check page
  samples/expected.json  per-seed probabilities computed in Python for those images
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from . import config as C

PAGES_MAX_BYTES = 25 * 1024 * 1024   # Cloudflare Pages per-file limit


def export_web(decision, locked, web_dir, features_npz, n_samples=3, opset=17):
    import torch
    from .data import load_idrid, preprocess_array, read_rgb
    from .model import load_model

    web_dir = Path(web_dir)
    (web_dir / "models").mkdir(parents=True, exist_ok=True)
    (web_dir / "samples").mkdir(parents=True, exist_ok=True)
    bb, method = decision["backbone"], decision["method"]
    seeds = C.SEEDS if method == "Deep Ensemble" else [C.SEEDS[0]]
    npz = np.load(features_npz)

    files, heads, too_big = {}, {}, []
    for s in seeds:
        m = load_model(bb, s, device="cpu")
        tmp = web_dir / "models" / f"tmp_{bb}_{s}.onnx"
        torch.onnx.export(m.backbone, torch.randn(1, 3, C.IMG_SIZE, C.IMG_SIZE), str(tmp),
                          input_names=["input"], output_names=["features"], opset_version=opset, dynamo=False,
                          dynamic_axes={"input": {0: "batch"}, "features": {0: "batch"}})
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()[:10]
        final = tmp.with_name(f"{bb}_seed{s}_{digest}.onnx")
        tmp.replace(final)
        if final.stat().st_size > PAGES_MAX_BYTES:
            too_big.append(final.name)
        files[str(s)] = final.name
        heads[str(s)] = {"W": npz[f"W_{s}"].round(7).tolist(), "b": npz[f"b_{s}"].round(7).tolist()}
        _check_onnx(m, final)

    t_ref, t_unc = locked["thr"][method]
    cfg = {
        "version": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:10],
        "backbone": bb, "method": method, "seeds": [str(s) for s in seeds],
        "model_files": files,
        "model_base_url": "models/" if not too_big else "REPLACE_WITH_HF_RESOLVE_URL/",
        "img_size": C.IMG_SIZE, "mean": C.MEAN, "std": C.STD,
        "temperature": locked["T"], "score": locked["chosen"][method],
        "t_ref": t_ref, "t_unc": t_unc if np.isfinite(t_unc) else 1e9,
        "mc_passes": C.MC_PASSES, "p_drop": C.P_DROP, "grades": C.GRADES,
    }
    json.dump(cfg, open(web_dir / "config.json", "w"), indent=2)
    json.dump(heads, open(web_dir / "heads.json", "w"))

    # parity samples: raw IDRiD files + Python reference probabilities (deterministic, per seed)
    idr = load_idrid().sample(n_samples, random_state=0)
    expected = {}
    for _, r in idr.iterrows():
        name = f"{r['id_code']}{Path(r['src']).suffix.lower()}"
        shutil.copy(r["src"], web_dir / "samples" / name)
        x = _to_tensor(preprocess_array(read_rgb(r["src"])))
        expected[name] = {}
        for s in seeds:
            m = load_model(bb, s, device="cpu")
            with torch.no_grad():
                expected[name][str(s)] = torch.softmax(m(x), 1)[0].numpy().round(6).tolist()
    json.dump({"note": "IDRiD images, CC BY 4.0 (Porwal et al. 2018). Probabilities from Python, deterministic head.",
               "expected": expected}, open(web_dir / "samples" / "expected.json", "w"), indent=2)
    if too_big:
        print(f"WARNING: {too_big} exceed 25 MiB. Upload them to a public Hugging Face model repo and set "
              f"model_base_url in config.json to https://huggingface.co/<user>/<repo>/resolve/main/")
    return cfg


def _to_tensor(rgb):
    import torch
    x = (rgb.astype(np.float32) / 255.0 - np.array(C.MEAN, np.float32)) / np.array(C.STD, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


def _check_onnx(model, onnx_path, tol=1e-3):
    import onnxruntime as ort
    import torch
    x = torch.randn(2, 3, C.IMG_SIZE, C.IMG_SIZE)
    with torch.no_grad():
        ref = model.backbone(x).numpy()
    got = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
    err = float(np.abs(ref - got).max())
    if err > tol:
        raise AssertionError(f"ONNX mismatch {err:.2e} for {onnx_path.name}")
    print(f"{onnx_path.name}: ONNX matches PyTorch (max |diff| {err:.1e}), "
          f"{onnx_path.stat().st_size / 2**20:.1f} MiB")
