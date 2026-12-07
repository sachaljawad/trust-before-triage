"""Day-1 unblocker for the web track: writes a placeholder model into web/ so the UI, preprocessing
and parity page can be built before training finishes. The predictions are meaningless.

    pip install torch timm onnx onnxruntime opencv-python-headless
    python tools/make_dummy_web_model.py path/to/any_fundus_1.jpg path/to/any_fundus_2.jpg
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttt import config as C                                  # noqa: E402
from ttt.data import preprocess_array, read_rgb              # noqa: E402
from ttt.model import DRNet                                  # noqa: E402

web = Path(__file__).resolve().parents[1] / "web"
(web / "models").mkdir(parents=True, exist_ok=True)
(web / "samples").mkdir(parents=True, exist_ok=True)
torch.manual_seed(0)
m = DRNet("effb0", pretrained=True).eval()
name = "dummy_effb0_seed42.onnx"
torch.onnx.export(m.backbone, torch.randn(1, 3, C.IMG_SIZE, C.IMG_SIZE), str(web / "models" / name),
                  input_names=["input"], output_names=["features"], opset_version=17, dynamo=False,
                  dynamic_axes={"input": {0: "batch"}, "features": {0: "batch"}})
W, b = m.head[1].weight.detach().numpy(), m.head[1].bias.detach().numpy()
json.dump({"42": {"W": W.round(7).tolist(), "b": b.round(7).tolist()}}, open(web / "heads.json", "w"))
json.dump({"version": "dummy", "backbone": "effb0", "method": "MC-Dropout", "seeds": ["42"],
           "model_files": {"42": name}, "model_base_url": "models/", "img_size": C.IMG_SIZE,
           "mean": C.MEAN, "std": C.STD, "temperature": 1.0, "score": "entropy", "t_ref": 0.5, "t_unc": 1.2,
           "mc_passes": C.MC_PASSES, "p_drop": C.P_DROP, "grades": C.GRADES}, open(web / "config.json", "w"), indent=2)

expected = {}
for src in sys.argv[1:]:
    dst = web / "samples" / Path(src).name
    shutil.copy(src, dst)
    rgb = preprocess_array(read_rgb(src))
    x = (rgb.astype(np.float32) / 255 - np.array(C.MEAN, np.float32)) / np.array(C.STD, np.float32)
    with torch.no_grad():
        expected[dst.name] = {"42": torch.softmax(m(torch.from_numpy(x.transpose(2, 0, 1))[None]), 1)[0].numpy().round(6).tolist()}
json.dump({"note": "DUMMY model for UI development", "expected": expected}, open(web / "samples" / "expected.json", "w"), indent=2)
print("Dummy web model written. Serve with:  python -m http.server -d web 8000")
