"""Writes tests/js_fixture.json: random heads/features plus NumPy reference probabilities."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ttt.uncertainty import from_samples, softmax  # noqa: E402

rng = np.random.default_rng(3)
F = 32
heads = {s: {"W": rng.normal(size=(5, F)).round(5).tolist(), "b": rng.normal(size=5).round(5).tolist()} for s in ["42", "123", "2024"]}
feats = {s: rng.normal(size=F).round(5).tolist() for s in heads}
cfg = {"img_size": 1, "temperature": 1.7, "score": "entropy", "t_ref": 0.5, "t_unc": 0.9, "mc_passes": 30, "p_drop": 0.3}
lg = lambda s: np.array(heads[s]["W"]) @ np.array(feats[s]) + np.array(heads[s]["b"])  # noqa: E731
expected = {"Softmax": softmax(lg("42")).tolist(), "Temp Scaling": softmax(lg("42"), 1.7).tolist(),
            "Deep Ensemble": from_samples(np.stack([softmax(lg(s)[None]) for s in heads]))[0][0].tolist()}
json.dump({"cfg": cfg, "heads": heads, "feats": feats, "expected": expected},
          open(Path(__file__).with_name("js_fixture.json"), "w"))
print("wrote tests/js_fixture.json")
