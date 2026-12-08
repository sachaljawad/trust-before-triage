"""End-to-end CPU test: fake datasets -> prepare_all -> fake features -> run_all (no torch, no network)."""
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _fundus(seed, size=(96, 128)):
    r = np.random.default_rng(seed)
    img = np.zeros((*size, 3), np.uint8)
    cv2.circle(img, (size[1] // 2, size[0] // 2), size[0] // 2 - 4, tuple(int(v) for v in r.integers(60, 200, 3)), -1)
    noise = r.integers(0, 40, img.shape).astype(np.uint8)
    return cv2.add(img, noise) * (img > 0)


def _make_fake_raw(raw, rng):
    # APTOS: 300 images + 10 exact copies (5 with a conflicting label)
    (raw / "aptos/train_images").mkdir(parents=True)
    rows = []
    for i in range(300):
        cv2.imwrite(str(raw / f"aptos/train_images/a{i:04d}.png"), _fundus(i))
        rows.append((f"a{i:04d}", int(rng.choice(5, p=[.45, .1, .27, .08, .1]))))
    for j in range(10):
        shutil.copy(raw / f"aptos/train_images/a{j:04d}.png", raw / f"aptos/train_images/d{j:04d}.png")
        rows.append((f"d{j:04d}", rows[j][1] if j < 5 else (rows[j][1] + 1) % 5))
    pd.DataFrame(rows, columns=["id_code", "diagnosis"]).to_csv(raw / "aptos/train.csv", index=False)
    # IDRiD: Training and Testing reuse file names; macOS junk CSVs present
    base = raw / "idrid/B. Disease Grading"
    for sw, n, sub, pre in [("Training", 413, "a. Training Set", "a"), ("Testing", 103, "b. Testing Set", "b")]:
        d = base / "1. Original Images" / sub
        d.mkdir(parents=True)
        names = [f"IDRiD_{k:03d}" for k in range(1, n + 1)]
        for k, nm in enumerate(names):
            cv2.imwrite(str(d / f"{nm}.jpg"), _fundus(1000 + k + (0 if sw == "Training" else 5000)))
        g = base / "2. Groundtruths"
        g.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"Image name": names, "Retinopathy grade": rng.integers(0, 5, n), "Risk of macular edema ": 0}).to_csv(
            g / f"{pre}. IDRiD_Disease Grading_{sw} Labels.csv", index=False)
        junk = raw / "idrid/__MACOSX/B. Disease Grading/2. Groundtruths"
        junk.mkdir(parents=True, exist_ok=True)
        (junk / f"._{pre}. IDRiD_Disease Grading_{sw} Labels.csv").write_bytes(b"\x00\x05junk")
    # Messidor-2: PNG + JPG, 4 ungradable rows
    md = raw / "messidor2/IMAGES"
    md.mkdir(parents=True)
    ids = []
    for k in range(1748):
        nm = f"2005_{k:05d}.png" if k < 1058 else f"IM{k:06d}.JPG"
        cv2.imwrite(str(md / nm), _fundus(9000 + k))
        ids.append(nm)
    (raw / "messidor2_labels").mkdir()
    pd.DataFrame({"image_id": ids, "adjudicated_dr_grade": rng.integers(0, 5, 1748), "adjudicated_dme": 0,
                  "adjudicated_gradable": [0 if k < 4 else 1 for k in range(1748)]}).to_csv(
        raw / "messidor2_labels/messidor_data.csv", index=False)


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("ttt_data")
    os.environ.update(TTT_ENV="local", TTT_ROOT=str(root))
    from ttt import config as C
    from ttt import data as D
    from ttt.analysis import conformal_all, figures, run_all
    from ttt.uncertainty import Bundle

    rng = np.random.default_rng(0)
    _make_fake_raw(root / "raw", rng)
    summary = D.prepare_all()

    def fake_bundle(shift):
        d, F = {}, 64
        for s in C.SEEDS:
            d[f"W_{s}"], d[f"b_{s}"] = rng.normal(size=(5, F)) * 0.3, np.zeros(5)
        for split in C.ALL_SPLITS:
            y = D.load_split(split)["diagnosis"].values
            d[f"y_{split}"] = y
            ext = split in C.EXTERNAL_SITES
            for s in C.SEEDS:
                W = d[f"W_{s}"]
                f = rng.normal(size=(len(y), F)) * (1 + (shift if ext else 0))
                f += 2.5 * W[y] / np.linalg.norm(W[y], axis=1, keepdims=True) * (0.6 if ext else 1)
                d[f"feats_{split}_{s}"] = f
        return Bundle(d)

    bundles = {"effb0": fake_bundle(0.3), "convnext_t": fake_bundle(0.1)}
    R = run_all(bundles, B=40, reps=4)
    figures(bundles, R)
    return dict(root=root, summary=summary, R=R, bundles=bundles, C=C, D=D, conformal=conformal_all(bundles))


def test_dedup_catches_planted_duplicates(pipeline):
    d = pipeline["summary"]["dedup"]
    assert d["n_conflicting_removed"] >= 10 and d["n_duplicates_removed"] >= 5


def test_external_sites_load_completely(pipeline):
    D = pipeline["D"]
    assert len(D.load_split("idrid")) == 516
    assert len(D.load_split("messidor2")) == 1744
    for s in ["train", "val", "test", "idrid", "messidor2"]:
        assert D.load_split(s)["id_code"].is_unique


def test_no_aptos_leakage_between_splits(pipeline):
    D = pipeline["D"]
    tr, va, te = (set(D.load_split(s)["id_code"]) for s in ["train", "val", "test"])
    assert not (tr & va) and not (tr & te) and not (va & te)


def test_results_written(pipeline):
    res = pipeline["root"] / "results"
    for f in ["report.md", "locked_and_decisions.json", "verdicts_external_aurc.csv",
              "recal_effb0_idrid.csv", "recal_convnext_t_messidor2.csv"]:
        assert (res / f).exists(), f
    assert (res / "figures" / "local_recalibration.png").exists()
    dec = json.load(open(res / "locked_and_decisions.json"))
    assert dec["deploy"]["method"] in pipeline["C"].METHODS
    assert dec["deploy"]["backbone"] in pipeline["C"].BACKBONES


def test_temperature_scaling_never_changes_predictions(pipeline):
    for b in pipeline["bundles"].values():
        res = b.methods("test")
        assert np.array_equal(res["Softmax"][0].argmax(1), res["Temp Scaling"][0].argmax(1))


def test_conformal_has_every_condition(pipeline):
    cf = pipeline["conformal"]
    assert set(cf["Split"]) == {"test", "idrid", "messidor2"} and len(cf) == 2 * 3 * 4


def test_runs_without_messidor(pipeline, tmp_path):
    """Messidor-2 is optional: drop it from the features and the whole analysis must still run."""
    from ttt.analysis import run_all
    from ttt.uncertainty import Bundle
    C = pipeline["C"]
    small = {bb: Bundle({k: v for k, v in b.d.items() if "messidor2" not in k}) for bb, b in pipeline["bundles"].items()}
    R = run_all(small, out_dir=tmp_path, B=20, reps=2)
    assert R["deploy"]["backbone"] in C.BACKBONES
    assert not any(k[1] == "messidor2" for k in R["recal"])
    assert (tmp_path / "report.md").exists()
