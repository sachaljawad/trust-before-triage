"""Regenerates notebooks/*.ipynb from the cell lists below (keeps notebooks thin and reviewable)."""
import json
from pathlib import Path

SETUP = '''# Setup: clone the code (no data or weights live in the repo) and make it importable
REPO = "https://github.com/sachaljawad/trust-before-triage.git"   # <- edit once
import os, sys, subprocess
if not os.path.exists("trust-before-triage"):
    subprocess.run(["git", "clone", "--depth", "1", REPO], check=True)
sys.path.insert(0, os.path.abspath("trust-before-triage"))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm>=1.0", "scikit-learn", "scipy", "datasets"], check=True)
from ttt import config as C
print(C.paths())'''

COLAB_DRIVE = '''# Colab only: persist checkpoints and results on Drive (Kaggle saves /kaggle/working automatically on commit)
if C.env_name() == "colab":
    from google.colab import drive
    drive.mount("/content/drive")
    from ttt.data import restore_cache
    try:
        print(restore_cache())
    except FileNotFoundError:
        print("No cache backup yet (expected before 01_prepare has run)")'''

NB = {
    "01_prepare.ipynb": [
        "md:# 01 Prepare data (M1)\nKaggle: attach APTOS 2019 + messidor2-dr-grades (+ your private IDRiD/Messidor-2 datasets if you have them). If no IDRiD dataset is attached, the code downloads the Hugging Face mirror automatically (Internet must be On). Accelerator = None, then **Save Version -> Save & Run All**.\nColab: run the optional download cell first.",
        SETUP, COLAB_DRIVE,
        '''# Colab only: download APTOS with the Kaggle API, and unzip IDRiD / Messidor-2 zips you placed on Drive
if C.env_name() == "colab":
    raw = C.paths()["inputs"]; raw.mkdir(parents=True, exist_ok=True)
    !mkdir -p ~/.kaggle && cp /content/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
    !kaggle competitions download -c aptos2019-blindness-detection -p {raw}
    !unzip -q -o {raw}/aptos2019-blindness-detection.zip "train.csv" "train_images/*" -d {raw}/aptos && rm {raw}/aptos2019-blindness-detection.zip
    !kaggle datasets download -d google-brain/messidor2-dr-grades -p {raw}/messidor2_labels --unzip
    !unzip -q -o "/content/drive/MyDrive/trust_before_triage/B. Disease Grading.zip" -d {raw}/idrid
    !for z in /content/drive/MyDrive/trust_before_triage/messidor2/*.zip; do unzip -q -o "$z" -d {raw}/messidor2; done''',
        '''from ttt.data import prepare_all
SKIP_MESSIDOR = True   # set False once the Messidor-2 images are attached
summary = prepare_all(skip_messidor=SKIP_MESSIDOR)   # caches APTOS + IDRiD + Messidor-2, de-duplicates, splits
import json; print(json.dumps(summary, indent=1))''',
        "md:**Gate G1:** IDRiD n = 516, Messidor-2 n ~ 1744, APTOS de-duplication report printed. Open 3-4 cached images from each site and check they look like fundus photos.",
    ],
    "02_train.ipynb": [
        "md:# 02 Train (M2)\nKaggle: add the output of `01_prepare` as an input, Accelerator = **GPU T4 x2**, Internet = On, **Save & Run All**. Colab: one GPU, run the jobs sequentially (second cell).",
        SETUP, COLAB_DRIVE,
        '''# Two GPUs: ~balanced split of the 6 models. One GPU: put everything on gpu 0.
import torch
from ttt.train import launch_parallel
if torch.cuda.device_count() >= 2:
    jobs = {0: [("effb0", [42, 123, 2024]), ("convnext_t", [42])],
            1: [("convnext_t", [123, 2024])]}
else:
    jobs = {0: [("effb0", [42, 123, 2024]), ("convnext_t", [42, 123, 2024])]}
launch_parallel(jobs)''',
        '''!ls -la {C.paths()["ckpt"]}''',
        "md:**Gate G2:** 6 checkpoints exist; val QWK (monitor) for every model >= 0.80 at the last epoch. If a ConvNeXt seed is far below the others, check the log before continuing.",
    ],
    "03_evaluate.ipynb": [
        "md:# 03 Evaluate (M3 + M4)\nKaggle: inputs = outputs of `01_prepare` and `02_train`, GPU T4 (one is enough). Run cells in order. **Do not edit config.py after the pre-registration cell.**",
        SETUP, COLAB_DRIVE,
        '''# Pre-registration: freeze the config before any external number is computed
import json, hashlib, inspect, datetime
src = inspect.getsource(C)
prereg = {"timestamp": datetime.datetime.utcnow().isoformat() + "Z",
          "config_sha256": hashlib.sha256(src.encode()).hexdigest(),
          "primary_endpoints": ["external AURC vs softmax (verdict rule)", "external RefSensitivity at locked thresholds",
                                "local labels needed to reach SENS_FLOOR"],
          "tie_margins": C.TIE_MARGIN, "headline_rule": "see ttt.analysis.headline", "deploy_rule": "see ttt.analysis.deploy_choice"}
out = C.paths()["results"]; out.mkdir(parents=True, exist_ok=True)
(out / "config_frozen.py").write_text(src)
json.dump(prereg, open(out / "preregistration.json", "w"), indent=2); prereg''',
        '''# GPU step: features for every model x split (~10 min for both backbones)
from ttt.uncertainty import extract_all
paths = {bb: extract_all(bb) for bb in C.BACKBONES}''',
        '''# CPU step: everything else
from ttt.uncertainty import Bundle
from ttt.analysis import run_all, figures, conformal_all
bundles = {bb: Bundle(p) for bb, p in paths.items()}
R = run_all(bundles)
figures(bundles, R)
conformal_all(bundles).to_csv(C.paths()["results"] / "conformal.csv", index=False)
print(R["headline"]); print(R["deploy"])''',
        '''from IPython.display import Markdown
Markdown((C.paths()["results"] / "report.md").read_text())''',
        "md:**Gate G3:** report.md exists with a headline and a deployment choice. Whatever the headline says (including a tie), it is the result. Record any deviation from the plan in results/deviations.md.",
    ],
    "04_export.ipynb": [
        "md:# 04 Export for the web app (M5)\nInputs: outputs of `01`, `02`, `03`. CPU is fine. Download `web_export.zip` at the end and unzip it over `web/` in the repo.",
        SETUP, COLAB_DRIVE,
        '''import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)''',
        '''import json
from ttt.export import export_web
dec = json.load(open(C.locate_file("results", "locked_and_decisions.json")))
bb = dec["deploy"]["backbone"]
cfg = export_web(dec["deploy"], dec["locked"][bb], C.paths()["work"] / "web_export",
                 C.locate_file("results", f"features_{bb}.npz"))
cfg''',
        '''import shutil
shutil.make_archive(str(C.paths()["work"] / "web_export"), "zip", C.paths()["work"] / "web_export")
print("Download web_export.zip from the notebook output")''',
    ],
}


def cell(src):
    if src.startswith("md:"):
        return {"cell_type": "markdown", "metadata": {}, "source": src[3:]}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "notebooks"
    out.mkdir(exist_ok=True)
    for name, cells in NB.items():
        nb = {"cells": [cell(c) for c in cells], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
              "language": "python"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        (out / name).write_text(json.dumps(nb, indent=1))
        print("wrote", out / name)
