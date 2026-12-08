"""Get web/ ready for Cloudflare Pages after unzipping web_export.zip into it.

    python tools/prepare_deploy.py --hf-user YOUR_HF_USERNAME --hf-repo trust-before-triage-model

* Moves any model file over 25 MiB from web/models/ to hf_upload/ (upload those to the
  Hugging Face model repo) and points config.json at the repo's resolve URL.
* Checks that every file left in web/ is under Cloudflare's 25 MiB limit and that the
  app's required files are present.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

LIMIT = 25 * 1024 * 1024
ROOT = Path(__file__).resolve().parents[1]
WEB, OUT = ROOT / "web", ROOT / "hf_upload"
REQUIRED = ["index.html", "app.js", "core.js", "parity.html", "style.css", "config.json", "heads.json",
            "vendor/ort.wasm.min.js", "vendor/ort-wasm-simd-threaded.wasm", "vendor/ort-wasm-simd-threaded.mjs",
            "vendor/opencv.js", "samples/expected.json"]

ap = argparse.ArgumentParser()
ap.add_argument("--hf-user", required=True)
ap.add_argument("--hf-repo", default="trust-before-triage-model")
a = ap.parse_args()

cfg_path = WEB / "config.json"
cfg = json.loads(cfg_path.read_text())
moved = []
for name in cfg["model_files"].values():
    f = WEB / "models" / name
    if f.exists() and f.stat().st_size > LIMIT:
        OUT.mkdir(exist_ok=True)
        shutil.move(str(f), OUT / name)
        moved.append(name)
if moved or not cfg["model_base_url"].startswith(("models/", "http")):
    cfg["model_base_url"] = f"https://huggingface.co/{a.hf_user}/{a.hf_repo}/resolve/main/"
    cfg_path.write_text(json.dumps(cfg, indent=2))

problems = [f"missing: web/{r}" for r in REQUIRED if not (WEB / r).exists()]
problems += [f"too large for Cloudflare: {p.relative_to(ROOT)} ({p.stat().st_size / 2**20:.0f} MiB)"
             for p in WEB.rglob("*") if p.is_file() and p.stat().st_size > LIMIT]
print("model_base_url:", cfg["model_base_url"])
if moved:
    print("Upload these files to https://huggingface.co/%s/%s (Files -> Add file -> Upload files):" % (a.hf_user, a.hf_repo))
    for m in moved:
        print("   hf_upload/" + m)
print("\n".join(problems) if problems else "web/ is ready for Cloudflare Pages")
sys.exit(1 if problems else 0)
