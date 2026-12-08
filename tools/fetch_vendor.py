"""Cross-platform (Windows/macOS/Linux) version of fetch_vendor.sh. Needs only Python.

    python tools/fetch_vendor.py

Downloads pinned onnxruntime-web and opencv.js into web/vendor/ and checks the 25 MiB
Cloudflare Pages per-file limit.
"""
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

ORT_VERSION = "1.23.2"
OPENCV_VERSION = "4.10.0"
ORT_FILES = ["ort.wasm.min.js", "ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]
LIMIT = 25 * 1024 * 1024

vendor = Path(__file__).resolve().parents[1] / "web" / "vendor"
vendor.mkdir(parents=True, exist_ok=True)


def get(url):
    print("downloading", url)
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


tgz = get(f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz")
with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as tf:
    for name in ORT_FILES:
        member = tf.getmember(f"package/dist/{name}")
        (vendor / name).write_bytes(tf.extractfile(member).read())
(vendor / "opencv.js").write_bytes(get(f"https://docs.opencv.org/{OPENCV_VERSION}/opencv.js"))

ok = True
for f in sorted(vendor.iterdir()):
    size = f.stat().st_size
    flag = "TOO LARGE for Cloudflare Pages" if size > LIMIT else "ok"
    ok &= size <= LIMIT
    print(f"{f.name:32s} {size / 2**20:6.1f} MiB  {flag}")
sys.exit(0 if ok else 1)
