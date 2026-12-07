#!/usr/bin/env bash
# Downloads pinned browser runtimes into web/vendor/ (self-hosted: no CDN dependency at run time).
# Run from the repo root on your laptop:  bash tools/fetch_vendor.sh
set -euo pipefail
ORT_VERSION="${ORT_VERSION:-1.23.2}"
OPENCV_VERSION="${OPENCV_VERSION:-4.10.0}"
VENDOR="$(pwd)/web/vendor"
mkdir -p "$VENDOR"
TMP="$(mktemp -d)"
( cd "$TMP" && npm pack "onnxruntime-web@${ORT_VERSION}" >/dev/null && tar xzf onnxruntime-web-*.tgz )
cp "$TMP/package/dist/ort.wasm.min.js" "$VENDOR/"
cp "$TMP"/package/dist/ort-wasm-simd-threaded.wasm "$TMP"/package/dist/ort-wasm-simd-threaded.mjs "$VENDOR/"
curl -fsSL -o "$VENDOR/opencv.js" "https://docs.opencv.org/${OPENCV_VERSION}/opencv.js"
rm -rf "$TMP"
echo "Vendored onnxruntime-web ${ORT_VERSION} and opencv.js ${OPENCV_VERSION}:"
ls -lh "$VENDOR"
# Cloudflare Pages rejects any single file over 25 MiB
find "$VENDOR" -type f -size +25M -exec echo "TOO LARGE for Cloudflare Pages: {}" \; -exec false {} +
