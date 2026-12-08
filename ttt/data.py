"""Dataset discovery, preprocessing, caching, de-duplication and splitting.

Every dataset ends up as a DataFrame with columns: id_code (unique across datasets),
diagnosis (0-4 ICDR grade), src (path to the raw image). Preprocessed 256x256 JPEGs are
cached as <cache>/<id_code>.jpg, so one cache folder serves every split and site.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config as C

# We parallelise with our own threads; OpenCV's internal thread pool inside those threads can
# deadlock on some platforms, so keep OpenCV single-threaded.
cv2.setNumThreads(0)

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# ---------------------------------------------------------------- preprocessing (mirrored in web/app.js)
def crop_black_borders(img, tol=7):
    """Crop to the bounding box of pixels brighter than `tol` (same rule as the web app)."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    rows = np.where((gray > tol).any(1))[0]
    cols = np.where((gray > tol).any(0))[0]
    if rows.size == 0 or cols.size == 0:
        return img
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def preprocess_array(rgb, size=C.IMG_SIZE):
    img = crop_black_borders(rgb)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2LAB))
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Unreadable image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def cache_df(df, cache_dir, workers=4):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    def one(args):
        src, id_code = args
        out = cache_dir / f"{id_code}.jpg"
        if not out.exists():
            rgb = preprocess_array(read_rgb(src))
            cv2.imwrite(str(out), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])

    todo = [(s, i) for s, i in zip(df["src"], df["id_code"]) if not (cache_dir / f"{i}.jpg").exists()]
    log(f"caching {len(todo)} of {len(df)} images ({len(df) - len(todo)} already cached)")
    t0, step = time.time(), max(1, len(todo) // 10)
    with ThreadPoolExecutor(workers) as ex:   # OpenCV releases the GIL
        for k, _ in enumerate(ex.map(one, todo), 1):
            if k % step == 0 or k == len(todo):
                rate = k / max(time.time() - t0, 1e-6)
                log(f"  {k}/{len(todo)} cached, {rate:.1f} img/s, ~{(len(todo) - k) / rate / 60:.1f} min left")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- discovery helpers
def _real(paths_iter):
    """Drop macOS zip junk (__MACOSX folders, ._ resource forks)."""
    return [p for p in paths_iter if p.is_file() and "__MACOSX" not in p.parts and not p.name.startswith("._")]


def _shallow_glob(root, name, depth=4):
    hits = []
    for d in range(depth + 1):
        hits += list(Path(root).glob("/".join(["*"] * d + [name])))
    return _real(hits)


# ---------------------------------------------------------------- APTOS 2019 (training source)
def load_aptos(root=None):
    root = Path(root or C.paths()["inputs"])
    csvs = [p for p in _shallow_glob(root, "train.csv") if (p.parent / "train_images").is_dir()]
    if len(csvs) != 1:
        raise FileNotFoundError(f"Expected one APTOS train.csv next to train_images/, found {csvs}")
    df = pd.read_csv(csvs[0])
    img_dir = csvs[0].parent / "train_images"
    return pd.DataFrame({
        "id_code": "aptos_" + df["id_code"].astype(str),
        "diagnosis": df["diagnosis"].astype(int),
        "src": [img_dir / f"{i}.png" for i in df["id_code"]],
    })


# ---------------------------------------------------------------- IDRiD (external site 1)
IDRID_HF_REPO = "amin-nejad/idrid-disease-grading"   # CC BY 4.0 mirror; label index = ICDR grade


def load_idrid(root=None, allow_hf=True):
    """Official IEEE DataPort release if present under `root`; otherwise the Hugging Face mirror."""
    try:
        return load_idrid_official(root)
    except FileNotFoundError:
        if not allow_hf:
            raise
        print("Official IDRiD files not found; using the Hugging Face mirror", IDRID_HF_REPO)
        return load_idrid_hf()


def load_idrid_official(root=None):
    root = Path(root or C.paths()["inputs"])
    csvs = _real(root.rglob("*Disease Grading*Labels.csv"))
    imgs = [p for p in _real(root.rglob("IDRiD_*")) if p.suffix.lower() in IMG_EXT]
    parts = []
    for split_word in ["Training", "Testing"]:
        cs = [c for c in csvs if split_word in c.name]
        if len(cs) != 1:
            raise FileNotFoundError(f"Expected one IDRiD {split_word} label CSV, found {cs}")
        df = pd.read_csv(cs[0])
        df.columns = [c.strip() for c in df.columns]
        df = df[["Image name", "Retinopathy grade"]].dropna()
        by_stem = {p.stem: p for p in imgs if split_word in str(p.parent)}
        parts.append(pd.DataFrame({
            "id_code": f"idrid_{split_word.lower()}_" + df["Image name"].astype(str),
            "diagnosis": df["Retinopathy grade"].astype(int).values,
            "src": df["Image name"].astype(str).map(by_stem).values,
        }))
    return _check_idrid(pd.concat(parts, ignore_index=True))


def load_idrid_hf(out_dir=None):
    """Downloads the mirror once (needs Internet) and writes the original image bytes to disk."""
    from datasets import Image as HFImage
    from datasets import load_dataset
    out_dir = Path(out_dir or C.paths()["work"] / "raw_idrid_hf")
    ds = load_dataset(IDRID_HF_REPO)
    records = []
    for split in ["train", "test"]:
        for i, r in enumerate(ds[split].cast_column("image", HFImage(decode=False))):
            records.append((split, i, r["image"]["bytes"], r["image"].get("path"), int(r["label"])))
    return idrid_from_records(records, out_dir)


def idrid_from_records(records, out_dir):
    """records: (split, index, image_bytes, original_path_or_None, grade). Writes files, returns the standard frame."""
    out_dir = Path(out_dir)
    rows = []
    for split, i, data, orig, grade in records:
        ext = Path(orig).suffix.lower() if orig and Path(orig).suffix else ".jpg"
        dst = out_dir / split / f"{i:03d}{ext}"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
        rows.append({"id_code": f"idrid_{'training' if split == 'train' else 'testing'}_{i:03d}",
                     "diagnosis": grade, "src": dst})
    return _check_idrid(pd.DataFrame(rows))


def _check_idrid(out):
    missing = out["src"].isna().sum()
    if missing or len(out) != 516 or not out["id_code"].is_unique or not out["diagnosis"].between(0, 4).all():
        raise ValueError(f"IDRiD check failed: n={len(out)}, missing images={missing}")
    return out


# ---------------------------------------------------------------- Messidor-2 (external site 2)
def load_messidor2(root=None):
    """Images: ADCIS release (licence forbids redistribution; keep any Kaggle copy PRIVATE).
    Labels: adjudicated grades of Krause et al. 2018 (Kaggle dataset google-brain/messidor2-dr-grades)."""
    root = Path(root or C.paths()["inputs"])
    label_csv = None
    for c in _real(root.rglob("*.csv")):
        try:
            cols = [x.strip().lower() for x in pd.read_csv(c, nrows=1).columns]
        except Exception:
            continue
        if any("dr_grade" in x for x in cols) and any("gradable" in x for x in cols):
            label_csv = c
            break
    if label_csv is None:
        raise FileNotFoundError("Messidor-2 grades CSV (adjudicated_dr_grade, adjudicated_gradable) not found")
    df = pd.read_csv(label_csv)
    df.columns = [x.strip().lower() for x in df.columns]
    id_col = "image_id" if "image_id" in df.columns else df.columns[0]
    grade_col = next(x for x in df.columns if "dr_grade" in x)
    grad_col = next(x for x in df.columns if "gradable" in x)
    df = df[df[grad_col] == 1].dropna(subset=[grade_col])

    wanted = set(df[id_col].astype(str).str.lower()) | {Path(s).stem.lower() for s in df[id_col].astype(str)}
    by_name = {}
    for p in _real(root.rglob("*")):
        if p.suffix.lower() in IMG_EXT and (p.name.lower() in wanted or p.stem.lower() in wanted):
            by_name.setdefault(p.name.lower(), p)
            by_name.setdefault(p.stem.lower(), p)
    ids = df[id_col].astype(str)
    src = [by_name.get(i.lower()) or by_name.get(Path(i).stem.lower()) for i in ids]
    out = pd.DataFrame({
        "id_code": "messidor2_" + ids.map(lambda s: Path(s).stem),
        "diagnosis": df[grade_col].astype(int).values,
        "src": src,
    })
    missing = out["src"].isna().sum()
    if missing or len(out) < 1740 or not out["id_code"].is_unique:
        raise ValueError(f"Messidor-2 check failed: n={len(out)} (expected ~1744 gradable), missing images={missing}")
    return out


# ---------------------------------------------------------------- APTOS de-duplication and split
def dedup(df, cache_dir, thr=10):
    """Group near-identical images by 32x32 dHash Hamming distance <= thr; drop groups with conflicting
    labels, keep one image per remaining group. Returns (clean_df, report dict)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    def dhash(id_code, n=32):
        g = cv2.imread(str(Path(cache_dir) / f"{id_code}.jpg"), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(g, (n + 1, n), interpolation=cv2.INTER_AREA)
        return (g[:, 1:] > g[:, :-1]).flatten()

    H = np.stack([dhash(i) for i in df["id_code"]]).astype(np.float32)
    D = H @ (1 - H).T + (1 - H) @ H.T
    _, grp = connected_components(csr_matrix(D <= thr), directed=False)
    df = df.assign(grp=grp)
    conflict = df.groupby("grp")["diagnosis"].transform("nunique") > 1
    clean = df[~conflict].drop_duplicates("grp").drop(columns="grp").reset_index(drop=True)
    report = dict(n_in=len(df), n_conflicting_removed=int(conflict.sum()),
                  n_duplicates_removed=int(len(df) - conflict.sum() - len(clean)), n_out=len(clean),
                  hamming_threshold=thr)
    return clean, report


def split_aptos(clean, seed=42):
    from sklearn.model_selection import train_test_split
    train, temp = train_test_split(clean, test_size=0.30, stratify=clean["diagnosis"], random_state=seed)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["diagnosis"], random_state=seed)
    return train, val, test


def summarize(name, df):
    y = df["diagnosis"].values
    return dict(split=name, n=int(len(df)), referable=round(float(np.mean(y >= 2)), 3),
                grades=np.bincount(y, minlength=5).tolist())


def prepare_all(skip_messidor=False):
    """Milestone M1: cache every dataset, de-duplicate and split APTOS, write split CSVs and a summary."""
    P = C.paths()
    P["results"].mkdir(parents=True, exist_ok=True)
    log("step 1/5: finding APTOS"); aptos = load_aptos(); log(f"  APTOS: {len(aptos)} images")
    log("step 2/5: loading IDRiD"); idrid = load_idrid(); log(f"  IDRiD: {len(idrid)} images")
    sites = {"idrid": idrid}
    if not skip_messidor:
        log("step 2b: loading Messidor-2"); sites["messidor2"] = load_messidor2(); log(f"  Messidor-2: {len(sites['messidor2'])} images")
    log("step 3/5: preprocessing and caching (the slow part)")
    for name, df in [("APTOS", aptos), *sites.items()]:
        log(f" {name}"); cache_df(df, P["cache"])
    log("step 4/5: removing APTOS duplicates"); clean, report = dedup(aptos, P["cache"]); log(f"  {report}")
    log("step 5/5: splitting and writing CSVs"); train, val, test = split_aptos(clean)
    splits = {"train": train, "val": val, "test": test, **sites}
    summary = {"dedup": report, "splits": [summarize(k, v) for k, v in splits.items()]}
    for k, v in splits.items():
        v.drop(columns=["src"]).to_csv(P["results"] / f"split_{k}.csv", index=False)
    json.dump(summary, open(P["results"] / "dataset_summary.json", "w"), indent=2)
    if P["env"] == "colab":
        backup_cache()
    log("done")
    return summary


def _cache_tar():
    return C.paths()["results"].parent / "cache.tar"


def backup_cache():
    """Colab: local disk is wiped on disconnect, so keep a tar of the small cache on Drive."""
    import tarfile
    with tarfile.open(_cache_tar(), "w") as tf:
        tf.add(C.paths()["cache"], arcname="cache")


def restore_cache():
    """Colab: call at the start of every session after 01_prepare has run once."""
    import tarfile
    P = C.paths()
    if P["cache"].exists() and any(P["cache"].iterdir()):
        return "cache already present"
    with tarfile.open(_cache_tar()) as tf:
        tf.extractall(P["cache"].parent)
    return f"restored cache to {P['cache']}"


def load_split(name):
    return pd.read_csv(C.locate_file("results", f"split_{name}.csv"))
