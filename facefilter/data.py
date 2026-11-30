"""Get the images onto local disk, and load images / coordinates / split tensors.

Training never reads images from Drive: the zip is copied to /content and unzipped there
once per Colab session.
"""
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config
from .config import EXPECTED_IMAGES, ZIP_INNER_DIR


# ---- dataset on local disk ---------------------------------------------------------------
def prepare_dataset(cfg=None):
    """Copy the zip from Drive to /content and unzip it, unless that was already done."""
    cfg = cfg or config.get()
    target = cfg.data_dir
    if target.is_dir():
        n = sum(1 for _ in target.glob("*.jpg"))
        if n == EXPECTED_IMAGES:
            print(f"dataset already unzipped: {n:,} images in {target}")
            return target
        print(f"{target} has {n:,} images (expected {EXPECTED_IMAGES:,}); unzipping again")
    if not cfg.zip_path.exists():
        raise FileNotFoundError(f"{cfg.zip_path} not found. Upload drive_upload/ (see README).")
    t0 = time.time()
    if not cfg.local_zip.exists() or cfg.local_zip.stat().st_size != cfg.zip_path.stat().st_size:
        print(f"copying {cfg.zip_path.name} ({cfg.zip_path.stat().st_size / 1e9:.2f} GB) "
              "from Drive to local disk...")
        shutil.copyfile(cfg.zip_path, cfg.local_zip)
    print("unzipping...")
    with zipfile.ZipFile(cfg.local_zip) as z:
        members = [m for m in z.namelist()
                   if m.startswith(ZIP_INNER_DIR + "/") and m.lower().endswith(".jpg")
                   and "__MACOSX" not in m and not Path(m).name.startswith("._")]
        z.extractall(target.parent, members)
    n = sum(1 for _ in target.glob("*.jpg"))
    assert n == EXPECTED_IMAGES, f"expected {EXPECTED_IMAGES} images in {target}, found {n}"
    cfg.local_zip.unlink()  # free local disk; the zip stays on Drive
    print(f"{n:,} images in {target} ({time.time() - t0:.0f}s)")
    return target


def list_people(data_dir, min_images=1):
    """{identity: [image keys]}; a key is "<identity>/<file>", e.g. "0000045/0000045_001.jpg"."""
    people = {}
    for f in sorted(Path(data_dir).glob("*.jpg")):
        identity = f.name.split("_")[0]
        people.setdefault(identity, []).append(f"{identity}/{f.name}")
    return {k: v for k, v in people.items() if len(v) >= min_images}


def image_path(key, data_dir=None):
    return Path(data_dir or config.get().data_dir) / key.split("/", 1)[1]


def load_image(key, data_dir=None):
    with Image.open(image_path(key, data_dir)) as im:
        return im.convert("RGB")


def load_images_pil(keys, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(load_image, keys, chunksize=64))


# ---- coordinates ---------------------------------------------------------------------------
@lru_cache(maxsize=2)
def _records(path):
    from .extract import load_coords
    return load_coords(path)["images"]


def load_records(cfg=None):
    """{image key: coordinate record} (~5 s for the full file)."""
    cfg = cfg or config.get()
    if not cfg.coords_path.exists():
        raise FileNotFoundError(f"{cfg.coords_path} not found; run notebook 00 first")
    return _records(str(cfg.coords_path))


def region_boxes(keys, regions=("eyes", "nose", "mouth")):
    """Float tensor N x len(regions) x 4 of normalized [x0, y0, x1, y1] boxes."""
    records = load_records()
    return torch.tensor([[records[k]["regions"][r] for r in regions] for k in keys],
                        dtype=torch.float32)


# ---- image tensors -----------------------------------------------------------------------
def to_chw(img, size, resample=Image.BILINEAR):
    """PIL image -> uint8 array 3 x size x size."""
    if img.size != (size, size):
        img = img.resize((size, size), resample)
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8).transpose(2, 0, 1))


def split_tensors(split, size, cfg=None):
    """(images uint8 N x 3 x size x size, labels, part) for every image in the split.

    Bilinear resize of the whole 250x250 crop, like the group CNN notebook. Cached on local
    disk for the session (decoding ~50k JPEGs takes 1-3 minutes on Colab).
    """
    cfg = cfg or config.get()
    path = cfg.local_cache / f"casia_{split['id']}_{size}.pt"
    if path.exists():
        return torch.load(path)
    print(f"decoding {len(split['keys']):,} images at {size}px (once per session)...")
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        arrays = list(ex.map(lambda k: to_chw(load_image(k), size), split["keys"],
                             chunksize=64))
    out = (torch.from_numpy(np.stack(arrays)), torch.tensor(split["labels"]),
           torch.tensor(split["split"]))
    torch.save(out, path)
    print(f"  done in {time.time() - t0:.0f}s")
    return out
