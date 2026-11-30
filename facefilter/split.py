"""The train / val / test split used by every model (ported unchanged from the old repo).

Design (closed-set identification over the 299 CASIA identities with >= 100 images, the
same identities, in the same order, as the group notebooks' splits):

* Near-duplicates: CASIA repeats photos (re-encoded / resized copies). Within each identity,
  images whose 64-bit difference hash is within 4 bits are collapsed to one before splitting,
  so no copy of a test photo is in train.
* Test (15 / identity) and val (10 / identity) are drawn only from images with NO quality
  flag: emojis are placed on landmark boxes, so every test face must have trustworthy
  landmarks. Equal counts per identity make top-1 equal class-balanced accuracy.
* Train: every other image of the identity with a detected face and no geometry flag
  (blur, grayscale and extreme poses stay in), capped at 250 per identity.
* Deterministic (seed 682). The split has an id; every trained model stores it, and the test
  suite refuses to score a model trained on a different split.

`ensure_split` uses data/casia_split.json on Drive if it exists, else the copy committed to
this repo, else rebuilds it from the coords file (~2 min: hashes ~93k images).
"""
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from . import config
from .config import EXPECTED_SPLIT_ID, REPO_SPLIT, SEED
from .data import image_path, list_people

MIN_IMAGES = 100          # identity filter (on the raw image count, like the group notebooks)
N_TEST, N_VAL = 15, 10    # per identity
MAX_TRAIN = 250           # per identity
DUP_BITS = 4              # dHash Hamming distance at or below which two images are "the same"
# Flags that make the landmarks (and so the emoji position) untrustworthy.
GEOMETRY_FLAGS = {"no_face", "multiple_faces", "off_centre", "small_face", "cut_off",
                  "bad_landmarks"}
TRAIN, VAL, TEST = 0, 1, 2
SPLIT_NAMES = ["train", "val", "test"]


def dhash(key, data_dir):
    """64-bit difference hash: robust to re-encoding and resizing, not to crops."""
    with Image.open(image_path(key, data_dir)) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return np.packbits(g[:, 1:] > g[:, :-1])


def drop_near_duplicates(keys, hashes):
    """Keep the first image of every group of near-identical images."""
    if not keys:
        return []
    bits = np.unpackbits(np.stack(hashes), axis=1).astype(np.int16)
    dist = (bits[:, None, :] != bits[None, :, :]).sum(-1)
    keep = []
    for i in range(len(keys)):
        if all(dist[i, j] > DUP_BITS for j in keep):
            keep.append(i)
    return [keys[i] for i in keep]


def build(coords, data_dir, seed=SEED, n_test=N_TEST, n_val=N_VAL, max_train=MAX_TRAIN,
          min_images=MIN_IMAGES, verbose=True):
    records = coords["images"]
    people = list_people(data_dir, min_images)
    rng = np.random.RandomState(seed)
    usable = {name: [k for k in keys if k in records and records[k]["detected"]
                     and not GEOMETRY_FLAGS & set(records[k].get("flags", []))]
              for name, keys in people.items()}
    flat = [k for keys in usable.values() for k in keys]
    if verbose:
        print(f"{len(people)} identities with >= {min_images} images; hashing "
              f"{len(flat)} usable images to find near-duplicates...")
    with ThreadPoolExecutor(8) as ex:
        hashes = dict(zip(flat, ex.map(lambda k: dhash(k, data_dir), flat, chunksize=256)))

    class_names, keys_out, labels, split_of = [], [], [], []
    n_dups = 0
    for name in sorted(people):
        unique = drop_near_duplicates(usable[name], [hashes[k] for k in usable[name]])
        n_dups += len(usable[name]) - len(unique)
        clean = [k for k in unique if not records[k].get("flags")]
        if len(clean) < n_test + n_val + 10:
            if verbose:
                print(f"  skipping {name}: only {len(clean)} unflagged images")
            continue
        clean = list(rng.permutation(clean))
        test, val = clean[:n_test], clean[n_test:n_test + n_val]
        held_out = set(test) | set(val)
        train = list(rng.permutation([k for k in unique if k not in held_out]))[:max_train]
        label = len(class_names)
        class_names.append(name)
        for part_id, part_keys in ((TRAIN, train), (VAL, val), (TEST, test)):
            keys_out += sorted(part_keys)
            labels += [label] * len(part_keys)
            split_of += [part_id] * len(part_keys)

    out = {"dataset": "CASIA-WebFace_crop", "seed": seed, "class_names": class_names,
           "keys": keys_out, "labels": labels, "split": split_of,
           "params": {"min_images": min_images, "n_test": n_test, "n_val": n_val,
                      "max_train": max_train, "dup_bits": DUP_BITS,
                      "near_duplicates_removed": n_dups}}
    out["id"] = split_id(out)
    return out


def split_id(split):
    """Short fingerprint of which image is in which part."""
    text = json.dumps([split["class_names"], split["keys"], split["split"]])
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def _check(split, source):
    actual = split_id(split)
    if actual != split["id"]:
        raise ValueError(f"split from {source} is corrupt: stored id {split['id']}, "
                         f"content hashes to {actual}")
    if split["id"] != EXPECTED_SPLIT_ID:
        print(f"WARNING: split id {split['id']} differs from the project's split "
              f"{EXPECTED_SPLIT_ID}; models trained on the other split will be refused.")
    return split


def ensure_split(cfg=None):
    """Load the split from Drive; else copy the repo's committed one; else build it."""
    cfg = cfg or config.get()
    if cfg.split_path.exists() and not cfg.force:
        split = _check(json.loads(cfg.split_path.read_text()), cfg.split_path)
    elif REPO_SPLIT.exists() and not cfg.force:
        split = _check(json.loads(REPO_SPLIT.read_text()), REPO_SPLIT)
        cfg.split_path.write_text(json.dumps(split))
        print(f"copied the repo's split to {cfg.split_path}")
    else:
        from .extract import load_coords
        split = build(load_coords(cfg.coords_path), cfg.data_dir)
        cfg.split_path.write_text(json.dumps(split))
        print(f"wrote {cfg.split_path}")
        _check(split, "the rebuild")
    print(describe(split))
    return split


def load(cfg=None):
    """The split for this run: the full split, or its first N identities in smoke mode."""
    cfg = cfg or config.get()
    if not cfg.split_path.exists():
        raise FileNotFoundError(f"{cfg.split_path} not found; run notebook 00 first")
    split = json.loads(cfg.split_path.read_text())
    return subset(split, cfg.limit_identities) if cfg.limit_identities else split


def subset(split, n_identities):
    """The same split restricted to its first `n_identities` classes (for smoke tests)."""
    keep = [i for i, l in enumerate(split["labels"]) if l < n_identities]
    out = {**split, "class_names": split["class_names"][:n_identities],
           "keys": [split["keys"][i] for i in keep],
           "labels": [split["labels"][i] for i in keep],
           "split": [split["split"][i] for i in keep]}
    out["id"] = f"{split['id']}-first{n_identities}"
    return out


def part(split, which):
    """(keys, labels) of one part: TRAIN, VAL or TEST."""
    idx = [i for i, s in enumerate(split["split"]) if s == which]
    return [split["keys"][i] for i in idx], [split["labels"][i] for i in idx]


def describe(split):
    counts = Counter(split["split"])
    per_class = Counter(l for l, s in zip(split["labels"], split["split"]) if s == TRAIN)
    v = np.array(list(per_class.values()))
    lines = [f"split {split['id']}: {len(split['class_names'])} identities, seed {split['seed']}"]
    lines += [f"  {SPLIT_NAMES[s]:5s} {counts[s]:6d} images" for s in (TRAIN, VAL, TEST)]
    lines.append(f"  train images per identity: min {v.min()}, median {int(np.median(v))}, "
                 f"max {v.max()}")
    lines.append(f"  near-duplicates removed: {split['params']['near_duplicates_removed']}")
    return "\n".join(lines)
