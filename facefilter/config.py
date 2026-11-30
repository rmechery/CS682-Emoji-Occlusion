"""One place for every path and switch. Each notebook calls `init(...)` once at the top.

Google Drive holds the large and persistent files; /content (Colab's local disk) holds the
unzipped images and session-only caches:

    DRIVE_ROOT/
      data/casia-webface-crop.zip     the dataset (zip; contains CASIA-WebFace_crop/*.jpg)
      data/casia_coords.json.gz       landmarks, pose, quality flags (extract.py)
      data/casia_flags.csv            flagged images, for reading
      data/casia_split.json           the train / val / test split (split.py)
      weights/facenet_keras.h5        pretrained FaceNet
      models/<run>/                   last.pt, best.pt, history.json, curves.png, ...
      cache/                          FaceNet embeddings (slow to recompute)
      results/<model>.json            the emoji test suite

Smoke-test mode writes to models/smoke_*, cache/smoke/ and results/smoke/, so it never
overwrites real outputs.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
ASSETS = REPO / "assets"
REPO_SPLIT = REPO / "data" / "casia_split.json"   # committed copy of the split
SEED = 682
EXPECTED_SPLIT_ID = "46d584d39c"
EXPECTED_IMAGES = 100_856
ZIP_INNER_DIR = "CASIA-WebFace_crop"               # the zip holds CASIA-WebFace_crop/<id>_<n>.jpg

# Smoke-test sizes: the whole pipeline end to end in a few minutes.
SMOKE = {"identities": 20, "epochs": 2, "per_identity": 2}


@dataclass
class Config:
    drive_root: Path
    local_root: Path = Path("/content")
    smoke: bool = False
    force: bool = False
    device: torch.device = field(default=None)

    def __post_init__(self):
        self.drive_root, self.local_root = Path(self.drive_root), Path(self.local_root)
        if self.device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(self.device)

    # ---- Drive ----
    @property
    def zip_path(self):
        return self.drive_root / "data" / "casia-webface-crop.zip"

    @property
    def coords_path(self):
        return self.drive_root / "data" / "casia_coords.json.gz"

    @property
    def flags_csv(self):
        return self.drive_root / "data" / "casia_flags.csv"

    @property
    def split_path(self):
        return self.drive_root / "data" / "casia_split.json"

    @property
    def facenet_weights(self):
        return self.drive_root / "weights" / "facenet_keras.h5"

    def model_dir(self, name):
        return self.drive_root / "models" / (f"smoke_{name}" if self.smoke else name)

    @property
    def cache_dir(self):
        return self.drive_root / "cache" / ("smoke" if self.smoke else "")

    @property
    def results_dir(self):
        return self.drive_root / "results" / ("smoke" if self.smoke else "")

    # ---- local disk (/content) ----
    @property
    def local_zip(self):
        return self.local_root / "casia-webface-crop.zip"

    @property
    def data_dir(self):
        return self.local_root / "casia" / ZIP_INNER_DIR

    @property
    def local_cache(self):
        return self.local_root / "facefilter_cache"

    # ---- smoke-test sizes ----
    @property
    def limit_identities(self):
        return SMOKE["identities"] if self.smoke else None

    def describe(self):
        mode = "SMOKE TEST" if self.smoke else "full run"
        return (f"{mode} | device {self.device}"
                + (f" ({torch.cuda.get_device_name(0)})" if self.device.type == "cuda" else "")
                + f" | FORCE_RERUN={self.force}\n  Drive: {self.drive_root}\n"
                  f"  images: {self.data_dir}")


_CFG = None


def init(drive_root, smoke=False, force=False, local_root=None, device=None):
    """Create the config every module uses, make the Drive folders, and print a summary."""
    global _CFG
    local_root = local_root or os.environ.get("FACEFILTER_LOCAL", "/content")
    _CFG = Config(Path(drive_root), Path(local_root), smoke, force, device)
    for d in (_CFG.drive_root / "data", _CFG.drive_root / "weights", _CFG.drive_root / "models",
              _CFG.cache_dir, _CFG.results_dir, _CFG.local_cache):
        d.mkdir(parents=True, exist_ok=True)
    print(_CFG.describe())
    if _CFG.device.type != "cuda":
        print("WARNING: no GPU. In Colab: Runtime -> Change runtime type -> T4 GPU. "
              "Running on CPU (slow).")
    return _CFG


def get():
    if _CFG is None:
        raise RuntimeError("call facefilter.config.init(DRIVE_ROOT, ...) first")
    return _CFG
