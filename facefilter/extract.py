"""Detect the face and facial-feature regions in CASIA-WebFace images and save them as
coordinates, plus head pose, image-quality metrics and "bad image" flags.

Default in this project: the precomputed data/casia_coords.json.gz on Drive is used as is
(`ensure_coords`). Re-running MediaPipe is optional (`run_extraction`, ~30-60 min on Colab's
2 CPUs) and needs `pip install mediapipe==1.1.0`, the version the shared file was made with.

All coordinates are normalized to [0, 1] (x / width, y / height). Boxes are [x0, y0, x1, y1]
and tight around the landmarks; padding is applied later, when an emoji is placed.
"""
import csv
import gzip
import json
import math
import multiprocessing as mp_proc
import os
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")  # silence MediaPipe's per-process log spam

import numpy as np
from PIL import Image

from . import config
from .config import ASSETS
from .data import list_people

MODEL_PATH = ASSETS / "face_landmarker.task"

# MediaPipe face-mesh landmark indices. "left"/"right" are from the subject's point of view,
# so left_eye appears on the right side of the image.
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]
# Eye regions include the eyebrow: the eyelid contour alone is a thin slit, while
# recognition depends on the whole periocular area.
LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398,
            276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173,
             46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
NOSE = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 64, 294, 48, 278, 129, 358, 102,
        331, 49, 279]
MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39,
         40, 185]

REGION_LANDMARKS = {
    "face": FACE_OVAL,
    "left_eye": LEFT_EYE,
    "right_eye": RIGHT_EYE,
    "eyes": LEFT_EYE + RIGHT_EYE,
    "nose": NOSE,
    "mouth": MOUTH,
}


def make_landmarker(num_faces=4):
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=num_faces,  # photos sometimes include bystanders; we keep the central face
        min_face_detection_confidence=0.3,
        min_face_presence_confidence=0.3,
        output_facial_transformation_matrixes=True,  # head pose (yaw/pitch/roll)
    )
    return vision.FaceLandmarker.create_from_options(options)


def _round(values):
    return [round(float(v), 4) for v in values]


def _box(points):
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    return _round([x0, y0, x1, y1])


def _overlap(a, b):
    """Fraction of box a that lies inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 1.0


def _detect(landmarker, rgb):
    """Return [(landmarks Nx2, unclipped), 4x4 pose matrix or None] for each face found."""
    import mediapipe as mp
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    matrices = result.facial_transformation_matrixes or [None] * len(result.face_landmarks)
    return [(np.array([(p.x, p.y) for p in face]), m)
            for face, m in zip(result.face_landmarks, matrices)]


def _pose(matrix):
    """Yaw / pitch / roll in degrees from MediaPipe's face transformation matrix.

    0 = looking straight at the camera. |yaw| ~ 90 is a full profile.
    """
    r = np.asarray(matrix)[:3, :3]
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(-r[2, 0], math.hypot(r[2, 1], r[2, 2])))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return {"yaw": round(yaw, 1), "pitch": round(pitch, 1), "roll": round(roll, 1)}


def _sharpness(gray):
    """Variance of the Laplacian on a fixed 128x128 resample (higher = sharper).

    Resampling to a fixed size makes it comparable across face sizes; low-resolution
    faces upscaled to 128px score low too, which is what we want.
    """
    g = np.asarray(Image.fromarray(gray).resize((128, 128), Image.BILINEAR), dtype=np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def _quality(rgb, box=None):
    """Image-quality metrics, measured on the face box when there is one."""
    h, w = rgb.shape[:2]
    rgbf = rgb.astype(np.int16)
    # Grayscale photos stored as RGB have (almost) identical channels.
    colour = float(np.abs(rgbf[..., 0] - rgbf[..., 1]).mean()
                   + np.abs(rgbf[..., 1] - rgbf[..., 2]).mean())
    if box is not None:
        x0, y0, x1, y1 = box
        crop = rgb[int(y0 * h):max(int(y1 * h), int(y0 * h) + 2),
                   int(x0 * w):max(int(x1 * w), int(x0 * w) + 2)]
    else:
        crop = rgb[h // 4:3 * h // 4, w // 4:3 * w // 4]
    gray = np.asarray(Image.fromarray(crop).convert("L"))
    return {"sharpness": round(_sharpness(gray), 1),
            "brightness": round(float(gray.mean()), 1),
            "contrast": round(float(gray.std()), 1),
            "colourfulness": round(colour, 2)}


def extract_image(landmarker, path):
    """Return the coordinate record for one image (detected=False if no face was found)."""
    img = Image.open(path).convert("RGB")
    rgb = np.asarray(img)
    faces = _detect(landmarker, rgb)
    if not faces:
        # Faces can be small; upscaling helps the detector on the hard cases.
        faces = _detect(landmarker, np.asarray(img.resize((img.width * 2, img.height * 2))))
    record = {"width": img.width, "height": img.height, "detected": bool(faces),
              "num_faces": 0}
    if not faces:
        record["quality"] = _quality(rgb)
        record["flags"] = flag(record)
        return record

    # Both datasets are centred on the target person: pick the face closest to centre.
    def dist_to_centre(face):
        return float(np.linalg.norm(face[0][FACE_OVAL].mean(axis=0) - 0.5))
    raw, matrix = min(faces, key=dist_to_centre)
    # MediaPipe also "finds" faces in hair, text or inside the main face. Only count other
    # faces that are reasonably large and mostly outside the main face.
    main_box = _box(np.clip(raw[FACE_OVAL], 0, 1))
    others = [_box(np.clip(f[FACE_OVAL], 0, 1)) for f, _ in faces if f is not raw]
    record["num_faces"] = 1 + sum(b[2] - b[0] >= 0.25 and _overlap(b, main_box) < 0.5
                                  for b in others)
    oval = raw[FACE_OVAL]
    pts = np.clip(raw, 0.0, 1.0)

    regions = {name: _box(pts[idx]) for name, idx in REGION_LANDMARKS.items()}
    x0, y0, x1, y1 = regions["face"]
    record["face"] = {
        "center": _round([(x0 + x1) / 2, (y0 + y1) / 2]),
        "size": _round([x1 - x0, y1 - y0]),
    }
    record["regions"] = regions
    record["face_oval"] = [_round(p) for p in pts[FACE_OVAL]]
    if matrix is not None:
        record["pose"] = _pose(matrix)
    quality = _quality(rgb, regions["face"])
    # Fraction of the face outline that lies inside the image (< 1 = face cut off by the crop).
    quality["in_frame"] = round(float(((oval >= 0) & (oval <= 1)).all(axis=1).mean()), 3)
    record["quality"] = quality
    record["flags"] = flag(record)
    return record


# ---- "bad image" flags ---------------------------------------------------------------------
# Flags are computed from the metrics stored in each record, so thresholds can be retuned
# without re-running detection (see `reflag`).
THRESHOLDS = {
    "max_yaw": 45,          # degrees; beyond this the far eye/cheek is mostly hidden
    "max_pitch": 30,        # degrees; looking strongly up/down
    "max_roll": 30,         # degrees; head tilt (crops are aligned, so this is rare)
    "min_sharpness": 10,    # Laplacian variance of the face at 128px (CASIA median ~45)
    "min_brightness": 40,   # mean face luminance, 0-255
    "max_brightness": 215,
    "min_contrast": 18,     # std of face luminance
    "max_colourfulness": 2.0,  # below this the image is grayscale
    "min_in_frame": 0.85,   # fraction of the face outline inside the image
    "min_face_width": 0.2,  # fraction of image width; smaller = probably a background face
    "centre_range": (0.3, 0.7),
    "offcentre_max_yaw": 25,  # off_centre is only checked for faces turned less than this
}
FLAG_DESCRIPTIONS = {
    "no_face": "MediaPipe found no face (profile, heavy occlusion, not a face, ...)",
    "multiple_faces": "more than one face in the crop (identity label may be ambiguous)",
    "off_centre": "frontal face not near the image centre (may be the wrong person)",
    "small_face": "detected face is small (probably a background face)",
    "cut_off": "part of the face lies outside the image",
    "extreme_pose": "large yaw / pitch / roll (profile or tilted head)",
    "blurry": "face region is blurry or low resolution",
    "dark": "face region is very dark",
    "overexposed": "face region is very bright",
    "low_contrast": "face region has very low contrast",
    "grayscale": "black-and-white photo (not necessarily bad, but a domain shift)",
    "bad_landmarks": "landmark geometry is implausible (eyes below mouth, eyes swapped)",
}
FLAGS = list(FLAG_DESCRIPTIONS)


def flag(record, t=THRESHOLDS):
    """Return the list of quality flags for one image record (empty = looks fine)."""
    q = record.get("quality", {})
    flags = []
    if not record["detected"]:
        flags.append("no_face")
    else:
        if record["num_faces"] > 1:
            flags.append("multiple_faces")
        pose = record.get("pose")
        extreme = bool(pose) and (abs(pose["yaw"]) > t["max_yaw"]
                                  or abs(pose["pitch"]) > t["max_pitch"]
                                  or abs(pose["roll"]) > t["max_roll"])
        if extreme:
            flags.append("extreme_pose")
        cx, cy = record["face"]["center"]
        lo, hi = t["centre_range"]
        # A turned face's box shifts sideways by itself, so only flag near-frontal faces.
        turned = bool(pose) and abs(pose["yaw"]) > t["offcentre_max_yaw"]
        if not extreme and not turned and not (lo < cx < hi and lo < cy < hi):
            flags.append("off_centre")
        if record["face"]["size"][0] < t["min_face_width"]:
            flags.append("small_face")
        if q.get("in_frame", 1) < t["min_in_frame"]:
            flags.append("cut_off")
    if q:
        if q["sharpness"] < t["min_sharpness"]:
            flags.append("blurry")
        if q["brightness"] < t["min_brightness"]:
            flags.append("dark")
        if q["brightness"] > t["max_brightness"]:
            flags.append("overexposed")
        if q["contrast"] < t["min_contrast"]:
            flags.append("low_contrast")
        if q["colourfulness"] < t["max_colourfulness"]:
            flags.append("grayscale")
    if record["detected"]:
        reg = record["regions"]
        if (not (reg["eyes"][1] + reg["eyes"][3]) < (reg["mouth"][1] + reg["mouth"][3])
                or not reg["right_eye"][0] < reg["left_eye"][0]):
            flags.append("bad_landmarks")
    return flags


def load_coords(path):
    """Read a coords file; names ending in .gz are gzip-compressed JSON."""
    path = Path(path)
    if not path.exists():
        return {"meta": {}, "images": {}}
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    return json.loads(path.read_text())


def save_coords(coords, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    coords["meta"] = {
        "format": "normalized [0,1]; boxes are [x0, y0, x1, y1]; left/right = subject's view",
        "regions": list(REGION_LANDMARKS),
        "num_images": len(coords["images"]),
        "num_people": len({k.split("/")[0] for k in coords["images"]}),
    }
    coords["meta"]["flags"] = FLAG_DESCRIPTIONS
    coords["meta"]["thresholds"] = THRESHOLDS
    # Indented JSON for small files (readable diffs); compact for big ones (CASIA: ~100k images).
    if len(coords["images"]) < 20000:
        text = json.dumps(coords, indent=1)
    else:
        text = json.dumps(coords, separators=(",", ":"))
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".gz":
        # gzip keeps CASIA's 109 MB of JSON at ~29 MB, under GitHub's file size limits.
        # mtime=0 makes identical coords give an identical file (no spurious git diffs).
        with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
            f.write(text.encode())
    else:
        tmp.write_text(text)
    tmp.replace(path)  # atomic: an interrupted save never corrupts the existing file


def write_flag_csv(coords, path):
    """One row per flagged image, with the metrics behind the flags."""
    fields = ["key", "flags", "num_faces", "yaw", "pitch", "roll", "sharpness", "brightness",
              "contrast", "colourfulness", "in_frame", "face_center_x", "face_center_y",
              "face_width"]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for key, r in coords["images"].items():
            if not r.get("flags"):
                continue
            q, pose, face = r.get("quality", {}), r.get("pose", {}), r.get("face", {})
            center = face.get("center", ["", ""])
            writer.writerow([key, ";".join(r["flags"]), r["num_faces"],
                             pose.get("yaw", ""), pose.get("pitch", ""), pose.get("roll", ""),
                             q.get("sharpness", ""), q.get("brightness", ""),
                             q.get("contrast", ""), q.get("colourfulness", ""),
                             q.get("in_frame", ""), center[0], center[1],
                             face.get("size", [""])[0]])


_WORKER = {}


def _worker_init():
    _WORKER["landmarker"] = make_landmarker()


def _worker_extract(item):
    key, path = item
    return key, extract_image(_WORKER["landmarker"], path)


def extract_people(items, out, workers=2, checkpoint=20000, verbose=True):
    """Extract every (key, path) in `items` with a pool of processes and merge into `out`.

    The file is saved every `checkpoint` images, so an interrupted run keeps its progress.
    """
    coords = load_coords(out)
    items = [(k, p) for k, p in items if k not in coords["images"]]
    start = time.time()
    if not items:
        return coords
    with mp_proc.get_context("spawn").Pool(workers, initializer=_worker_init) as pool:
        for i, (key, record) in enumerate(pool.imap_unordered(_worker_extract, items,
                                                              chunksize=64), 1):
            coords["images"][key] = record
            if i % checkpoint == 0:
                save_coords(coords, out)
            if verbose and (i % 2000 == 0 or i == len(items)):
                rate = i / (time.time() - start)
                print(f"  {i}/{len(items)} images  {rate:.0f} img/s  "
                      f"eta {(len(items) - i) / rate / 60:.0f} min", flush=True)
    save_coords(coords, out)
    return coords


def summarize(coords, keys=None):
    """Print how many images carry each flag."""
    keys = list(coords["images"]) if keys is None else keys
    counts = {f: 0 for f in FLAGS}
    flagged = 0
    for k in keys:
        flags = coords["images"][k].get("flags", [])
        flagged += bool(flags)
        for f in flags:
            counts[f] += 1
    print(f"{len(keys):,} images, {flagged:,} ({flagged / max(len(keys), 1):.1%}) "
          "have at least one quality flag")
    for f, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if n:
            print(f"  {f:15s} {n:6d}  {FLAG_DESCRIPTIONS[f]}")


def ensure_coords(cfg=None):
    """Default path: check the precomputed coords file on Drive and summarize it."""
    cfg = cfg or config.get()
    if not cfg.coords_path.exists():
        raise FileNotFoundError(
            f"{cfg.coords_path} not found. Upload drive_upload/ (README), or run the optional "
            "MediaPipe cell in notebook 00.")
    coords = load_coords(cfg.coords_path)
    print(f"coords: {cfg.coords_path.name}, {len(coords['images']):,} images")
    summarize(coords)
    return coords


def run_extraction(cfg=None, workers=None, limit_identities=None):
    """Optional: re-run MediaPipe on the local images and rewrite coords + flags on Drive.

    Skips if the coords file is complete, unless cfg.force. Writes to a separate file first
    (casia_coords.rerun.json.gz) and only replaces the shared one when complete.
    """
    cfg = cfg or config.get()
    people = list_people(cfg.data_dir)
    if limit_identities:
        people = dict(list(people.items())[:limit_identities])
    items = [(k, str(cfg.data_dir / k.split("/", 1)[1])) for keys in people.values()
             for k in keys]
    if cfg.coords_path.exists() and not cfg.force and not limit_identities:
        have = load_coords(cfg.coords_path)["images"]
        if all(k in have for k, _ in items):
            print("coords file already covers every image; set FORCE_RERUN=True to redo")
            return
    out = cfg.coords_path.with_name("casia_coords.rerun.json.gz")
    if cfg.force and out.exists():
        out.unlink()
    workers = workers or max(1, os.cpu_count() or 1)
    print(f"extracting {len(items):,} images with {workers} workers -> {out}")
    coords = extract_people(items, out, workers)
    if limit_identities:
        print(f"partial run ({limit_identities} identities) left in {out}")
        summarize(coords)
        return
    out.replace(cfg.coords_path)
    write_flag_csv(coords, cfg.flags_csv)
    summarize(coords)


def reflag(cfg=None):
    """Recompute flags from the stored metrics (after editing THRESHOLDS); seconds."""
    cfg = cfg or config.get()
    coords = load_coords(cfg.coords_path)
    for r in coords["images"].values():
        r["flags"] = flag(r)
    save_coords(coords, cfg.coords_path)
    write_flag_csv(coords, cfg.flags_csv)
    summarize(coords)
