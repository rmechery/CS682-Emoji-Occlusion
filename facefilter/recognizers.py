"""One interface over the models under test.

A recognizer turns (possibly emoji-covered) 250x250 images into, for each model it serves,
  * scores over the split's identities (higher = more likely), and
  * an L2-normalized embedding (for the verification metrics).

CNNRecognizer      the group CNN: scores are its logits, the embedding its 512-d layer.
FaceNetRecognizer  the frozen FaceNet backbone, embedded once per image and scored two ways:
                   facenet_centroid (cosine to identity centres) and facenet_cosine (Henry's
                   trained cosine head). Both share the same embedding.
"""
import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .data import to_chw
from .facenet_head import load_head
from .models import facenet as fn
from .models.group_cnn import load_checkpoint

CNN_MODELS = ["custom_cnn"]
FACENET_MODELS = ["facenet_centroid", "facenet_cosine"]


class SplitMismatch(Exception):
    pass


def _check_split(what, model_split, split):
    if model_split != split["id"]:
        raise SplitMismatch(f"{what} was built on split {model_split}, but the current split "
                            f"is {split['id']}. Retrain it (FORCE_RERUN=True), or restore "
                            "the split it used.")


class CNNRecognizer:
    kind = "cnn"

    def __init__(self, name, split, cfg=None):
        cfg = cfg or config.get()
        path = cfg.model_dir(name) / "best.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; train it in notebook 01")
        self.device = cfg.device
        self.model = load_checkpoint(path, self.device)
        _check_split(path, self.model.meta.get("split_id"), split)
        self.names = [name]
        self.input_size = self.model.img_size
        self.note = ("group CNN, notebook-verbatim input / init" if self.model.verbatim
                     else "group CNN (normalized input, default-init classifier)")

    def preprocess(self, img, record):
        return to_chw(img, self.input_size)  # the whole image, as in training

    @torch.no_grad()
    def predict_images(self, images, records, batch_size=512):
        arrays = np.stack([self.preprocess(i, r) for i, r in zip(images, records)])
        scores, embs = [], []
        for i in range(0, len(arrays), batch_size):
            logits, emb = self.model.logits_and_embedding(
                torch.from_numpy(arrays[i:i + batch_size]).to(self.device))
            scores.append(logits.float().cpu())
            embs.append(F.normalize(emb.float(), dim=1).cpu())
        return {self.names[0]: (torch.cat(scores), torch.cat(embs))}


class FaceNetRecognizer:
    kind = "facenet"
    input_size = fn.INPUT_SIZE

    def __init__(self, split, names=FACENET_MODELS, cfg=None):
        cfg = cfg or config.get()
        self.device = cfg.device
        self.names = list(names)
        self.net = fn.load_facenet(cfg.facenet_weights, self.device)
        self.centres = self.head = None
        prep = None
        if "facenet_centroid" in names:
            ck = torch.load(cfg.model_dir("facenet_centroid") / "centres.pt")
            _check_split("facenet_centroid", ck["split_id"], split)
            self.centres, prep = ck["centres"], ck["prep"]
        if "facenet_cosine" in names:
            ck = torch.load(cfg.model_dir("facenet_cosine") / "head.pt")
            _check_split("facenet_cosine", ck["split_id"], split)
            self.head = load_head(ck, self.device)
            assert prep is None or prep == ck["prep"], "centroid and head use different preps"
            prep = ck["prep"]
        self.prep = fn.Prep(**prep)
        self.note = f"frozen FaceNet, preprocessing {self.prep.key}"

    def preprocess(self, img, record):
        return fn.preprocess(img, record, self.prep)

    @torch.no_grad()
    def predict_images(self, images, records, batch_size=256):
        arrays = np.stack([self.preprocess(i, r) for i, r in zip(images, records)])
        emb = torch.cat([fn.embed(self.net, torch.from_numpy(arrays[i:i + batch_size]),
                                  self.prep, self.device)
                         for i in range(0, len(arrays), batch_size)])
        out = {}
        if self.centres is not None:
            out["facenet_centroid"] = (emb @ self.centres.T, emb)
        if self.head is not None:
            out["facenet_cosine"] = (self.head(emb.to(self.device)).float().cpu(), emb)
        return out


def load_recognizers(models, split, cfg=None):
    """Recognizers serving `models` (names from CNN_MODELS / FACENET_MODELS or any CNN run)."""
    recs = []
    fnet = [m for m in models if m in FACENET_MODELS]
    if fnet:
        recs.append(FaceNetRecognizer(split, fnet, cfg))
    for m in models:
        if m not in FACENET_MODELS:
            recs.append(CNNRecognizer(m, split, cfg))
    return recs
