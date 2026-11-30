"""Pretrained FaceNet (Inception-ResNet-v1, 128-d embeddings) and its preprocessing.

Weights: weights/facenet_keras.h5, the Keras FaceNet file that Henry's notebook's
`facenet_reconstructed.keras` was rebuilt from (both hold exactly 22,808,144 weights). The
2018 file cannot be opened by current Keras, so this module rebuilds the network in PyTorch
from the layer graph stored in the file and copies the weights (no TensorFlow needed). The
backbone is frozen: only the classifier on top is trained on our split (see facenet_head.py).

Preprocessing is configurable (`Prep`) and was chosen on the validation set
(see notebooks/02_facenet_setup.ipynb and README): crop, resize filter, prewhitening, and
optionally averaging the embeddings of the image and its mirror image (Henry's method).
"""
import json
from dataclasses import asdict, dataclass

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

INPUT_SIZE = 160
EMBED_DIM = 128
KERAS_PARAMS = 22_808_144   # FaceNet's parameter count as printed in Henry's notebook (Keras)

RESAMPLE = {"bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC, "lanczos": Image.LANCZOS,
            "box": Image.BOX}


@dataclass(frozen=True)
class Prep:
    """How a 250x250 CASIA image becomes FaceNet's 160x160 input.

    crop      None = the whole image (Henry's notebook); a number = square crop of that many
              times the larger side of the landmark face box, centred on the face (old repo
              used 1.3). The box comes from the *unfiltered* image, so an emoji never moves it.
    resample  PIL resize filter (all of them antialias when downsampling).
    flip      average the L2-normalized embeddings of the image and its mirror (Henry).
    """
    crop: float = None
    resample: str = "bicubic"
    flip: bool = True

    @property
    def key(self):
        return f"crop{self.crop or 'whole'}_{self.resample}_{'flip' if self.flip else 'noflip'}"

    def to_dict(self):
        return asdict(self)


# Chosen on the validation set (2,990 images, nearest centre of 20 training photos per
# identity); see README "FaceNet preprocessing". Val top-1:
#   whole image (Henry), bicubic, flip   95.5%     crop 1.3 (old repo), bilinear-ish, no flip  95.0%
#   crop 1.0 / 1.1 / 1.2, bicubic, flip  95.9 / 96.3 / 96.2%     crop 1.5 / 1.7, no flip  92.2 / 81.7%
#   resize filter (bicubic / bilinear / lanczos / box) changes < 0.2 points.
DEFAULT_PREP = Prep(crop=1.1, resample="bicubic", flip=True)


def preprocess(img, record, prep):
    """PIL image (+ its coordinate record) -> uint8 array 3 x 160 x 160."""
    if prep.crop:
        w, h = img.size
        cx, cy = record["face"]["center"]
        fw, fh = record["face"]["size"]
        half = max(fw * w, fh * h) * prep.crop / 2
        img = img.crop((round(cx * w - half), round(cy * h - half),
                        round(cx * w + half), round(cy * h + half)))  # outside -> black
    if img.size != (INPUT_SIZE, INPUT_SIZE):
        img = img.resize((INPUT_SIZE, INPUT_SIZE), RESAMPLE[prep.resample])
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8).transpose(2, 0, 1))


def prewhiten(x):
    """Per-image standardization, as in Henry's notebook and the original FaceNet code:
    (x - mean) / max(std, 1 / sqrt(number of values)), population std."""
    x = x.float()
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True, unbiased=False)
    return (x - mean) / std.clamp_min(1.0 / x[0].numel() ** 0.5)


@torch.no_grad()
def embed(net, batch, prep, device):
    """uint8 N x 3 x 160 x 160 -> L2-normalized embeddings N x 128 (float32, CPU)."""
    x = prewhiten(batch.to(device))
    e = net(x)
    if prep.flip:
        e = F.normalize(e + net(x.flip(3)), dim=1)
    return e.float().cpu()


class ScaleSum(nn.Module):
    """Keras Lambda in the residual blocks: shortcut + scale * branch."""

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, shortcut, branch):
        return shortcut + self.scale * branch


class Concat(nn.Module):
    def forward(self, *xs):
        return torch.cat(xs, dim=1)


class FaceNet(nn.Module):
    """Runs the Keras layer graph: `graph` is [(layer name, [input layer names])] in order."""

    def __init__(self, layers, graph, output):
        super().__init__()
        self.layers = nn.ModuleDict(layers)
        self.graph, self.output = graph, output
        self.last_use = {}
        for i, (_, inputs) in enumerate(graph):
            for name in inputs:
                self.last_use[name] = i

    def forward(self, x):
        acts = {self.graph[0][1][0]: x}
        for i, (name, inputs) in enumerate(self.graph):
            acts[name] = self.layers[name](*[acts[n] for n in inputs])
            for n in inputs:  # free activations nobody needs any more
                if self.last_use[n] == i:
                    del acts[n]
        return F.normalize(acts[self.output], dim=1)

    @classmethod
    def from_keras(cls, path):
        with h5py.File(path, "r") as f:
            config = json.loads(f.attrs["model_config"])["config"]
            weights = f["model_weights"]

            def w(layer, name):
                return torch.from_numpy(np.asarray(weights[layer][layer][name]))

            layers, graph, channels = {}, [], {}
            for spec in config["layers"]:
                kind, name, c = spec["class_name"], spec["name"], spec["config"]
                if kind == "InputLayer":
                    channels[name] = c["batch_input_shape"][-1]
                    continue
                inputs = [n[0] for n in spec["inbound_nodes"][0]]
                cin = channels[inputs[0]]
                channels[name] = cin
                if kind == "Conv2D":
                    kh, kw = c["kernel_size"]
                    same = c["padding"] == "same"
                    assert not same or tuple(c["strides"]) == (1, 1)  # symmetric padding only
                    m = nn.Conv2d(cin, c["filters"], (kh, kw), tuple(c["strides"]),
                                  (kh // 2, kw // 2) if same else 0, bias=c["use_bias"])
                    m.weight.data = w(name, "kernel:0").permute(3, 2, 0, 1).contiguous()
                    if c["use_bias"]:
                        m.bias.data = w(name, "bias:0")
                    channels[name] = c["filters"]
                elif kind == "BatchNormalization":
                    assert not c["scale"] and c["center"]
                    one_d = name == "Bottleneck_BatchNorm"
                    m = (nn.BatchNorm1d if one_d else nn.BatchNorm2d)(cin, eps=c["epsilon"])
                    m.bias.data = w(name, "beta:0")
                    m.running_mean.data = w(name, "moving_mean:0")
                    m.running_var.data = w(name, "moving_variance:0")
                elif kind == "Activation":
                    assert c["activation"] == "relu"
                    m = nn.ReLU()
                elif kind == "Concatenate":
                    m = Concat()
                    channels[name] = sum(channels[n] for n in inputs)
                elif kind == "Lambda":
                    m = ScaleSum(c["arguments"]["scale"])
                elif kind == "MaxPooling2D":
                    assert c["padding"] == "valid"
                    m = nn.MaxPool2d(tuple(c["pool_size"]), tuple(c["strides"]))
                elif kind == "GlobalAveragePooling2D":
                    m = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
                elif kind == "Dropout":
                    m = nn.Dropout(c["rate"])
                elif kind == "Dense":
                    m = nn.Linear(cin, c["units"], bias=c["use_bias"])
                    m.weight.data = w(name, "kernel:0").t().contiguous()
                    channels[name] = c["units"]
                else:
                    raise ValueError(f"unsupported Keras layer {kind} ({name})")
                layers[name] = m
                graph.append((name, inputs))
            return cls(layers, graph, config["output_layers"][0][0])


def keras_param_count(net):
    """Parameter count as Keras reports it, for comparison with Henry's notebook.

    Keras' BatchNormalization here has no scale (gamma), but counts its moving mean and
    variance; PyTorch's BatchNorm always has a weight (fixed at 1 here) and keeps the moving
    statistics as buffers. So: PyTorch params - BN weights + BN running mean/var.
    """
    total = sum(p.numel() for p in net.parameters())
    for m in net.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            total += m.running_mean.numel() + m.running_var.numel() - m.weight.numel()
    return total


def load_facenet(path, device="cpu"):
    """The frozen pretrained network, in eval mode, with its parameter count verified."""
    net = FaceNet.from_keras(path)
    for p in net.parameters():
        p.requires_grad_(False)
    n = keras_param_count(net)
    print(f"FaceNet parameters (Keras count): this repo {n:,} | Henry's notebook "
          f"{KERAS_PARAMS:,}")
    assert n == KERAS_PARAMS, f"FaceNet parameter count {n} != {KERAS_PARAMS}"
    return net.to(device).eval()


def summary(net):
    """Layer-type counts and the input / output shapes."""
    counts = {}
    for m in net.layers.values():
        counts[type(m).__name__] = counts.get(type(m).__name__, 0) + 1
    print(f"FaceNet (Inception-ResNet-v1): {len(net.layers)} layers; "
          + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())))
    print(f"  input 3 x {INPUT_SIZE} x {INPUT_SIZE} (prewhitened) -> output {EMBED_DIM}-d, "
          "L2-normalized; trainable parameters: "
          f"{sum(p.numel() for p in net.parameters() if p.requires_grad)}")
