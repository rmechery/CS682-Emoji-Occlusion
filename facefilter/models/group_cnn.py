"""The group's custom ResNet-style CNN, copied verbatim from
lindsay_original/BaselinePytorch.ipynb (cells 9, 13 and 15).

The layer stack, channel counts, kernel sizes, residual blocks, dropout rates (Dropout2d 0.25,
Dropout 0.5), 512-d embedding and classifier are exactly the notebook's: 3,420,555
parameters for 299 identities, 64x64 RGB input.

Two fixes, on by default (`verbatim=False`), neither changes a layer or a parameter count:

1. Input scaling. The notebook feeds raw 0-255 pixel values. Here inputs are scaled to
   [0, 1] and normalized with the training set's per-channel mean / std.
2. Classifier initialization. The notebook applies kaiming_normal_ (gain sqrt(2), meant for
   layers followed by a ReLU) to every Linear layer, including the final classifier, which
   has no ReLU after it. Initial logits are then far too large and the first loss is ~6.7
   instead of ln(299) = 5.7. Here the classifier keeps PyTorch's default init; every other
   layer gets kaiming_normal_ exactly as in the notebook.

`verbatim=True` restores both notebook behaviours (raw pixels, kaiming on every layer).
"""
from pathlib import Path

import torch
import torch.nn as nn

# Reference numbers from the group notebook's architecture (299 identities, 64x64 input).
NOTEBOOK_NUM_CLASSES = 299
NOTEBOOK_PARAMS = 3_420_555
NOTEBOOK_IMG_SIZE = 64
EMBED_DIM = 512
NOTEBOOK_LAYER_COUNTS = {"Conv2d": 16, "BatchNorm2d": 16, "ReLU": 13, "ResNetBlock": 4,
                         "Dropout2d": 4, "MaxPool2d": 4, "AdaptiveAvgPool2d": 1, "Flatten": 1,
                         "Linear": 2, "BatchNorm1d": 1, "Dropout": 1}


# ---- verbatim from the notebook (cell 9) ----
def flatten(x):
    N = x.shape[0] # read in N, C, H, W
    return x.view(N, -1)  # "flatten" the C * H * W values into a single vector per image


class Flatten(nn.Module):
    def forward(self, x):
        return flatten(x)


# ---- verbatim from the notebook (cell 13) ----
class ResNetBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Two convolutional layers with same channel width and spatial dimensions
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        # Save the input for the skip connection
        identity = x

        # Main path
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Add input (identity) to the output of the block (the "residual" addition)
        out += identity
        out = self.relu(out)

        return out


# ---- verbatim from the notebook (cell 15); only `.to(device)` moved to the caller ----
def build_group_cnn(num_classes, verbatim=False):
    model = nn.Sequential(
        # Block 1 (3 -> 32)
        nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        ResNetBlock(32),  # <-- Added Residual Connection
        nn.Dropout2d(p=0.25),
        nn.MaxPool2d(2),

        # Block 2 (32 -> 64)
        nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        ResNetBlock(64),  # <-- Added Residual Connection
        nn.Dropout2d(p=0.25),
        nn.MaxPool2d(2),

        # Block 3 (64 -> 128)
        nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        ResNetBlock(128),  # <-- Added Residual Connection
        nn.Dropout2d(p=0.25),
        nn.MaxPool2d(2),

        # Block 4 (128 -> 256)
        nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        ResNetBlock(256),  # <-- Added Residual Connection
        nn.Dropout2d(p=0.25),
        nn.MaxPool2d(2),

        # Classification Head with 2x2 spatial retention and 512 embedding size
        nn.AdaptiveAvgPool2d((2, 2)),
        Flatten(),
        nn.Linear(256 * 4, 512, bias=False),
        nn.BatchNorm1d(512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(512, num_classes),
    )

    # Initialize weights using Kaiming normal initialization
    for mod in model.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(mod.weight)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    if not verbatim:
        # Fix 2: the classifier is not followed by a ReLU; use PyTorch's default init for it.
        model[-1].reset_parameters()
    return model


# ---- verification ----------------------------------------------------------------------
def count_params(net):
    return sum(p.numel() for p in net.parameters())


def layer_counts(net):
    counts = {}
    for m in net.modules():
        if m is net:
            continue
        counts[type(m).__name__] = counts.get(type(m).__name__, 0) + 1
    return counts


def summary(net, img_size=NOTEBOOK_IMG_SIZE):
    """Print every top-level layer with its output shape and parameter count."""
    lines = [f"{'#':>3} {'layer':58s} {'output':>16} {'params':>10}"]
    x = torch.zeros(2, 3, img_size, img_size)
    was_training = net.training
    net.eval()
    with torch.no_grad():
        for i, layer in enumerate(net):
            x = layer(x)
            text = repr(layer).replace("\n", " ")
            text = text if len(text) <= 58 else text[:55] + "..."
            lines.append(f"{i:3d} {text:58s} {str(tuple(x.shape[1:])):>16} "
                         f"{sum(p.numel() for p in layer.parameters()):10,d}")
    net.train(was_training)
    lines.append(f"total parameters: {count_params(net):,}")
    print("\n".join(lines))


def verify_architecture(net=None):
    """Assert the model matches the group notebook (built with 299 classes, as there)."""
    ref = build_group_cnn(NOTEBOOK_NUM_CLASSES)
    n = count_params(ref)
    print(f"parameters (299 classes): this repo {n:,} | group notebook {NOTEBOOK_PARAMS:,}")
    assert n == NOTEBOOK_PARAMS, f"parameter count {n} != notebook {NOTEBOOK_PARAMS}"
    assert layer_counts(ref) == NOTEBOOK_LAYER_COUNTS, layer_counts(ref)
    assert count_params(build_group_cnn(NOTEBOOK_NUM_CLASSES, verbatim=True)) == NOTEBOOK_PARAMS
    if net is not None:
        num_classes = net[-1].out_features
        expected = NOTEBOOK_PARAMS - (NOTEBOOK_NUM_CLASSES - num_classes) * (EMBED_DIM + 1)
        assert count_params(net) == expected, (count_params(net), expected)
        assert layer_counts(net) == NOTEBOOK_LAYER_COUNTS
        print(f"model being trained ({num_classes} classes): {count_params(net):,} parameters "
              f"(expected {expected:,}) -- OK")
    print("architecture matches the group notebook -- OK")
    return n


# ---- the model plus its input handling -------------------------------------------------------
class CNNClassifier(nn.Module):
    """The CNN plus what is needed to use it: input scaling, image size, class names."""

    def __init__(self, net, mean, std, img_size, class_names, verbatim, meta=None):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.img_size, self.class_names = img_size, list(class_names)
        self.verbatim = verbatim
        self.meta = meta or {}

    def normalize(self, x):
        """uint8 (0-255) images N x 3 x H x W -> model input."""
        # contiguous(): channels-last input (e.g. a numpy HWC->CHW transpose) keeps that layout
        # through the convs, and the notebook's flatten() uses .view(), which then fails.
        x = x.float().contiguous()
        if self.verbatim:
            return x                       # the notebook: raw 0-255 values
        return (x / 255 - self.mean) / self.std

    def forward(self, x):
        return self.net(self.normalize(x))

    def embed(self, x):
        """512-d activations of the layer before the classifier (after BN1d and ReLU)."""
        return self.net[:-2](self.normalize(x))

    def logits_and_embedding(self, x):
        emb = self.embed(x)
        return self.net[-1](emb), emb  # net[-2] is dropout: identity in eval mode


def save_checkpoint(path, model, **meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"state_dict": model.net.state_dict(), "class_names": model.class_names,
                "num_classes": len(model.class_names), "mean": model.mean.cpu(),
                "std": model.std.cpu(), "img_size": model.img_size,
                "verbatim": model.verbatim, **meta}, tmp)
    tmp.replace(path)


def load_checkpoint(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = build_group_cnn(ck["num_classes"], ck["verbatim"])
    net.load_state_dict(ck["state_dict"])
    meta = {k: v for k, v in ck.items() if k not in ("state_dict", "class_names", "mean", "std")}
    model = CNNClassifier(net, ck["mean"], ck["std"], ck["img_size"], ck["class_names"],
                          ck["verbatim"], meta)
    return model.to(device).eval()
