"""Train the group CNN on the shared split, with per-epoch checkpoints on Drive and resume.

Default recipe = the group notebook's (lindsay_original/BaselinePytorch.ipynb): Adam,
lr 1e-3, weight decay 1e-3 (Adam's L2), batch 256, plain cross-entropy, no augmentation,
no schedule, 50 epochs (the number the notebook's training call used).

Changes needed for a restartable, comparable run (training math unchanged):
* data: the shared split (split.py) instead of a fresh random split;
* last.pt is written to Drive after every epoch (model, optimizer, RNG, history), and the
  run resumes from it automatically; best.pt keeps the epoch with the best validation top-1;
* the final test score is reported for best.pt (and, for comparison with the notebook, for
  the last epoch too).

Optional, OFF by default (ideas from the old repo; see README "Optional training flags"):
  augment          random flip, small rotation / zoom / shift, brightness / contrast, grayscale
  label_smoothing  e.g. 0.1 (the group's earlier label-smoothed run reached 73% vs 67%)
  adamw_onecycle   AdamW (decoupled weight decay 0.02, none on BN / biases) + one-cycle LR
  region_erase     probability of blanking the eye / nose / mouth box of a training image
"""
import json
import math
import time
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from . import config, split as split_mod
from .data import region_boxes, split_tensors
from .models.group_cnn import (CNNClassifier, build_group_cnn, load_checkpoint,
                               save_checkpoint, verify_architecture)


@dataclass
class TrainConfig:
    name: str = "custom_cnn"
    epochs: int = 50
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-3
    img_size: int = 64                # the notebook's IMG_SIZE
    verbatim: bool = False            # True = notebook's raw 0-255 input + kaiming on classifier
    seed: int = 682
    # optional, off by default
    augment: bool = False
    label_smoothing: float = 0.0
    adamw_onecycle: bool = False
    adamw_weight_decay: float = 0.02
    region_erase: float = 0.0


# ---- optional augmentations (from the old repo; used only when switched on) --------------
def augment(x):
    """Random flip, affine, brightness/contrast and grayscale on a float batch in [0, 1]."""
    n, device = x.shape[0], x.device
    flip = torch.rand(n, device=device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    angle = (torch.rand(n, device=device) - 0.5) * 2 * math.radians(10)
    zoom = 1 + (torch.rand(n, device=device) - 0.5) * 0.3           # 0.85 - 1.15
    shift = (torch.rand(n, 2, device=device) - 0.5) * 0.16          # +- 8% of the image
    cos, sin = torch.cos(angle) / zoom, torch.sin(angle) / zoom
    theta = torch.stack([torch.stack([cos, -sin, shift[:, 0]], 1),
                         torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    contrast = 1 + (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.4
    brightness = (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.2
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean + brightness).clamp(0, 1)
    gray = torch.rand(n, device=device) < 0.1
    return torch.where(gray[:, None, None, None], x.mean(1, keepdim=True).expand_as(x), x)


def region_erase(x, boxes, p):
    """With probability p, cover one facial region of each image with a colour or noise."""
    (n, _, h, w), device = x.shape, x.device
    which = torch.randint(boxes.shape[1], (n,), device=device)
    box = boxes[torch.arange(n, device=device), which]
    grow = 1 + torch.rand(n, device=device) * 0.5
    cx, cy = (box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2
    half = torch.maximum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]) * grow / 2
    xs = (torch.arange(w, device=device) + 0.5) / w
    ys = (torch.arange(h, device=device) + 0.5) / h
    in_x = (xs[None] - cx[:, None]).abs() <= half[:, None]
    in_y = (ys[None] - cy[:, None]).abs() <= half[:, None]
    inside = in_y[:, :, None] & in_x[:, None, :]
    inside = inside & (torch.rand(n, device=device) < p)[:, None, None]
    colour = torch.rand(n, 3, 1, 1, device=device).expand_as(x)
    noise = torch.rand_like(x)
    fill = torch.where((torch.rand(n, device=device) < 0.5)[:, None, None, None], colour, noise)
    return torch.where(inside[:, None], fill, x)


# ---- helpers ------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, x, y, batch_size=512):
    model.eval()
    loss = top1 = top5 = 0
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size], y[i:i + batch_size]
        logits = model(xb)
        loss += F.cross_entropy(logits, yb, reduction="sum").item()
        top = logits.topk(min(5, logits.shape[1]), 1).indices
        top1 += (top[:, 0] == yb).sum().item()
        top5 += (top == yb[:, None]).any(1).sum().item()
    return {"loss": loss / len(x), "top1": top1 / len(x), "top5": top5 / len(x)}


def plot_curves(history, path=None):
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
    a.plot(history["train_loss"], label="train")
    a.plot(history["val_loss"], label="val")
    a.set(title="Loss", xlabel="epoch")
    a.legend()
    b.plot(history["train_top1"], label="train top-1")
    b.plot(history["val_top1"], label="val top-1")
    b.plot(history["val_top5"], label="val top-5")
    b.set(title="Accuracy", xlabel="epoch")
    b.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def load_data(split, img_size, device, want_boxes=False):
    """Train / val / test as uint8 tensors on `device` (43k x 3 x 64 x 64 = 0.5 GB)."""
    images, labels, part = split_tensors(split, img_size)
    data = {}
    for name, which in (("train", split_mod.TRAIN), ("val", split_mod.VAL),
                        ("test", split_mod.TEST)):
        mask = part == which
        data[name] = (images[mask].to(device), labels[mask].to(device))
        if name == "train" and want_boxes:
            keys = [k for k, m in zip(split["keys"], mask.tolist()) if m]
            data["boxes"] = region_boxes(keys).to(device)
    flat = data["train"][0].float().div(255).transpose(0, 1).reshape(3, -1)
    return data, flat.mean(1).cpu(), flat.std(1).cpu()


def _atomic_save(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


# ---- training -------------------------------------------------------------------------------
def train(tc=None, cfg=None):
    """Train, resume or skip (if finished). Returns the metrics dict."""
    cfg = cfg or config.get()
    tc = tc or TrainConfig()
    if cfg.smoke:
        tc.epochs = config.SMOKE["epochs"]
    out = cfg.model_dir(tc.name)
    out.mkdir(parents=True, exist_ok=True)
    device = cfg.device
    split = split_mod.load(cfg)

    if (out / "metrics.json").exists() and not cfg.force:
        metrics = json.loads((out / "metrics.json").read_text())
        if metrics.get("split_id") == split["id"] and metrics.get("epochs") == tc.epochs:
            print(f"{out.name} already trained ({tc.epochs} epochs); set FORCE_RERUN=True to "
                  "retrain")
            print(json.dumps(metrics, indent=1))
            return metrics

    torch.manual_seed(tc.seed)
    data, mean, std = load_data(split, tc.img_size, device, tc.region_erase > 0)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = data["train"], data["val"], data["test"]
    boxes = data.get("boxes")
    class_names = split["class_names"]

    net = build_group_cnn(len(class_names), tc.verbatim)
    verify_architecture(net)
    model = CNNClassifier(net, mean, std, tc.img_size, class_names, tc.verbatim).to(device)

    steps = math.ceil(len(x_train) / tc.batch_size)
    if tc.adamw_onecycle:
        decay = [w for w in net.parameters() if w.ndim > 1]
        no_decay = [w for w in net.parameters() if w.ndim <= 1]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.adamw_weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=tc.lr)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc.lr, epochs=tc.epochs,
                                                    steps_per_epoch=steps, pct_start=0.15)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
        sched = None

    history = {k: [] for k in ("train_loss", "train_top1", "val_loss", "val_top1", "val_top5",
                               "seconds")}
    best, start_epoch = -1.0, 0
    run_config = {**asdict(tc), "split_id": split["id"], "n_train": len(x_train),
                  "n_val": len(x_val), "n_test": len(x_test), "num_classes": len(class_names),
                  "parameters": sum(w.numel() for w in net.parameters())}
    last_path = out / "last.pt"
    if last_path.exists() and not cfg.force:
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        same = {k: v for k, v in last["config"].items() if k != "epochs"} == \
               {k: v for k, v in run_config.items() if k != "epochs"}
        if not same:
            raise SystemExit(f"{last_path} was started with a different configuration:\n"
                             f"  saved: {last['config']}\n  now:   {run_config}\n"
                             "Use another name, or FORCE_RERUN=True to start over.")
        net.load_state_dict(last["state_dict"])
        opt.load_state_dict(last["optimizer"])
        if sched is not None:
            sched.load_state_dict(last["scheduler"])
        history, best, start_epoch = last["history"], last["best"], last["epoch"]
        torch.set_rng_state(last["rng_cpu"])
        if device.type == "cuda" and last.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(last["rng_cuda"])
        print(f"resuming {out.name} after epoch {start_epoch} (best val top-1 {best:.1%})")
    (out / "config.json").write_text(json.dumps(run_config, indent=1))
    print(f"{out.name}: {run_config['parameters']:,} parameters on {device} | "
          f"{len(x_train)} train / {len(x_val)} val / {len(x_test)} test, "
          f"{len(class_names)} identities, {tc.img_size}px, split {split['id']}", flush=True)

    for epoch in range(start_epoch, tc.epochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(x_train), device=device)
        tot_loss = tot_correct = seen = 0
        for i in range(0, len(perm), tc.batch_size):
            idx = perm[i:i + tc.batch_size]
            if len(idx) < 2:          # BatchNorm cannot train on a batch of one
                continue
            xb, yb = x_train[idx], y_train[idx]
            if tc.augment or boxes is not None:
                xf = xb.float().div(255)
                if boxes is not None:
                    xf = region_erase(xf, boxes[idx], tc.region_erase)
                if tc.augment:
                    xf = augment(xf)
                xb = (xf * 255).round().to(torch.uint8)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=tc.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            tot_loss += loss.item() * len(idx)
            tot_correct += (logits.argmax(1) == yb).sum().item()
            seen += len(idx)
        val = evaluate(model, x_val, y_val)
        row = {"train_loss": tot_loss / seen, "train_top1": tot_correct / seen,
               "val_loss": val["loss"], "val_top1": val["top1"], "val_top5": val["top5"],
               "seconds": time.time() - t0}
        for k, v in row.items():
            history[k].append(v)
        improved = val["top1"] > best
        if improved:
            best = val["top1"]
            save_checkpoint(out / "best.pt", model, epoch=epoch + 1, val=val,
                            split_id=split["id"], config=run_config)
        _atomic_save({"state_dict": net.state_dict(), "optimizer": opt.state_dict(),
                      "scheduler": sched.state_dict() if sched is not None else None,
                      "history": history, "best": best, "epoch": epoch + 1,
                      "config": run_config, "rng_cpu": torch.get_rng_state(),
                      "rng_cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                      "mean": mean, "std": std}, last_path)
        (out / "history.json").write_text(json.dumps(history, indent=1))
        left = (tc.epochs - epoch - 1) * sum(history["seconds"]) / len(history["seconds"])
        print(f"epoch {epoch + 1:3d}/{tc.epochs}  train loss {row['train_loss']:.3f} "
              f"top-1 {row['train_top1']:.1%} | val loss {val['loss']:.3f} "
              f"top-1 {val['top1']:.1%} top-5 {val['top5']:.1%}"
              f"{' *' if improved else '  '} | {row['seconds']:.0f}s, ~{left / 60:.0f} min left",
              flush=True)

    import matplotlib
    fig = plot_curves(history, out / "curves.png")
    matplotlib.pyplot.close(fig)
    last_model_test = evaluate(model, x_test, y_test)   # the notebook reported the last epoch
    best_model = load_checkpoint(out / "best.pt", device)
    metrics = {"split_id": split["id"], "epochs": tc.epochs, "best_epoch": best_model.meta["epoch"],
               "val": evaluate(best_model, x_val, y_val),
               "test": evaluate(best_model, x_test, y_test),
               "test_last_epoch": last_model_test}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"\nbest epoch {metrics['best_epoch']}: val top-1 {metrics['val']['top1']:.1%} | "
          f"test (no filter) top-1 {metrics['test']['top1']:.1%}, "
          f"top-5 {metrics['test']['top5']:.1%}  (last epoch: "
          f"{last_model_test['top1']:.1%})\nsaved {out / 'best.pt'}")
    return metrics
