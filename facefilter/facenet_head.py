"""The two ways FaceNet names a face, both built on the frozen pretrained backbone:

facenet_centroid  Each identity's centre is the mean embedding of 20 of its unfiltered
                  training photos; a face goes to the nearest centre (cosine). No training.
facenet_cosine    Henry's primary method: a cosine classifier (299 x 128 weights, scale 16,
                  no bias; 38,272 parameters) trained on the embeddings of every training
                  image. Adam 1e-3, up to 100 epochs, early stopping after 10 epochs without
                  a better validation top-1, best epoch kept. Code below follows his notebook.

Clean embeddings of the whole split are computed once and cached on Drive (cache/).
"""
import json
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from . import config, split as split_mod
from .data import load_images_pil, load_records
from .models import facenet as fn

GALLERY_PER_ID = 20
HEAD_BATCH = 256
MAX_EPOCHS = 100
PATIENCE = 10


# ---- embeddings ------------------------------------------------------------------------------
def embed_keys(net, keys, prep, device, batch=256, verbose=True):
    records = load_records()
    out = []
    t0 = time.time()
    for i in range(0, len(keys), batch):
        ks = keys[i:i + batch]
        arr = np.stack([fn.preprocess(im, records[k], prep)
                        for im, k in zip(load_images_pil(ks), ks)])
        out.append(fn.embed(net, torch.from_numpy(arr), prep, device))
        if verbose and (i // batch) % 20 == 0:
            done = i + len(ks)
            print(f"  {done:,}/{len(keys):,} images  "
                  f"eta {(len(keys) - done) * (time.time() - t0) / done / 60:.1f} min", flush=True)
    return torch.cat(out)


def split_embeddings(net, split, prep=fn.DEFAULT_PREP, cfg=None):
    """Clean embeddings of every image of the split: {emb, labels, part}. Cached on Drive."""
    cfg = cfg or config.get()
    path = cfg.cache_dir / f"facenet_emb_{split['id']}_{prep.key}.pt"
    if path.exists() and not cfg.force:
        cached = torch.load(path)
        assert cached["keys_hash"] == hash_keys(split["keys"]), "cache/split mismatch"
        print(f"loaded cached embeddings {path.name}")
        return cached
    print(f"embedding {len(split['keys']):,} images with FaceNet ({prep.key})...")
    out = {"emb": embed_keys(net, split["keys"], prep, cfg.device),
           "labels": torch.tensor(split["labels"]), "part": torch.tensor(split["split"]),
           "keys_hash": hash_keys(split["keys"]), "prep": prep.to_dict()}
    tmp = path.with_name(path.name + ".tmp")
    torch.save(out, tmp)
    tmp.replace(path)
    return out


def hash_keys(keys):
    import hashlib
    return hashlib.sha1("\n".join(keys).encode()).hexdigest()[:12]


# ---- nearest centre --------------------------------------------------------------------------
def gallery_indices(labels, num_classes, seed):
    """20 training images per identity, chosen deterministically (as in the old repo)."""
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    chosen = []
    for c in range(num_classes):
        chosen += list(rng.permutation(np.flatnonzero(labels == c))[:GALLERY_PER_ID])
    return chosen


def build_centroids(emb, split, prep, cfg=None):
    cfg = cfg or config.get()
    out_dir = cfg.model_dir("facenet_centroid")
    path = out_dir / "centres.pt"
    if path.exists() and not cfg.force:
        ck = torch.load(path)
        if ck["split_id"] == split["id"] and ck["prep"] == prep.to_dict():
            print(f"loaded {path}")
            return ck
    train = emb["part"] == split_mod.TRAIN
    e, y = emb["emb"][train], emb["labels"][train]
    n = len(split["class_names"])
    idx = torch.tensor(gallery_indices(y.numpy(), n, split["seed"]))
    centres = F.normalize(torch.stack([e[idx][y[idx] == c].mean(0) for c in range(n)]), dim=1)
    ck = {"centres": centres, "split_id": split["id"], "prep": prep.to_dict(),
          "class_names": split["class_names"], "gallery_per_id": GALLERY_PER_ID}
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ck, path)
    val = emb["part"] == split_mod.VAL
    print(f"centroid model: val top-1 {score(emb['emb'][val] @ centres.T, emb['labels'][val])}")
    return ck


def score(scores, y):
    top = scores.topk(min(5, scores.shape[1]), 1).indices
    return {"top1": (top[:, 0] == y).float().mean().item(),
            "top5": (top == y[:, None]).any(1).float().mean().item()}


# ---- Henry's cosine head (from henry_original/FaceNet_Reproducible_Experiments.ipynb) --------
class CosineClassifier(nn.Module):
    def __init__(self,input_dim=128,num_classes=299,scale=16.0):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(num_classes,input_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale=float(scale)
    def forward(self,x):
        return self.scale*F.linear(F.normalize(x,p=2,dim=1),F.normalize(self.weight,p=2,dim=1))


HENRY_HEAD_PARAMS = 38_272   # printed in Henry's notebook (299 x 128)


@torch.no_grad()
def evaluate(model,loader,device,criterion=None):
    if criterion is None: criterion=nn.CrossEntropyLoss()
    model.eval();total=0;loss_sum=0.;correct1=0;correct5=0
    for xb,yb in loader:
        xb,yb=xb.to(device),yb.to(device)
        logits=model(xb)
        n=len(yb);total+=n;loss_sum+=criterion(logits,yb).item()*n
        preds=logits.topk(min(5,logits.shape[1]),dim=1).indices
        correct1+=(preds[:,0]==yb).sum().item()
        correct5+=(preds==yb[:,None]).any(dim=1).sum().item()
    return {'loss':loss_sum/total,'top1':correct1/total,'top5':correct5/total}


def train_classifier(model, train_loader, val_loader, device, lr=1e-3, epochs=MAX_EPOCHS,
                     patience=PATIENCE):
    criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    history=[];best_score=-1.;best_state=None;best_epoch=None;stale=0
    for epoch in range(1,epochs+1):
        model.train()
        for xb,yb in train_loader:
            xb,yb=xb.to(device),yb.to(device)
            optimizer.zero_grad()
            loss=criterion(model(xb),yb)
            loss.backward();optimizer.step()
        tr=evaluate(model,train_loader,device,criterion)
        va=evaluate(model,val_loader,device,criterion)
        history.append({'epoch':epoch,**{f'train_{k}':v for k,v in tr.items()},
                        **{f'val_{k}':v for k,v in va.items()}})
        print(f'Epoch {epoch:3d} | Train Top-1 {tr["top1"]:.4f} | Val Top-1 {va["top1"]:.4f} | Val Top-5 {va["top5"]:.4f}')
        if va['top1']>best_score:
            best_score=va['top1'];best_state=deepcopy(model.state_dict());best_epoch=epoch;stale=0
        else: stale+=1
        if stale>=patience:
            print('Early stopping');break
    model.load_state_dict(best_state)
    print('Best epoch:',best_epoch,'Validation Top-1:',round(best_score,4))
    return model,history,best_epoch


def train_cosine_head(emb, split, prep, cfg=None, epochs=MAX_EPOCHS):
    """Train (or load) the cosine head on the training embeddings; saves models/facenet_cosine/."""
    cfg = cfg or config.get()
    out_dir = cfg.model_dir("facenet_cosine")
    path = out_dir / "head.pt"
    n = len(split["class_names"])
    if path.exists() and not cfg.force:
        ck = torch.load(path)
        if ck["split_id"] == split["id"] and ck["prep"] == prep.to_dict():
            print(f"loaded {path} (best epoch {ck['best_epoch']}, val {ck['val']})")
            return ck
    params = sum(p.numel() for p in CosineClassifier(128, 299, 16.).parameters())
    print(f"cosine head parameters (299 classes): this repo {params:,} | Henry's notebook "
          f"{HENRY_HEAD_PARAMS:,}")
    assert params == HENRY_HEAD_PARAMS

    def loader(which, shuffle=False):
        m = emb["part"] == which
        return DataLoader(TensorDataset(emb["emb"][m].float(), emb["labels"][m].long()),
                          batch_size=HEAD_BATCH, shuffle=shuffle)

    torch.manual_seed(split["seed"])
    model = CosineClassifier(128, n, 16.).to(cfg.device)
    tr, va, te = loader(split_mod.TRAIN, True), loader(split_mod.VAL), loader(split_mod.TEST)
    model, history, best_epoch = train_classifier(model, tr, va, cfg.device, epochs=epochs)
    ck = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
          "num_classes": n, "split_id": split["id"], "prep": prep.to_dict(),
          "class_names": split["class_names"], "best_epoch": best_epoch,
          "val": evaluate(model, va, cfg.device), "test": evaluate(model, te, cfg.device),
          "history": history}
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ck, path)
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    (out_dir / "metrics.json").write_text(json.dumps(
        {"val": ck["val"], "test": ck["test"], "best_epoch": best_epoch}, indent=1))
    print(f"cosine head: val {ck['val']}\n  test (no filter) {ck['test']}")
    return ck


def load_head(ck, device):
    model = CosineClassifier(128, ck["num_classes"], 16.)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()
