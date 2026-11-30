"""Run the emoji-filter test suite on several models at once; results -> results/<model>.json.

Each condition (conditions.py) is applied once to the original 250x250 test images, then
every model sees the same filtered images through its own preprocessing. Per condition:

  top1, top5      closed-set identification accuracy over the split's identities
  top1_ci         95% confidence half-width of top1
  kept            of the images identified correctly with no filter, the share still correct
  coverage        mean fraction of the face outline hidden by the filter
  self_sim        mean cosine similarity between an image's embedding with and without the
                  filter (1 = the filter changed nothing as far as the model can tell)
  auc, tar        verification of a filtered probe against an unfiltered reference photo
                  (one genuine and one impostor pair per test image): AUC, and true-accept
                  rate at the threshold giving 1% false accepts on unfiltered pairs
  top1_drop       baseline top1 minus this condition's top1
  wrong_top_share of the misidentified images, the share given to the single most common wrong
                  identity (high = the filter pushes different people toward the SAME wrong
                  person, something only content-bearing occluders like emojis can do)
  wrong_top_id    that identity

New conditions are added to an existing results file; conditions already there are kept.

Progress is saved after every condition (results/<model>.partial.json), so a run cut off by
a Colab disconnect continues where it stopped.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import torch

from . import config, split as split_mod
from .conditions import CONDITIONS, GROUPS, select

ORDER = {c.name: i for i, c in enumerate(CONDITIONS)}
from .data import load_images_pil, load_records
from .occlude import key_seed, occlude
from .recognizers import load_recognizers

FAR = 0.01
N_TEST_PER_ID = 15


def test_set(split, per_identity=None):
    keys, labels = split_mod.part(split, split_mod.TEST)
    if per_identity:
        seen, keep = {}, []
        for i, l in enumerate(labels):
            seen[l] = seen.get(l, 0) + 1
            if seen[l] <= per_identity:
                keep.append(i)
        keys, labels = [keys[i] for i in keep], [labels[i] for i in keep]
    return keys, labels


def make_pairs(labels, seed):
    """For each image, the index of another image of the same person and of a different one."""
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    genuine, impostor = np.empty(len(labels), int), np.empty(len(labels), int)
    for i, l in enumerate(labels):
        same = np.flatnonzero(labels == l)
        same = same[same != i]
        genuine[i] = rng.choice(same) if len(same) else i
        impostor[i] = rng.choice(np.flatnonzero(labels != l))
    return genuine, impostor


def auc(pos, neg):
    """Probability a genuine pair scores above an impostor pair (ties count half)."""
    scores = np.concatenate([pos, neg])
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    for v in np.unique(scores[np.r_[False, np.diff(scores[order]) == 0]]):  # average ties
        ranks[scores == v] = ranks[scores == v].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def apply_condition(cond, img, record, key):
    if not cond.layers:
        return img, 0.0
    return occlude(img, record, cond.layers, cond.fill, cond.placement, key_seed(key),
                   opacity=cond.opacity)


def condition_row(cond, scores, emb, y, clean, coverage, genuine, impostor):
    top5 = scores.topk(min(5, scores.shape[1]), dim=1).indices
    correct = top5[:, 0] == y
    gen = (emb * clean["emb"][genuine]).sum(1).numpy()
    imp = (emb * clean["emb"][impostor]).sum(1).numpy()
    top1 = correct.float().mean().item()
    wrong = top5[:, 0][~correct]
    if len(wrong):
        ids, counts = wrong.unique(return_counts=True)
        wrong_top_share, wrong_top_id = counts.max().item() / len(wrong), int(ids[counts.argmax()])
    else:
        wrong_top_share, wrong_top_id = 0.0, None
    return {
        "name": cond.name, "group": cond.group, "label": cond.label,
        "top1": top1,
        "top5": (top5 == y[:, None]).any(1).float().mean().item(),
        "top1_ci": 1.96 * (top1 * (1 - top1) / len(y)) ** 0.5,
        "kept": (correct & clean["correct"]).sum().item() / max(clean["correct"].sum().item(), 1),
        "coverage": coverage,
        "self_sim": (emb * clean["emb"]).sum(1).mean().item(),
        "auc": auc(gen, imp),
        "tar": float((gen >= clean["threshold"]).mean()),
        "far": float((imp >= clean["threshold"]).mean()),
        "wrong_top_share": wrong_top_share,
        "n_wrong": int(len(wrong)),
        "wrong_top_id": wrong_top_id,
    }


def _settings(split, per_identity):
    return {"split_id": split["id"], "per_identity": per_identity}


def run(models, groups=None, per_identity=None, cfg=None):
    """Evaluate `models` on the chosen condition groups (None = core suite, "all" = core +
    ablations, or a list of group names). Conditions already in results/<model>.json are not
    redone; new ones are added to the file."""
    cfg = cfg or config.get()
    if cfg.smoke:
        per_identity = config.SMOKE["per_identity"]
    split = split_mod.load(cfg)
    conditions = select(groups)
    wanted = [c.name for c in conditions]
    settings = _settings(split, per_identity)

    todo, existing = [], {}
    for m in models:
        path = cfg.results_dir / f"{m}.json"
        if path.exists() and not cfg.force:
            old = json.loads(path.read_text())
            # rows saved before a metric was added are recomputed
            old["conditions"] = [r for r in old["conditions"] if "n_wrong" in r]
            have = {r["name"] for r in old["conditions"]}
            if {k: old.get(k) for k in settings} == settings:
                if set(wanted) <= have:
                    print(f"{m}: results already in {path}; set FORCE_RERUN=True to redo")
                    continue
                existing[m] = old["conditions"]
                print(f"{m}: adding {len(set(wanted) - have)} new conditions to {path.name}")
        todo.append(m)
    if not todo:
        return
    recs = load_recognizers(todo, split, cfg)

    records = load_records()
    keys, labels = test_set(split, per_identity)
    recs_list = [records[k] for k in keys]
    y = torch.tensor(labels)
    genuine, impostor = make_pairs(labels, split["seed"])
    print(f"{len(keys)} test images x {len(conditions)} conditions -> {todo}")
    images = load_images_pil(keys)

    rows = {m: list(existing.get(m, [])) for m in todo}
    for m in todo:  # resume partial runs
        p = cfg.results_dir / f"{m}.partial.json"
        if p.exists() and not cfg.force:
            part = json.loads(p.read_text())
            if part["settings"] == settings:
                have = {r["name"] for r in rows[m]}
                rows[m] += [r for r in part["rows"] if r["name"] not in have]
    done_everywhere = set.intersection(*[{r["name"] for r in rows[m]} for m in todo]) \
        & set(wanted)
    if done_everywhere - {"clean"}:
        print(f"resuming: {len(done_everywhere)} conditions already done")

    start = time.time()
    clean = {}
    with ThreadPoolExecutor(8) as ex:
        for n, cond in enumerate(conditions):
            if cond.name != "clean" and cond.name in done_everywhere:
                continue
            t0 = time.time()
            done = list(ex.map(lambda t: apply_condition(cond, *t), zip(images, recs_list, keys),
                               chunksize=32))
            imgs = [d[0] for d in done]
            covs = [d[1] for d in done if d[1] is not None]
            coverage = float(np.mean(covs)) if covs else 0.0
            outputs = {}
            for rec in recs:
                outputs.update(rec.predict_images(imgs, recs_list))
            for m in todo:
                scores, emb = outputs[m]
                if cond.name == "clean":
                    correct = scores.argmax(1) == y
                    impostor_sims = (emb * emb[impostor]).sum(1).numpy()
                    clean[m] = {"emb": emb, "correct": correct,
                                "threshold": float(np.quantile(impostor_sims, 1 - FAR))}
                if any(r["name"] == cond.name for r in rows[m]):
                    continue
                rows[m].append(condition_row(cond, scores, emb, y, clean[m], coverage,
                                             genuine, impostor))
                (cfg.results_dir / f"{m}.partial.json").write_text(
                    json.dumps({"settings": settings, "rows": rows[m]}))
            print(f"  [{n + 1}/{len(conditions)}] {cond.label:40s} "
                  + "  ".join(f"{m} {next(r for r in rows[m] if r['name'] == cond.name)['top1']:.3f}"
                              for m in todo)
                  + f"  ({time.time() - t0:.0f}s)", flush=True)

    paths = []
    for rec in recs:
        for m in rec.names:
            rs = sorted(rows[m], key=lambda r: ORDER.get(r["name"], len(ORDER)))
            base = rs[0]
            for r in rs:
                r["top1_drop"] = base["top1"] - r["top1"]
            out = {"model": m, "kind": rec.kind, "note": rec.note, **settings,
                   "num_classes": len(split["class_names"]), "n_images": len(keys),
                   "input_size": rec.input_size,
                   "date": datetime.now().isoformat(timespec="seconds"),
                   "seconds": round(time.time() - start, 1), "conditions": rs}
            path = cfg.results_dir / f"{m}.json"
            path.write_text(json.dumps(out, indent=1))
            (cfg.results_dir / f"{m}.partial.json").unlink(missing_ok=True)
            print(format_table(out))
            print(f"saved {path}\n")
            paths.append(path)
    return paths


def load_results(cfg=None):
    """{model name: results dict} for every file in results/."""
    cfg = cfg or config.get()
    return {p.stem: json.loads(p.read_text())
            for p in sorted(cfg.results_dir.glob("*.json")) if not p.stem.endswith(".partial")}


def format_table(results, columns=("top1", "top5", "kept", "coverage", "self_sim", "auc", "tar")):
    lines = [f"{results['model']}: {results['n_images']} test images, "
             f"{results['num_classes']} identities, split {results['split_id']}"]
    if results.get("note"):
        lines.append(f"  ({results['note']})")
    lines.append(f"{'condition':28s}" + "".join(f"{c:>10s}" for c in columns))
    group = None
    for row in results["conditions"]:
        if row["group"] != group:
            group = row["group"]
            lines.append(f"-- {GROUPS[group]}")
        lines.append(f"{row['name']:28s}" + "".join(f"{row[c]:10.3f}" for c in columns))
    return "\n".join(lines)
