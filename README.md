# CS682 Emoji Occlusion

How much do emoji "filters" (sunglasses, a cartoon nose, a face-sized emoji) hurt face
recognition? We paste Apple emojis on exact facial regions of CASIA-WebFace test photos and
measure the damage to our group's two recognizers:

| Model | What it is | How it names a face |
|---|---|---|
| `custom_cnn` | The group's ResNet-style CNN (`lindsay_original/`), trained from scratch | Softmax over 299 identities |
| `facenet_centroid` | Pretrained FaceNet (Inception-ResNet-v1), frozen | Nearest identity centre (mean of 20 training photos) |
| `facenet_cosine` | The same frozen FaceNet + the cosine classifier head from `henry_original/`, retrained | Cosine head over 299 identities |

Everything runs in Google Colab. The notebooks are short. The logic lives in the `facefilter/`
package, which each notebook gets with `git clone`.

## One-time setup

1. **Drive folder.** Upload the `CS682-FaceFilter/` folder (from `drive_upload/`, prepared
   locally) to the top level of *My Drive*. If someone shared it with you, right-click it →
   *Organize → Add shortcut* → *My Drive*. You need **Editor** access, because the notebooks
   write models and results into it. Layout:

   ```
   CS682-FaceFilter/
     data/casia-webface-crop.zip   1.7 GB, contains CASIA-WebFace_crop/<identity>_<n>.jpg (100,856)
     data/casia_coords.json.gz     landmarks, region boxes, pose, quality flags
     data/casia_flags.csv          the flagged images, for reading
     data/casia_split.json         train / val / test split (also in this repo)
     weights/facenet_keras.h5      pretrained FaceNet weights
     models/  cache/  results/     filled in by the notebooks
   ```
2. **Repo access.** The notebooks clone `REPO_URL` (set in their first cell). If the repo is
   private, make it public or use a URL with a GitHub token.
3. **GPU.** In each notebook: *Runtime → Change runtime type → T4 GPU*.

## Running

Open a notebook → *Runtime → Run all*. Each one mounts Drive, clones the code and installs the
small pinned requirements. Every expensive step is skipped if its output already exists on
Drive, so running all again only does what's missing. To redo a step, set `FORCE_RERUN = True`
in the first cell. For a quick end-to-end check (20 identities, 2 epochs, 2 test images per
identity), set `SMOKE_TEST = True`. Its outputs go to `models/smoke_*` and `results/smoke/`,
so they never overwrite real runs.

| Notebook | Does | T4 time (estimate) |
|---|---|---|
| `00_setup_and_data` | unzip images to `/content`, check coords, load split, show sample filters | 3–5 min |
| `01_train_custom_cnn` | train the group CNN; `last.pt` saved every epoch, resumes after a disconnect | ~50–60 min (50 epochs) |
| `02_facenet_setup` | embed the split once, build `facenet_centroid`, train `facenet_cosine` | ~10 min first time |
| `03_evaluate_emoji_suite` | 42 conditions × chosen models → `results/<model>.json`; resumes after a disconnect | ~30–45 min, all 3 models |
| `04_results` | quick tables and plots, saved to `results/figures/` | < 1 min |
| `05_ablation_studies` | colour / shape / opacity conditions; trains `custom_cnn_erase` and runs it through everything | ~90 min |
| `06_figures` | poster and paper figures (PNG + PDF) and tables (CSV + LaTeX) | 1–2 min |

Order: 00 → 01 and 02 (either order) → 03 → 04, then 05 → 06. The T4 times are estimates.
The pipeline, ablations and figures were tested end to end on CPU in smoke mode, not yet
on a T4.

## Architecture verification

Each notebook asserts these numbers before using a model:

| Model | This repo | Group notebook |
|---|---|---|
| Group CNN, 299 identities | **3,420,555** parameters; 16 Conv2d, 16 BatchNorm2d, 4 ResNetBlock, 4 Dropout2d(0.25), 4 MaxPool, Linear(1024→512) + BN1d + Dropout(0.5) + Linear(512→299) | **3,420,555** (computed by running `BaselinePytorch.ipynb`'s model cell; the notebook doesn't print it) |
| FaceNet backbone | **22,808,144** (Keras count) | **22,808,144** (printed in `FaceNet_Reproducible_Experiments.ipynb`) |
| FaceNet cosine head, 299 identities | **38,272** | **38,272** (printed there) |

### Group CNN: what changed and why

The layers are pasted verbatim from the notebook into [facefilter/models/group_cnn.py](facefilter/models/group_cnn.py).
Two fixes are on by default. Neither changes a layer or the parameter count, and
`TrainConfig(verbatim=True)` restores the notebook's behaviour exactly:

| Notebook | Here | Why |
|---|---|---|
| Kaiming init on every Linear layer, including the final classifier | PyTorch default init on the final classifier only | Kaiming's gain is meant for layers followed by a ReLU; the classifier has none. Measured first-batch loss: 6.68 → 5.85 (ideal ln 299 = 5.70; the notebook logged 6.66) |
| Raw 0–255 pixels as input | Scaled to [0, 1], normalized by the training mean/std | Standard conditioning. Small effect here, because BatchNorm follows the first conv |

Recipe (unchanged from the notebook): Adam, lr 1e-3, weight decay 1e-3, batch 256, 50 epochs
(the notebook's training call used 50; its config cell says 30), no augmentation, no label
smoothing, 64×64 bilinear input.

Pipeline changes needed to retrain on the shared split (the training math is unchanged):
* the old repo's quality-filtered split replaces the notebook's random split (same 299 identities, same order);
* `last.pt` is saved every epoch, with resume;
* `best.pt` (best validation top-1) is what gets evaluated. The test score of the last epoch is also reported.

**Optional training flags, all off by default** (in notebook 01's `TrainConfig`; ideas from
the old local repo). Give each variant its own `name`:

| Flag | Effect | Why you might try it |
|---|---|---|
| `augment=True` | random flip, ±10° rotation, ±15% zoom, ±8% shift, brightness/contrast, 10% grayscale | the notebook's train accuracy ran ~25 points above validation |
| `label_smoothing=0.1` | softened targets | the group's earlier label-smoothed run reached 73% vs 67% |
| `adamw_onecycle=True` | AdamW (weight decay 0.02, none on BN/biases) + one-cycle LR schedule | usually trains faster and more stably |
| `region_erase=0.5` | blanks an eye/nose/mouth box with a colour or noise in half the training images | an occlusion-robust "defended" model that never sees an emoji |

### FaceNet: weights, preprocessing, scoring

* **Weights.** Henry's notebook loads `facenet_reconstructed.keras` with TensorFlow. That
  file was rebuilt from the Kaggle `facenet_keras.h5`, which holds exactly the same
  22,808,144 weights. Current Keras can't open the 2018 `.h5` file, so
  [facefilter/models/facenet.py](facefilter/models/facenet.py) rebuilds the network in PyTorch
  from the layer graph stored in it. No TensorFlow is needed. The backbone stays frozen;
  training 22.8M weights on ~43k images would do far worse than the pretrained network.
* **Preprocessing** was chosen on the **validation set** (2,990 images, nearest centre of 20
  training photos per identity), never on test:

  | Input | Val top-1 |
  |---|---|
  | whole 250 px image, bicubic, flip-averaged (Henry's) | 95.5% |
  | 1.3× face crop, no flip (old repo) | 95.0% |
  | 1.0× / **1.1×** / 1.2× face crop, bicubic, flip-averaged | 95.9% / **96.3%** / 96.2% |
  | 1.5× / 1.7× face crop | 92.2% / 81.7% (the crop runs off the image and gets padded black) |
  | resize filter: bicubic vs bilinear vs Lanczos vs box | < 0.2 points apart |

  Default: a square crop of **1.1×** the landmark face box (located on the unfiltered image,
  so an emoji never moves the crop), bicubic resize to 160 px, per-image prewhitening, and the
  average of the image's and its mirror's L2-normalized embeddings (Henry's flip-averaging).
  Notebook 02 has an optional cell that re-runs the comparison.
* **Scoring.** `facenet_centroid`: each identity's centre is the mean embedding of 20 of its
  unfiltered training photos (as in the old repo). `facenet_cosine`: Henry's cosine head (Adam
  1e-3, ≤ 100 epochs, patience 10, best validation epoch kept), retrained on all ~43k training
  embeddings of our split. Both use the same embedding, so their `self_sim`/`auc`/`tar` are identical.
  FaceNet's own training data (MS-Celeb-1M) likely overlaps CASIA's celebrities, so treat it as
  an upper reference rather than a fair fight with the small CNN.

## The split

Deterministic (seed 682), id `46d584d39c`. It covers the 299 identities with ≥ 100 images,
the same identities as both group notebooks.

| Part | Images | Per identity | Which images |
|---|---|---|---|
| train | 42,838 | 57–250 (median 128) | detected face, no geometry flag; blur, grayscale and extreme poses stay in |
| val | 2,990 | 10 | no quality flag at all |
| test | 4,485 | 15 | no quality flag at all |

Test and val images have trustworthy landmarks, so a drop in accuracy comes from the
occlusion rather than a misplaced emoji. Near-duplicates (difference hash ≤ 4 bits; 4,277
images) are removed before splitting, so no copy of a test photo is in train. Equal test
counts make top-1 equal to class-balanced accuracy. Every trained model stores the split id,
and the test suite refuses to score a model trained on a different split.

## The emoji test suite

Each condition is applied to the original 250 px test image, then each model preprocesses it
its own way (the CNN resizes the whole image to 64 px; FaceNet crops the face).

| Group | Conditions | Question |
|---|---|---|
| `baseline` | no filter | reference accuracy |
| `single` (7) | each emoji on its own region (sunglasses, eyes, nose, mouth, tongue, grin, exploding head) | which feature matters most? |
| `scale` (14) | sunglasses/eyes/nose/mouth at ×0.75/×1.25/×1.5; face emoji at ×0.5/×0.75 | how much margin does a filter need? |
| `combo` (5) | sunglasses+mouth, sunglasses+nose, nose+mouth, all three, eyes+nose+mouth | do filters add up? |
| `fill` (12) | the same silhouette filled black / the image's mean colour / blurred | is it the missing pixels or the emoji's new content? |
| `placement` (3) | the same emoji and size at a random spot | does covering *that feature* matter? |

| Metric | Meaning |
|---|---|
| `top1`, `top5`, `top1_ci` | identification accuracy over the 299 identities, and its 95% half-width |
| `kept` | of the faces identified correctly without a filter, the share still correct |
| `coverage` | mean share of the face outline hidden |
| `self_sim` | cosine similarity between an image's embedding with and without the filter |
| `auc`, `tar` | verification of a filtered probe against an unfiltered photo (one genuine and one impostor pair per image): AUC, and true-accept rate at 1% false accepts |

To add an emoji: drop a transparent PNG named `<region>_<name>.png` into
`assets/emoji_apple/` and add it to `EMOJIS` in [facefilter/conditions.py](facefilter/conditions.py).

## Ablation studies (notebook 05)

These answer the question "why emojis and not solid masks?"

| Study | Conditions | Question |
|---|---|---|
| 1. Emoji vs solid mask | core `fill` + `placement` groups (nothing new) | does an emoji hurt more than a black / mean / blurred patch of exactly the same shape? does it matter that it covers *that feature*? |
| 2a. Colour (`colour`, 4) | ❤️ 💜 💙 🖤 hearts, one on each eye | same shape and size, only the colour changes. The black heart links to the black solid-mask control |
| 2b. Shape (`shape`, 4) | red ❤️ 🔴 🟥 🔺 on each eye, scaled to the **same area** (square ×0.76, circle ×0.86, triangle ×1.57) | only the shape changes; the measured face coverage is reported to show the match |
| 3. Opacity (`opacity`, 6) | 😎 and 😀 at 25 / 50 / 75% opacity (100% = `single`) | can a model see the face through a see-through filter? |
| 4. Solid-mask training | `custom_cnn_erase` = the same CNN trained with `region_erase=0.5` (random flat-colour / noise blocks over the eyes, nose or mouth; never an emoji) | does robustness to solid occlusion carry over to emojis? |

Every condition also records `wrong_top_share`: of the misidentified faces, the share given
to the single most common wrong identity. A high value means the filter pushes different
people toward the same wrong person, which only content-bearing occluders like emojis can do.
It is only plotted when based on at least 1% of the test images (5 minimum).

`evaluate.run(models, groups)` takes `None` (the 42 core conditions), `"all"` (core +
ablations, 56) or a list of group names. New conditions are added to the existing
`results/<model>.json`; conditions already there are not recomputed.

The ablation emojis are Apple emoji artwork rendered from macOS's emoji font by
[scripts/make_ablation_emojis.py](scripts/make_ablation_emojis.py) (Mac only; the PNGs are
committed). Apple's emoji are copyrighted: fine for the class poster and report, but don't
redistribute the PNGs.

## Figures (notebook 06)

`figures.make_poster()` and `figures.make_paper()` write to `results/figures/poster/` and
`results/figures/paper/` (PNG at 200 dpi for the poster, PDF for LaTeX). Each model keeps
one colour and marker in every figure. Figures whose results don't exist yet are skipped
with a message.

| Poster (large type) | Shows |
|---|---|
| `1_examples` | the filters on one test face |
| `2_emoji_vs_solid_mask` | accuracy lost: emoji vs black / mean / blurred patch of the same shape vs random spot |
| `3_colour_and_shape` | heart colours; red shapes at equal area |
| `4_solid_mask_training` | plain CNN vs solid-mask-trained CNN on emoji and solid conditions |
| `5_coverage` | accuracy lost vs share of the face covered |

| Paper | Shows |
|---|---|
| `fig01_examples` | 18 example conditions |
| `fig02_training` | CNN (and solid-mask CNN) and FaceNet-head training curves |
| `fig03_single_region` | which facial feature matters most (with 95% CIs) |
| `fig04_scale` | accuracy vs emoji size, per feature |
| `fig05_combinations` | do filters add up? observed vs independent-effects prediction |
| `fig06_emoji_vs_solid_mask` | as on the poster |
| `fig07_placement` | on the feature vs random spot |
| `fig08_colour_and_shape` | as on the poster |
| `fig09_colour_embedding` | heart colour: accuracy and embedding similarity |
| `fig10_opacity` | accuracy vs opacity |
| `fig11_solid_mask_training`, `fig12_..._groups` | solid-mask training: per condition and per group |
| `fig13_coverage` | accuracy lost vs face covered, with linear fits |
| `fig14_wrong_identity` | do filters collapse faces onto one wrong person? |
| `figA1/A2_heatmap_*` | appendix: top-1 and AUC for every condition × model |
| `tables/` | clean accuracy, mean drop per group, ablations, all conditions (CSV + `.tex`) |

## Landmarks

`data/casia_coords.json.gz` was made with MediaPipe FaceLandmarker (`assets/face_landmarker.task`).
Notebook 00 uses it as is. Re-running MediaPipe is an optional cell (`RUN_MEDIAPIPE = True`,
~30–60 min); `mediapipe==1.1.0` ships a generic wheel that installs on Colab's Python. Quality
flags (`no_face`, `multiple_faces`, `off_centre`, `small_face`, `cut_off`, `extreme_pose`,
`blurry`, `dark`, `overexposed`, `low_contrast`, `grayscale`, `bad_landmarks`) are described in
[facefilter/extract.py](facefilter/extract.py).

## Layout

```
facefilter/
  config.py          DRIVE_ROOT → every path; SMOKE_TEST / FORCE_RERUN
  data.py            zip → /content, image loading, tensor cache
  extract.py         coords (precomputed by default; MediaPipe optional)
  split.py           the split
  models/group_cnn.py   the group CNN (verbatim) + verification
  models/facenet.py     FaceNet from facenet_keras.h5 + preprocessing
  facenet_head.py    embeddings cache, centroids, Henry's cosine head
  train.py           CNN training, checkpoints, resume
  conditions.py, occlude.py, recognizers.py, evaluate.py   the test suite
  report.py          quick tables and plots (notebook 04)
  figures.py         poster / paper figures and tables (notebook 06)
notebooks/           00–06
scripts/             make_ablation_emojis.py (renders the ablation emojis; Mac only)
assets/              emoji PNGs, face_landmarker.task
data/casia_split.json  committed copy of the split
lindsay_original/, henry_original/   the group members' notebooks, unchanged
```

Ported from an earlier local version of this project (CS682-FaceFilterTest), minus its UI and
Mac-specific code.
