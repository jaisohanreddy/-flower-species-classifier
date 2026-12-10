# Stage 4 protocol (revision r2)

Frozen 2026-12-10, before any Stage 4 model was trained.

**Question:** does adding an explicit "other flower" class (outlier exposure) improve unknown-flower rejection compared with a five-class model trained the same way?

A machine-readable copy of the rules is in `stage4_protocol_r2.json`.

## 1. Data (manifest r2)

| File | Contents |
|---|---|
| `stage4_manifest_r2.csv` | One row per image: path, SHA-256, source, role, label, class, species |
| `stage4_manifest_r2.json` | Seeds, species lists, changes from r1, small-species flags, checks (all passed), checksums |
| `diagnostic_split_r2.csv` | The 373 Oxford images of supported species: near-duplicate group, assignment, checksum |
| `build_stage4_manifest_r2.py` | Derives r2 from r1 (r1 is unchanged and checksum-verified) |

**Changes from r1:**
1. **`bolero deep blue` is excluded** (40 images, previously `other_val`). Oxford 102 files hold numeric labels only (`imagelabels.mat`, class 45). The species name comes from an external mapping and is flagged `unverified_name` in eligibility v6. Nothing in the dataset confirms it, so the species is used nowhere. `other_val` now has 9 species.
2. **The 373 Oxford images of supported species are split**, seed 20261212:

   | Species (Kaggle class) | `diagnostic_permanent` | `variant_b_pool` |
   |---|---|---|
   | Common dandelion (dandelion) | 46 | 46 |
   | Oxeye daisy (daisy) | 25 | 24 |
   | Rose (rose) | 85 | 86 |
   | Sunflower (sunflower) | 30 | 31 |
   | **Total** | **186** | **187** |

   Five internal pairs (P00070, P00104, P00225, P01114, P38071; 10 images) each stay on one side. A pair is grouped if it meets the near-duplicate rule (exact match, pHash ≤ 6 or cosine ≥ 0.90), or if the duplicate scan flagged it as a candidate pair of the same species.

**Roles and boundaries**

| Role | Images | Species | Use |
|---|---|---|---|
| `known_train` | 2,982 | 5 classes | Fit, both variants |
| `other_train` | 1,947 | 28 | Fit, specialist6 only |
| `known_val` | 646 | 5 classes | Early stopping; operating-threshold calibration |
| `other_val` | 611 | 9 | Early stopping (specialist6); validation reporting |
| `unknown_val` | 1,628 | 21 | Operating-point / method selection only |
| `known_test` | 647 | 5 classes | Final evaluation; Kaggle side of the source-bias check |
| `other_test` | 665 | 10 | **Fresh species; specialist-only final evaluation.** The Stage 3 gate was trained on these species as flowers, so gate or end-to-end results on them would be optimistic |
| `unknown_test` | 1,383 | 20 | **Previously used once in Stage 3; not an untouched independent test.** Secondary result, labelled as its second use. The only set used for end-to-end gate results |
| `diagnostic_permanent` | 186 | 4 | **Untouched.** Source-bias check and final reporting only. Never used for training, augmentation fitting, validation, early stopping, threshold calibration or model selection |
| `variant_b_pool` | 187 | 4 | Unused unless variant A fails the source-bias check |
| `hard_negative_reserved` | 645 | 9 look-alikes | Unused; separate hard-negative experiment |

**Small species (under 50 images); results for these are imprecise:**
- `other_val`: bromelia 20, king protea 48, yellow iris 49;
- `other_test`: poinsettia 23, canterbury bells 40, toad lily 41.

**Inherited label flags (unchanged):** two Stage 3 species also carry `unverified_name` in eligibility v6. They are `cape flower` (`unknown_val`, 108 images) and `cautleya spicata` (`unknown_test`, 50 images). They are kept as they are so that Stage 3 and Stage 4 results stay comparable; see Open questions.

## 2. Models
Script: `train_stage4.py`, which supersedes `train_specialist6.py`. The older script reads the r1 manifest and must not be used.

| | `specialist6` (variant A) | `control5` (matched control) |
|---|---|---|
| Classes | daisy, dandelion, rose, sunflower, tulip, other | Same five, in `classes.json` order |
| Fit | `known_train` + `other_train` (4,929) | `known_train` (2,982), **same images** |
| Early stopping | `known_val` + `other_val` (1,257) | `known_val` (646), **same known images** |
| Class weights (balanced) | Known 1.13–1.63, other 0.42 | 0.82–1.18 |

**Shared by both variants:**
- seeds 42, 43 and 44;
- the baseline recipe: frozen ImageNet MobileNetV2 with a new head (Adam 1e-3, up to 30 epochs), then fine-tuning from `block_14_expand` with BatchNorm frozen (Adam 1e-5, up to 20 epochs);
- early stopping on validation loss, patience 5, best weights restored;
- 128×128 input;
- the baseline augmentation layers, seeded per run.

**Differences that can't be avoided:**
- the size of the output layer;
- the extra "other" training data in specialist6;
- specialist6's early-stopping set also contains `other_val`, because the control has no "other" class;
- class weights are computed from each variant's own counts;
- steps per epoch differ, because the training sets differ in size;
- TensorFlow is not fully deterministic, so a repeated seed may not reproduce a run bit for bit.

The original `flower_mobilenet_finetuned.keras` (3,021 training images, no class weights, one seed) is reference only. `control5` is the comparison.

## 3. Source-bias check (predeclared)

**Status:** these thresholds were set by the project before training. **They are not established scientific standards**; no published cut-off exists for this check. Their only role is a pre-registered go/no-go decision for variant B. They must not change after any model result is seen.

- **Applies to:** `specialist6`, for each of the three seeds.
- **Oxford side:** the `diagnostic_permanent` images (186).
- **Kaggle side:** `known_test` images of the matching class.
- **Species matching:** only matching species are compared (oxeye daisy ↔ daisy, common dandelion ↔ dandelion, rose ↔ rose, sunflower ↔ sunflower). Tulip is left out because there are no Oxford tulips.

**Metrics, computed per species:**
1. **Other-rate difference:** the share of Oxford images predicted as `other` (top class) minus the share of matching Kaggle images predicted as `other`, in percentage points.
2. **Mean other-probability difference:** the mean P(other) on Oxford images minus the mean P(other) on matching Kaggle images.

**Aggregation:**
- **Overall:** the unweighted mean of the four per-species differences. This stops rose, the largest group, from dominating.
- **Seeds:** each seed is reported; the decision uses the mean of the three per-seed overall values.

**Failure rule:** variant A **fails** if the overall other-rate difference is **> 10 percentage points**, **or** the overall mean other-probability difference is **> 0.10**.

- **Per-species results:** reported with Wilson 95% intervals and flagged when above a threshold. They don't decide failure on their own, because each species has only 25–86 Oxford images.
- **If variant A fails:** variant B (adding `variant_b_pool` as Oxford examples of the known classes) may be proposed for separate approval.
- **If variant A passes:** `variant_b_pool` stays unused.
- **Control model:** `control5` has no `other` class. Its rejection rate on the same images is reported for information only and isn't part of the rule.

## 4. Planned comparison (evaluation script not yet written)
- **Operating point:** each variant is calibrated to 5% known-flower false rejection on `known_val`.
  - `control5` score: entropy (the Stage 3 method).
  - `specialist6` score: P(other); its plain top-class decision is reported as well.
- **Primary result:** unknown-flower rejection on `other_test` (specialist only), with known-flower false rejection and species accuracy among accepted images on `known_test`.
- **Secondary results:** `unknown_test` (its second use), including the end-to-end result through the gate.
- **Seeds:** results are reported per seed and as mean and range over the three seeds.
- **Statistics:** paired comparisons on the same images (McNemar's test for known flowers, bootstrap resampling by species for unknown species).
- **Selection:** any choice between variants or operating points uses validation roles only.
- **Test runs:** each model is evaluated on test roles once.

## 5. Open questions
1. **Inherited `unverified_name` flags** on `cape flower` (`unknown_val`) and `cautleya spicata` (`unknown_test`): keep them for comparability with Stage 3 (the current choice), or exclude them in both stages?
2. **Source-bias statistics:** image statistics already show strong source cues (see `source_bias_report.json`). This check measures how far a trained model relies on them; it doesn't remove them.
