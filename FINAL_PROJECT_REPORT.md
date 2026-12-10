# Flower Species Classifier: final project report

**Goal:** a system that recognises five flower species (daisy, dandelion, rose, sunflower, tulip). It should also say "not a flower" for other objects, and "unknown flower" for flower species it was not built for.

**Stages:**
1. A five-class classifier, comparing CNNs trained from scratch with MobileNetV2 transfer learning.
2. A binary **flower gate** that rejects non-flower images.
3. **Stage 3:** unknown-flower rejection, using the five-class classifier's outputs.
4. **Stage 4:** a six-class classifier with an explicit "other flower" class (outlier exposure), compared with a matched five-class control over three seeds.

Every number below comes from a saved results file, listed in section 8.

---

## 1. Data

| Source | Images | Role |
|---|---|---|
| Kaggle Flowers Recognition (A. Mamaev) | 4,317 | The five supported species. Stratified 70/15/15 split, seed 42: 3,021 / 648 / 648 |
| Oxford 102 Flowers (Nilsback & Zisserman, 2008) | 8,189 | Unsupported flower species, split **by species** into training, validation and test groups |
| Caltech-256 (Griffin, Holub & Perona, 2007) | 9,814 candidates | Non-flower images for the gate, split **by category** |

**Oxford species roles:**
- 57 species are reserved for training "other" or the gate, 21 for validation and 20 for test.
- 4 Oxford species that are also supported classes (rose, sunflower, oxeye daisy, common dandelion; 373 images) are never treated as unknown.

**Data preparation and integrity:**
- **Duplicate scan:** perceptual hashing plus feature similarity, covering exact and near duplicates.
- **Checks on every role list:** species and category separation between splits, and SHA-256 checksums for every image. Each revision of a role list was written as a new, checksum-verified version.
- **Supported-species leakage:** in the Kaggle split, 23 candidate near-duplicate pairs cross train, validation and test. This affects the five-class test figures in section 2. The later role lists (Stage 3 and Stage 4) exclude those images.
- **Non-flower labels:** Machine-assisted visual review, not human-verified. Each candidate was screened by reviewing contact sheets. This describes the screening process; it does not mean a person checked every image. The frozen manifests record it with the codes `ai_visual_screening_*` and the phrase "AI-screened". They are released unchanged, so their checksums still match. A person checked a random sample of 300 (seed 20261207, stratified by screening list and split) and found **0 flowers** (Clopper–Pearson 95% upper bound 1.22% unweighted; population-weighted conservative upper bound about 1.6%).

### Which test results are fresh?

| Test set | Used before | Status in the final results |
|---|---|---|
| Kaggle test split (648; 647 after exclusions) | Model comparison in section 2, gate test, Stage 3 test | **Reused many times.** Not an untouched test |
| Gate test (Kaggle test + Oxford test species + Caltech test categories) | Gate test, then an image-by-image error analysis | **Inspected.** Not untouched |
| Oxford `unknown_test` (20 species, 1,383) | Stage 3 test | **Second use in Stage 4.** Secondary evidence only |
| Oxford `other_test` (10 species, 665) | Never evaluated before Stage 4 | **Fresh** at the classifier level. The gate saw these species in training |
| Oxford supported-species diagnostic (186) | Never evaluated before Stage 4 | **Fresh** |

---

## 2. Five-class classifier

648 test images, one seed (42). The 95% intervals are Wilson intervals.

| Model | Test accuracy (95% CI) | Macro F1 |
|---|---|---|
| CNN baseline | 0.679 (0.642–0.714) | 0.672 |
| CNN + augmentation | 0.741 (0.706–0.773) | 0.738 |
| MobileNetV2, frozen base | 0.844 (0.814–0.870) | 0.842 |
| MobileNetV2, fine-tuned | **0.861** (0.832–0.886) | 0.859 |

- **Fine-tuning gain:** fine-tuning adds 1.7 points, but the intervals overlap.
- **Leakage:** the 23 cross-split near-duplicate pairs (12 test images) may make these figures slightly optimistic.

---

## 3. Flower gate

**Model and threshold:**
- **Model:** frozen MobileNetV2 with a sigmoid output.
- **Positive and negative training images:** Kaggle and Oxford training species against Caltech training categories.
- **Threshold:** 0.88408, set on validation for 5% flower rejection (FRR).

| | False rejection of flowers (FRR) | False acceptance of non-flowers (FAR) |
|---|---|---|
| Validation | 5.01% (4.19–5.99) | 1.25% (0.86–1.82) |
| Test | 4.78% (3.93–5.79), 97 of 2,030 | 0.24% (0.10–0.55), 5 of 2,109 |

**What the test results show:**
- **Kaggle vs Oxford:** Kaggle flowers are rejected far more often than Oxford flowers (8.5% vs 3.0%). The same pattern appears on validation.
- **Error analysis of the 97 rejected flowers:** 27 of the 55 Kaggle errors are images where no flower is the main subject or none is visible. Only 4 of 55 matched accepted images look like that. The visual labels came from an unblinded review that was not human-verified.
- **Low saturation:** rejected flowers have lower colour saturation, which is consistent with training non-flowers being much less saturated.
- **Caltech results don't generalise:** test FAR depends on which categories are in the split, so 0.24% does not carry over to other objects.

---

## 4. Stage 3: unknown-flower rejection from the five-class classifier

**Setup:**
- **Scores compared on validation:** max softmax (MSP), margin, entropy, Mahalanobis distance and kNN distance on the 1,280-d embedding. All were calibrated to 5% known-flower FRR.
- **Selection rule:** fixed in advance (highest validation unknown rejection; within 1 point, the simpler method).

| Method | Validation: unknowns rejected / AUROC | Test: unknowns rejected / AUROC |
|---|---|---|
| MSP | 20.5% / 0.783 | 14.5% / 0.755 |
| Margin | 19.8% / 0.780 | 17.9% / 0.755 |
| **Entropy (selected)** | **26.1% / 0.785** | **17.7% (15.8–19.8) / 0.753** |
| Mahalanobis | 1.6% / 0.449 | 2.0% / 0.525 |
| kNN (k = 10) | 5.6% / 0.623 | 5.6% / 0.612 |

**Test details:**
- **Known-flower FRR:** 7.4% (5.6–9.7) at the entropy threshold.
- **Embedding methods were near chance:** known validation images lie no closer to the training class means than unknown species do.

**End-to-end test** (gate, then classifier, then entropy rejection):

| Result | Value |
|---|---|
| Supported flowers given the correct species | 78.5% |
| Unknown flowers given a supported species | **79.8%** |
| Non-flowers labelled non-flower | 99.8% |

**Conclusion:** the system runs end to end, but a classifier trained only on five classes cannot reliably flag unseen species.

---

## 5. Stage 4: outlier exposure (six-class classifier)

### 5.1 Design (protocol frozen before training)

**Variants:**
- **specialist6:** the five species plus "other". "Other" is drawn from **28** Oxford training species, capped at 100 images per species: 1,947 images.
- **control5:** the matched five-class control, trained on **identical** known-class images (2,982 training, 646 validation).
- **Shared recipe:** seeds 42, 43 and 44; the same MobileNetV2 two-phase recipe, augmentation and fine-tuning layers; class weights from each variant's own counts.

**Species groups for "other":**
- **Training:** 28 species, as above.
- **Early stopping:** 9 species (611 images).
- **Fresh test:** 10 species (665 images).
- **Held back:** 9 look-alike species, for a later experiment.
- **Excluded:** 1 species ("bolero deep blue", 40 images), because its name can't be confirmed from the dataset's own files.

**Source-bias check, declared in advance:**
- **Images:** 186 Oxford images of the supported species, matched to the same classes in the Kaggle test split.
- **Failure rule:** fail if the six-class model's "other" rate on Oxford images is more than **10 points** higher, or its mean P(other) more than **0.10** higher. Averaged over seeds, with an unweighted mean over the 4 species.
- **Status of these thresholds:** project thresholds, not established standards.

**Calibration:** each variant was calibrated per seed to 5% known-flower FRR on known validation:

| Seed | specialist6 threshold (P(other) >) | control5 threshold (entropy >) | Validation FRR |
|---|---|---|---|
| 42 | 0.085280 | 0.884910 | 33/646 = 5.11% |
| 43 | 0.125344 | 0.988038 | 33/646 = 5.11% |
| 44 | 0.131868 | 0.807396 | 33/646 = 5.11% |

**Training:** all 12 training phases stopped early on validation loss, and each saved model was confirmed to be the best checkpoint.

### 5.2 Fresh unknown species (`other_test`, 665 images, 10 species; classifier level, without the gate)

| Seed | control5 rejected (95% CI) | specialist6 rejected (95% CI) | Paired difference (species bootstrap 95% CI) |
|---|---|---|---|
| 42 | 19.4% (16.6–22.6) | 93.7% (91.6–95.3) | +74.3 pp (+68.8 to +78.5) |
| 43 | 18.5% (15.7–21.6) | 93.5% (91.4–95.2) | +75.0 pp (+70.0 to +80.8) |
| 44 | 22.9% (19.8–26.2) | 94.3% (92.2–95.8) | +71.4 pp (+65.4 to +77.7) |
| **Mean** | 20.3% | **93.8%** | **+73.6 pp (+68.7 to +78.3)** |

- **Supplementary AUROC:** 0.762–0.811 for control5, 0.986–0.988 for specialist6.
- **Weakest fresh species:** snapdragon (75–85% rejected).
- **Where errors go:** the few unknowns that specialist6 still accepts are mostly called rose.

### 5.3 Known flowers (Kaggle test, 647 images; reused set)

| | control5 (mean of seeds; range) | specialist6 (mean of seeds; range) |
|---|---|---|
| Closed-set accuracy | 0.864 (0.850–0.873) | 0.869 (0.867–0.870) |
| Closed-set macro F1 | 0.861 (0.847–0.872) | 0.867 (0.864–0.868) |
| Open-set FRR | 6.3% (6.2–6.5) | 5.7% (5.3–6.3) |
| Species accuracy among accepted | 90.1% (88.8–91.1) | 87.6% (87.3–87.8) |
| Correct and accepted | 84.4% (83.2–85.5) | 82.6% (81.8–83.2) |

**Paired McNemar tests (open set, per seed):**

| Seed | p |
|---|---|
| 42 | 0.25 |
| 43 | 1.0 |
| 44 | 0.003, in favour of control5 |

**Pattern:** specialist6 rejects more roses and tulips, and fewer daisies and sunflowers.

### 5.4 Source-bias check (186 untouched Oxford images)

| Pair (Oxford n / Kaggle n) | "Other" rate difference, seeds 42 / 43 / 44 | Mean P(other) difference |
|---|---|---|
| Oxeye daisy vs daisy (25 / 115) | −1.7 / −1.7 / −1.7 pp | −0.009 / −0.010 / −0.013 |
| Common dandelion vs dandelion (46 / 157) | 0 / 0 / 0 | −0.004 / −0.004 / −0.007 |
| Rose vs rose (85 / 117) | +7.7 / +6.0 / +5.2 | +0.067 / +0.059 / +0.079 |
| Sunflower vs sunflower (30 / 110) | 0 / 0 / 0 | +0.001 / −0.004 / −0.002 |
| **Overall (mean of seeds)** | **+1.14 pp** (threshold 10) | **+0.013** (threshold 0.10) |

**Result: the check passes.** Rose is the only species leaning towards the source shortcut, and it stays below both thresholds.

### 5.5 Previously used Stage 3 `unknown_test` (1,383 images, 20 species; second use)

**Classifier level:**
- **Rejection:** control5 13.1–14.5%, specialist6 73.4–75.7%.
- **Paired difference:** +60.4 pp (+43.3 to +75.0).

**Weaknesses:**
- **Daisy- and dandelion-like species get through:** black-eyed susan is rejected 0% of the time, colt's foot 2–8% and barberton daisy 34–42%.

**End to end with the gate:**

| System | Unknown flowers labelled unknown | Unknown flowers given a species | Supported flowers given the correct species |
|---|---|---|---|
| Stage 3 system | 17.1% | 79.8% | 78.5% |
| control5 (3 seeds) | 12.5–14.1% | 82.9–84.5% | 78.8–80.4% |
| **specialist6 (3 seeds)** | **71.2–73.5%** | **23.4–25.8%** | 76.8–77.9% |

---

## 6. Conclusions

1. **Transfer learning is the strongest closed-set approach:** fine-tuned MobileNetV2 reaches 0.861 test accuracy, against 0.679 for the CNN baseline.
2. **The gate separates flowers from non-flowers well on Caltech categories** (test FAR 0.24%). Its errors on flowers come mainly from Kaggle images where the flower is incidental.
3. **A classifier trained only on five classes is a poor detector of unknown species:** the best Stage 3 option rejected 17.7% of them.
4. **Outlier exposure improves rejection by about 74 points on fresh species**, consistently across three seeds. Known-class accuracy is unchanged, but accepted-species accuracy drops by about 2.5 points.
5. **The predeclared source-bias check passes.** This doesn't rule out a smaller source effect; see the limitations.

## 7. Limitations

- **Source confound:** every "other" image is from Oxford and every known image from Kaggle. The diagnostic covers only 4 species and 186 images, and rose leans in the suspect direction.
- **Test reuse:** the Kaggle test split has been evaluated in every stage. `unknown_test` has been used twice. The gate test was inspected image by image.
- **Small groups:** three fresh-test species and three validation species have fewer than 50 images.
- **Look-alikes not addressed:** species that resemble supported classes pass as supported. The nine flagged look-alike species have not been tested.
- **Non-flower labels:** these are not human-verified beyond the 300-image sample.
- **Near-duplicates:** 23 near-duplicate pairs cross the original Kaggle split.
- **Determinism and versions:** each Stage 1 model has one seed, and TensorFlow is not fully deterministic. Results come from TensorFlow 2.22.0rc0 (a pre-release) on Python 3.14.
- **Integration:** the Stage 4 model is not yet part of the prediction command or web app.

## 8. Sources of every number

| Section | File |
|---|---|
| 2 | `results/classification_report_*.txt`, `results/evaluation_cnn.json` |
| 3 | `gate_report.json`, `gate_threshold.json`; the gate error analysis (`open_set_data/error_analysis/gate_v1_test/`) is a local analysis and is not included in the repository, because its contact sheets contain dataset images |
| 1 (spot check) | `open_set_data/human_review/spotcheck_v1/spotcheck_results.json` (local; not included in the repository; summarised in `open_set_data/README.md`) |
| 4 | `open_set_data/stage3/STAGE3_REPORT.md`, `validation_report.json`, `test_report.json` |
| 5 | `open_set_data/stage4/STAGE4_PROTOCOL.md`, `calibration_*_r2.json`, `evaluation_r2_results.json`, `EVALUATION_STAGE4_R2.md` |

## References

- Mamaev, A. Flowers Recognition. Kaggle dataset.
- Nilsback, M.-E. & Zisserman, A. (2008). Automated flower classification over a large number of classes. ICVGIP.
- Griffin, G., Holub, A. & Perona, P. (2007). Caltech-256 object category dataset. Caltech technical report.
- Sandler, M. et al. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. CVPR.
- Hendrycks, D. & Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. ICLR.
- Lee, K. et al. (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. NeurIPS.
- Hendrycks, D., Mazeika, M. & Dietterich, T. (2019). Deep anomaly detection with outlier exposure. ICLR.
- Sun, Y. et al. (2022). Out-of-distribution detection with deep nearest neighbors. ICML.
