# Stage 3: unknown-flower rejection

Prepared 2026-12-10.

**Bottom line:** the three-way pipeline works and is tested, but the specialist's outputs reject only a small share of unseen flower species. At the chosen operating point, **80% of unknown test flowers are still given one of the five species names**. The objective is only partly met with the current specialist.

**Inputs were not changed:** the gate, the specialist, their thresholds and the datasets are as before. Test data were used once, after the method and thresholds were frozen.

## Data used

| Role | Source | Images | Used for |
|---|---|---|---|
| `known_train` | Kaggle training split | 2,982 | Class means, shared covariance, kNN bank |
| `known_val` | Kaggle validation split | 646 | Thresholds (5% false rejection) |
| `unknown_val` | Oxford, 21 validation species | 1,628 | Method selection |
| `known_test` | Kaggle test split | 647 | Final evaluation only |
| `unknown_test` | Oxford, 20 test species (disjoint from validation) | 1,383 | Final evaluation only |
| Gate negatives val / test | Caltech-256 | 2,157 / 2,109 | End-to-end summaries |

- Roles come from eligibility v6; checksums are verified on every run.
- The Kaggle roles are subsets of the split the specialist was trained with.
- Oxford rose, sunflower, oxeye daisy and common dandelion are excluded from the unknown pool.
- `evaluate_open_set.py` refuses to run if any test species was used in calibration.

## Methods

Each score is higher for "more likely unknown".

| Type | Method | Score |
|---|---|---|
| Confidence | MSP | 1 − max softmax |
| Confidence | Margin | 1 − (top-1 − top-2) |
| Confidence | **Entropy** | Softmax entropy |
| Embedding (1,280-d GAP layer) | Mahalanobis | Min. squared distance to the 5 class means; shared covariance (Ledoit–Wolf) |
| Embedding | kNN | 1 − cosine similarity to the 10th nearest training embedding |

**Fixed in advance:**
- Each method's threshold gives 5% false rejection of known validation flowers. This is the gate's target.
- The method with the highest validation unknown-rejection rate wins. If the top two are within 1 point, the simpler method wins.

## Validation comparison (selection data)

| Method | Known FRR | Unknown rejected | AUROC | AUPRC (unknown +, base 0.72) |
|---|---|---|---|---|
| MSP | 5.1% | 20.5% (18.6–22.5) | 0.783 | 0.884 |
| Margin | 5.1% | 19.8% | 0.780 | 0.875 |
| **Entropy (selected)** | 5.1% | **26.1%** (24.0–28.3) | **0.785** | **0.889** |
| Mahalanobis | 5.1% | 1.6% | 0.449 | 0.656 |
| kNN (k = 10) | 5.1% | 5.6% | 0.623 | 0.760 |

**Why the embedding methods fail:**
- Known validation images already lie far from the training class means: median Mahalanobis distance 1,562, against 1,027 for training images.
- Unknown species lie no farther (1,441).
- The fine-tuned features fit the training images closely and don't place unseen species outside the known clusters.

**Variants checked after these results (exploration only, selection unchanged):**

| Variant | Validation AUROC |
|---|---|
| L2-normalised Mahalanobis | 0.54 |
| kNN, k = 1 | 0.67 |
| kNN, k = 50 | 0.58 |
| Max-logit | 0.75 |
| Energy | 0.74 |

None beats entropy.

**Trade-off for entropy on validation (information only, not used):**

| Known FRR | Unknown rejected |
|---|---|
| 5% | 26% |
| 10% | 39% |
| 20% | 60% |
| 30% | 71% |

## Final test evaluation (run once, frozen settings)

Specialist test accuracy on all 647 known images: 86.1%.

| Method | Known FRR | Unknown rejected | AUROC | AUPRC (base 0.68) |
|---|---|---|---|---|
| MSP | 7.6% (49/647) | 14.5% (201/1,383) | 0.755 | 0.819 |
| Margin | 9.0% | 17.9% | 0.755 | 0.817 |
| **Entropy (selected)** | **7.4%** (48/647) | **17.7%** (245/1,383) | 0.753 | 0.824 |
| Mahalanobis | 5.0% | 2.0% | 0.525 | 0.673 |
| kNN | 5.0% | 5.6% | 0.612 | 0.733 |

Test results came out worse than validation on both counts:
- known FRR was 7.4% against the 5% target;
- unknown rejection was 17.7% against 26.1%.

This is expected when thresholds and the method were chosen on validation, and the test species differ.

**Entropy on the five supported species (test)**

| Species | Falsely rejected | Species accuracy among accepted |
|---|---|---|
| Daisy | 16/115 (13.9%) | 88.9% |
| Dandelion | 6/157 (3.8%) | 93.4% |
| Rose | 8/117 (6.8%) | 86.2% |
| Sunflower | 9/110 (8.2%) | 91.1% |
| Tulip | 9/148 (6.1%) | 90.6% |

**Entropy on unknown test species (share rejected):**

| Rejection rate | Species |
|---|---|
| Highest | Black-eyed susan 63%, Mexican aster 58%, Barberton daisy 42%, Cautleya 40% |
| Lowest | Camellia 0%, Ruby-lipped cattleya 1%, Sword lily 2%, Colt's foot 2%, Foxglove 3% |

The most-rejected species are daisy-like flowers that confuse the specialist. Distinct-looking flowers are confidently given a supported name.

### End-to-end three-way result (gate + specialist + entropy, test)

Rows are the truth and columns the prediction:

| | daisy | dandelion | rose | sunflower | tulip | unknown | non-flower |
|---|---|---|---|---|---|---|---|
| daisy | 87 | 2 | 1 | 5 | 2 | 13 | 5 |
| dandelion | 3 | 129 | 0 | 4 | 2 | 4 | 15 |
| rose | 0 | 0 | 87 | 0 | 9 | 7 | 14 |
| sunflower | 1 | 3 | 2 | 90 | 1 | 7 | 6 |
| tulip | 2 | 0 | 9 | 0 | 115 | 7 | 15 |
| unknown flower | 45 | 80 | **553** | 91 | **335** | 237 | 42 |
| non-flower | 0 | 1 | 2 | 0 | 2 | 0 | 2,104 |

**Supported flowers (647):**
- 78.5% get the correct species;
- 7.1% get a wrong species;
- 14.4% are rejected: 8.5% by the gate and 5.9% as unknown.

**Unknown flowers (1,383):**
- 17.1% are labelled unknown;
- 3.0% are labelled non-flower;
- **79.8% are given a supported species**, mostly rose (553) and tulip (335).

**Non-flowers (2,109):**
- 99.8% are labelled non-flower;
- 0.24% are given a species.

On validation the same pipeline gave unknown flowers a species 71.4% of the time.

## Conclusions and evidence-based next steps

1. **Use entropy for now.**
   - It was the best confidence method on validation, and the embedding methods are near chance with this specialist.
   - Its practical value is limited: it catches mainly daisy-like unknowns.
2. **The 5% target is a policy choice.**
   - Validation shows a steep trade-off: rejecting 60% of unknowns costs about 20% of known flowers.
   - Any new operating point must be chosen on validation, not on these test results.
3. **The likely limit is the specialist itself.** It was trained on five classes only and never saw a "none of these" example. Options supported by these results:
   - train it with Oxford *training* species as an explicit "other flower" class or outlier exposure. Those species are already reserved (`reserved_oxford_train`, 4,535 images) and disjoint from the validation and test species;
   - or use embeddings that were not fine-tuned only on the five classes.

   Either would need retraining and a new validation/test cycle.
4. **This test set has now been used once for Stage 3.** Any future method comparison needs a fresh held-out set, or must be reported as a second use.

## Files

| File | Contents |
|---|---|
| `open_set.py` | Scores, rejector, three-way decision, system loading |
| `open_set_eval.py` | Data roles, metrics, confusion matrix |
| `calibrate_open_set.py` | Fit and select on validation; writes the files below |
| `evaluate_open_set.py` | One-time test evaluation |
| `open_set_rejector.npz` (written by the calibration script; not in the repository) | Class means, precision matrix and kNN bank. 30 MB, needed only for the embedding methods; its checksum is recorded in `open_set_config.json` |
| `open_set_data/stage3/open_set_config.json` | Selected method, all thresholds, input checksums |
| `open_set_data/stage3/validation_report.json`, `test_report.json` | Full metrics, per class, per species, confusion matrices |
| `predict.py --open-set` | Command-line integration |
| `tests/test_open_set.py` | 29 tests |
