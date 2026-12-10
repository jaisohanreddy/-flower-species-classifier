# Stage 4 final evaluation (protocol r2)

Run 2026-12-11 under `STAGE4_PROTOCOL.md` / `stage4_protocol_r2.json`. Nothing was trained or tuned, and the thresholds were fixed before any test image was read.

## Summary

| Question | Answer |
|---|---|
| Does specialist6 improve unknown-flower rejection? | **Yes, by a large margin.** On fresh `other_test` species it rejects 93.5–94.3% of unknown flowers, against 18.5–22.9% for control5: +73.6 pp (95% CI +68.7 to +78.3, species bootstrap). |
| Is known-flower performance preserved? | **Mostly.** Closed-set accuracy is the same (0.867–0.870 vs 0.850–0.873). At the operating point, accepted-species accuracy is about 2.5 pp lower (87.3–87.8% vs 88.8–91.1%), and "correct and accepted" is 1.8 pp lower on average. The paired difference is significant for seed 44 only. |
| Is the source-bias failure criterion triggered? | **No.** The mean over seeds is +1.14 pp (threshold 10 pp) and +0.013 in mean P(other) (threshold 0.10). Rose is the only species with a consistently positive difference (+5.2 to +7.7 pp), and it stays below threshold. |
| Are results consistent across seeds? | **Yes.** specialist6 varies by at most 2.3 pp between seeds on every headline metric. control5 varies by up to 4.4 pp (`other_test` rejection 18.5–22.9%). The paired difference stays between +71.4 and +75.0 pp. |
| Failed criteria | None. The protocol defines no success threshold for open-set improvement, so none is claimed. |

## 1. What was evaluated

| Item | Value |
|---|---|
| Roles read | `known_test` 647, `other_test` 665 (10 species), `diagnostic_permanent` 186, `unknown_test` 1,383 (20 species). All checksum-verified before use. |
| Roles not read | `known_train`, `other_train`, `known_val`*, `other_val`, `unknown_val`, `variant_b_pool`, `hard_negative_reserved`, all excluded roles |
| Models | control5 and specialist6, seeds 42/43/44, plus the Stage 3 flower gate (for end-to-end results only) |
| Thresholds | Per seed, frozen beforehand: `calibration_specialist6_r2.json` (P(other) > threshold) and `calibration_control5_r2.json` (entropy > threshold) |
| Gate threshold | 0.8841 (`gate_threshold.json`, unchanged) |

\*`known_val` was read only by `calibrate_control5_r2.py`, before any test access, to set the control5 thresholds. The protocol requires each variant to be calibrated on `known_val`, and the earlier calibration step covered specialist6 only. The control5 rule (entropy, 5% FRR, Stage 3 method) is the one the protocol names.

**Checkpoints:**

| Run | Threshold | SHA-256 |
|---|---|---|
| control5 / 42 | 0.884910 | `8ed2fc11da23dee6…` |
| control5 / 43 | 0.988038 | `c6e25a7bc6b0bb34…` |
| control5 / 44 | 0.807396 | `f937895f0d8a1af1…` |
| specialist6 / 42 | 0.085280 | `99c3ca6d2ffc2735…` |
| specialist6 / 43 | 0.125344 | `032d4bb45c854917…` |
| specialist6 / 44 | 0.131868 | `c7c40c080b70ef2c…` |
| flower gate | 0.884081 | `c63fb0456ff352ba…` |

The paths are `open_set_data/stage4/runs_r2/<variant>/seed_<seed>/<variant>.keras`. Full hashes are in `evaluation_r2_predictions.json`.

**How the evaluation was run:**
- `evaluate_stage4_r2.py predict` ran each model once over the evaluation images and saved every per-image output.
- `evaluate_stage4_r2.py analyse` computed all metrics from those saved outputs.
- The metric code was first checked on synthetic predictions, so the test data were not re-run.

## 2. A. Known flowers (`known_test`, 647)

| Run | Closed-set accuracy | Closed macro P / R / F1 | Open: false rejection | Open: accepted species accuracy | Open: correct and accepted |
|---|---|---|---|---|---|
| control5 / 42 | 0.867 | 0.869 / 0.863 / 0.865 | 6.5% | 90.4% | 84.5% |
| control5 / 43 | 0.850 | 0.847 / 0.848 / 0.847 | 6.3% | 88.8% | 83.2% |
| control5 / 44 | 0.873 | 0.875 / 0.870 / 0.872 | 6.2% | 91.1% | 85.5% |
| specialist6 / 42 | 0.869 | 0.870 / 0.868 / 0.868 | 5.6% | 87.7% | 82.8% |
| specialist6 / 43 | 0.870 | 0.870 / 0.868 / 0.868 | 5.3% | 87.8% | 83.2% |
| specialist6 / 44 | 0.867 | 0.868 / 0.865 / 0.864 | 6.3% | 87.3% | 81.8% |
| **control5 mean** | 0.864 | 0.864 / 0.860 / 0.861 | 6.3% | 90.1% | 84.4% |
| **specialist6 mean** | 0.869 | 0.869 / 0.867 / 0.867 | 5.7% | 87.6% | 82.6% |

- "Closed set" means the top species among the five known classes; for specialist6, the "other" output is ignored.
- "Open set" means the calibrated threshold is applied first.
- Test false rejection lands near the 5% target (5.3–6.5%).

**Paired McNemar tests (same images, same seed):**

| Seed | Open set: correct only for control5 / only for specialist6 / exact p | Closed set: same |
|---|---|---|
| 42 | 43 / 32 / 0.25 | 20 / 21 / 1.0 |
| 43 | 32 / 32 / 1.0 | 15 / 28 / 0.066 |
| 44 | 43 / 19 / 0.003 | 19 / 15 / 0.61 |

**Per-class closed-set precision / recall / F1 (mean of 3 seeds):**

| Class | control5 | specialist6 |
|---|---|---|
| Daisy | 0.882 / 0.820 / 0.850 | 0.922 / 0.826 / 0.872 |
| Dandelion | 0.913 / 0.907 / 0.909 | 0.926 / 0.902 / 0.914 |
| Rose | 0.848 / 0.835 / 0.840 | 0.826 / 0.838 / 0.831 |
| Sunflower | 0.850 / 0.876 / 0.862 | 0.819 / 0.912 / 0.862 |
| Tulip | 0.827 / 0.865 / 0.845 | 0.854 / 0.858 / 0.855 |

**Open-set false rejections by class (seeds 42/43/44):**

| Model | Daisy (115) | Dandelion (157) | Rose (117) | Sunflower (110) | Tulip (148) |
|---|---|---|---|---|---|
| control5 | 13/8/14 | 5/12/4 | 9/5/7 | 7/8/7 | 8/8/8 |
| specialist6 | 4/4/5 | 4/2/4 | 14/15/16 | 0/3/1 | 14/10/15 |

specialist6 moves its rejections onto rose and tulip, the same pattern seen on validation.

**Confusion matrices, seed 42** (rows: true daisy, dandelion, rose, sunflower, tulip; columns in the same order, plus "unknown" for open set):

| Matrix | Daisy | Dandelion | Rose | Sunflower | Tulip |
|---|---|---|---|---|---|
| control5, closed | 92 8 1 9 5 | 3 144 1 4 5 | 2 1 97 1 16 | 1 5 2 98 4 | 5 2 9 2 130 |
| control5, open | 89 4 0 5 4 13 | 2 143 1 4 2 5 | 0 0 94 0 14 9 | 1 5 2 92 3 7 | 3 1 7 0 129 8 |
| specialist6, closed | 97 3 3 8 4 | 2 138 4 6 7 | 0 0 97 5 15 | 1 5 1 101 2 | 4 2 11 2 129 |
| specialist6, open | 94 3 3 8 3 4 | 2 137 3 6 5 4 | 0 0 87 4 12 14 | 1 5 1 101 2 0 | 4 2 10 1 117 14 |

All six runs' matrices are in `evaluation_r2_results.json` → `A_known_test`.

## 3. B. Fresh unknown species (`other_test`, 665 images, 10 species)

> **Specialist-level only, without the gate.** The Stage 3 gate was trained on these species as flowers, so this set can't establish end-to-end performance. Both variants are shown because the protocol's primary comparison is between them.

| Run | Rejected as unknown (95% CI) | Given a known species | AUROC (supplementary) |
|---|---|---|---|
| control5 / 42 | 19.4% (16.6–22.6) | 80.6% | 0.811 |
| control5 / 43 | 18.5% (15.7–21.6) | 81.5% | 0.762 |
| control5 / 44 | 22.9% (19.8–26.2) | 77.1% | 0.802 |
| specialist6 / 42 | **93.7%** (91.6–95.3) | 6.3% | 0.988 |
| specialist6 / 43 | **93.5%** (91.4–95.2) | 6.5% | 0.986 |
| specialist6 / 44 | **94.3%** (92.2–95.8) | 5.7% | 0.987 |

**Paired difference, specialist6 minus control5** (species bootstrap, 10,000 resamples):

| Seed | Difference | 95% CI |
|---|---|---|
| 42 | +74.3 pp | +68.8 to +78.5 |
| 43 | +75.0 pp | +70.0 to +80.8 |
| 44 | +71.4 pp | +65.4 to +77.7 |
| Mean of seeds | +73.6 pp | +68.7 to +78.3 |

**Where the remaining errors go:**
- **specialist6:** the 38–43 images it still gives a species are mostly called rose (24–34) or tulip (5–11).
- **Plain top-class rule:** "other" is the most likely class for 81.1–85.4% of images. The calibrated threshold rejects more, because it also catches images where "other" is likely but not the top class.
- **control5:** its accepted images are mostly called rose (277–415) or tulip (94–209).

**Per species (% rejected, seeds 42/43/44):**

| Species (n) | control5 | specialist6 |
|---|---|---|
| Bearded iris (54) | 13.0 / 5.6 / 14.8 | 98.2 / 98.2 / 98.2 |
| Canterbury bells (40) ⚠ | 5.0 / 5.0 / 7.5 | 87.5 / 97.5 / 97.5 |
| Clematis (100) | 25.0 / 29.0 / 37.0 | 100 / 100 / 100 |
| Giant white arum lily (56) | 17.9 / 28.6 / 23.2 | 89.3 / 91.1 / 89.3 |
| Pelargonium (71) | 35.2 / 25.4 / 25.4 | 93.0 / 87.3 / 88.7 |
| Poinsettia (23) ⚠ | 21.7 / 21.7 / 30.4 | 95.7 / 100 / 95.7 |
| Primula (93) | 17.2 / 20.4 / 21.5 | 97.8 / 98.9 / 96.8 |
| Snapdragon (87) | 1.1 / 2.3 / 1.1 | 77.0 / 74.7 / 85.1 |
| Toad lily (41) ⚠ | 39.0 / 19.5 / 41.5 | 100 / 92.7 / 92.7 |
| Watercress (100) | 22.0 / 21.0 / 28.0 | 98.0 / 99.0 / 98.0 |

⚠ = fewer than 50 images.

## 4. C. Source-bias check (predeclared; permanent Oxford diagnostic)

The rule is copied unchanged from the protocol. These are **project thresholds, not established scientific standards.** The check compares the share of images predicted "other" (top class), and the mean P(other), on 186 Oxford images against the matching Kaggle `known_test` class.

| Pair (Oxford n / Kaggle n) | Seed 42: rate diff / P diff | Seed 43 | Seed 44 |
|---|---|---|---|
| Oxeye daisy vs daisy (25 / 115) | −1.7 pp / −0.009 | −1.7 / −0.010 | −1.7 / −0.013 |
| Common dandelion vs dandelion (46 / 157) | 0.0 / −0.004 | 0.0 / −0.004 | 0.0 / −0.007 |
| Rose vs rose (85 / 117) | **+7.7** / +0.067 | **+6.0** / +0.059 | **+5.2** / +0.079 |
| Sunflower vs sunflower (30 / 110) | 0.0 / +0.001 | 0.0 / −0.004 | 0.0 / −0.002 |
| **Overall** (unweighted mean of 4) | **+1.49 / +0.0139** | **+1.06 / +0.0101** | **+0.88 / +0.0143** |

**Decision (mean of seeds):** +1.14 pp against a 10 pp threshold, and +0.0128 against a 0.10 threshold. **Variant A passes**, so the variant-B pool stays unused.

**Rose is the exception:**
- **Top-class rule:** Oxford roses are called "other" 9.4–12.9% of the time, against 1.7–7.7% for Kaggle roses. With 85 and 117 images the intervals overlap (for example, seed 42: 4.9–17.5% vs 0.5–6.0%), and no species is flagged against either threshold.
- **At the calibrated threshold** (information only, not part of the rule): specialist6 rejects 17.6–23.5% of Oxford roses against 12.0–13.7% of Kaggle roses.
- **control5:** rejects the Oxford diagnostic images *less* often than the matching Kaggle images (−2.6 to −12.2 pp).

## 5. D. Stage 3 `unknown_test` (secondary; second use)

> **Disclosure:** this set was evaluated once in Stage 3 and has been inspected since. It is **not an untouched independent test** and is reported as secondary evidence only.

| Run | Rejected as unknown (specialist level) | AUROC (supplementary) |
|---|---|---|
| control5 / 42 / 43 / 44 | 13.1% / 14.5% / 14.2% | 0.764 / 0.719 / 0.762 |
| specialist6 / 42 / 43 / 44 | 73.4% / 74.0% / 75.7% | 0.920 / 0.921 / 0.918 |

**Paired difference (mean of seeds):** +60.4 pp (95% CI +43.3 to +75.0). The interval is wider than on `other_test` because results vary strongly by species:
- **Daisy- and dandelion-like species are not caught:** black-eyed susan 0% in all seeds (control5 17–28%), colt's foot 2–8%, barberton daisy 34–42%.
- **Distinct species are almost always rejected:** for example, ruby-lipped cattleya 100% and canna lily 94–98%.

**End to end through the Stage 3 gate** (gate, then specialist, then threshold):

| Run | Known: correct species | Known: rejected by gate | Known: labelled unknown | Unknown: labelled unknown | Unknown: rejected by gate | Unknown: given a species |
|---|---|---|---|---|---|---|
| Stage 3 system (reference) | 78.5% | 8.5% | 5.9% | 17.1% | 3.0% | 79.8% |
| control5 / 42 / 43 / 44 | 79.4 / 78.8 / 80.4% | 8.5% | 5.1 / 4.5 / 4.2% | 12.5 / 14.1 / 13.5% | 3.0% | 84.5 / 82.9 / 83.4% |
| specialist6 / 42 / 43 / 44 | 77.9 / 77.9 / 76.8% | 8.5% | 4.5 / 4.5 / 5.4% | **71.2 / 71.8 / 73.5%** | 3.0% | **25.8 / 25.2 / 23.4%** |

## 6. Limitations
- **Source confound remains.** Every "other" training, validation and test image comes from Oxford, and every known image from Kaggle. The diagnostic set shows no large source effect for the four supported species it covers (there is no Oxford tulip), but its samples are small (25–85 per species), and rose leans in the predicted direction. High rejection on Oxford `other_test` could still partly reflect source; it can't be fully separated with this data.
- **The rose diagnostic group is the largest** but still small. Per-species differences have wide intervals.
- **`unknown_test` is a second use.** `other_test` is specialist-only and has 10 species, 3 of them small (23–41 images).
- **Lookalike species aren't rejected.** Black-eyed susan and colt's foot pass as supported species, and the nine flagged look-alike species were held out of this experiment.
- **known_val was used twice:** for early stopping and for setting the threshold.
- **Three seeds; TensorFlow is not fully deterministic.**
- **The supplementary AUROC isn't part of the protocol** and is reported for reference only.

## 7. Files (all new; nothing overwritten)

| File | SHA-256 (first 16) |
|---|---|
| `open_set_data/stage4/calibrate_control5_r2.py` | `0b0a35da6e1383a7` |
| `open_set_data/stage4/calibration_control5_r2.json` | `8db11f1a51b812f4` |
| `open_set_data/stage4/evaluate_stage4_r2.py` | `58827492be30bc5f` |
| `open_set_data/stage4/evaluation_r2_predictions.csv` (per-image outputs) | `f5b5e695c18b3632` |
| `open_set_data/stage4/evaluation_r2_predictions.json` (roles, checkpoints) | `c57e81e134c285b1` |
| `open_set_data/stage4/evaluation_r2_results.json` (all metrics) | `3f7df3dce6939068` |
| `open_set_data/stage4/evaluation_r2_tables.md` (generated tables) | `3147f8d7d0ab8b99` |
| `open_set_data/stage4/EVALUATION_STAGE4_R2.md` | this report |

The protocol requires no plots, so none were produced.
