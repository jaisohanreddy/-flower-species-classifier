# Release audit (release preparation, 2026-12-11)

This revision records the approved release preparation. The audit written before cleanup is preserved unchanged in `RELEASE_AUDIT_2026-12-11_initial.md`, which is kept locally and is not part of the release.

Nothing has been committed or pushed. No model was trained, and no weight, threshold, manifest or evaluation result was changed.

## 1. Approved decisions and how they were applied

| # | Decision | Applied |
|---|---|---|
| 1 | Include Stage 4 scripts, protocols, reports and machine-readable results | 22 files in `open_set_data/stage4/` plus `train_stage4.py` added to the `.gitignore` allow-list. `runs_r2/` (weights) stays excluded |
| 2 | Track `train_gate.py` and its inputs | `train_gate.py`, `gate_report.json` and the gate's **five** input files (three manifests and two audit/verification files the script checks): `eligibility_v6.csv`, `audit_v6.json`, `negatives_final_r3.csv`, `verification_final_r3.json`, `positive_image_stats_c2.csv`. `duplicate_pairs.csv` is also added, because the Stage 4 manifest builders need it |
| 3 | Update the README | Rewritten: all four parts, a "which results are fresh" table, the corrected reuse wording, the Caltech-only qualification of the 99.8% figure, outdated planned work removed, dataset citations, licences, reproduction instructions |
| 4 | No model weights | `*.keras`, `*.npz` and `runs_r2/` stay ignored. The README says weights are not distributed |
| 5 | Wording "Machine-assisted visual review, not human-verified" | Used in the README, `open_set_data/README.md`, `FINAL_PROJECT_REPORT.md` and the `train_gate.py` docstring. Frozen manifests released unchanged (B1, option (a)) |
| 6 | Stage 4 evaluation-only | Not integrated into `predict.py`; the README says so |
| 7 | Tidy only after verifying | Nothing deleted. Findings and proposals are in section 5 |

## 2. Changes in the working tree

**Modified tracked files (4):**

| File | Change |
|---|---|
| `.gitignore` | Allow-list extended (sections "Project reports", "Flower gate", "Stage 4") |
| `README.md` | Rewritten as described above |
| `requirements.txt` | Adds `scipy==1.18.1` (the installed, tested version) |
| `tests/test_flower_data.py` | 3 safe Ruff fixes: removed unused `import io`, wrapped one long import, removed an unused `noqa`. Test behaviour is unchanged (all tests pass) |

**New files to be tracked (34; 37 files are already tracked):**
- **Reports:** `FINAL_PROJECT_REPORT.md`, `RELEASE_AUDIT.md`.
- **Gate:** `train_gate.py`, `gate_report.json`, `open_set_data/README.md` (new: download and layout instructions for the Oxford 102 and Caltech-256 images).
- **Gate inputs:** `open_set_data/eligibility/v6/eligibility_v6.csv`, `open_set_data/eligibility/v6/audit_v6.json`, `open_set_data/negatives/caltech256/final_r3/negatives_final_r3.csv`, `open_set_data/negatives/caltech256/final_r3/verification_final_r3.json`, `open_set_data/negatives/caltech256/c2/positive_image_stats_c2.csv`, `open_set_data/manifests/duplicate_pairs.csv`.
- **Stage 4:** `train_stage4.py` and 22 files in `open_set_data/stage4/`:
  - `STAGE4_PROTOCOL.md`, `stage4_protocol_r2.json`;
  - `build_stage4_manifest.py`, `stage4_manifest.csv`, `stage4_manifest.json`;
  - `build_stage4_manifest_r2.py`, `stage4_manifest_r2.csv`, `stage4_manifest_r2.json`, `diagnostic_split_r2.csv`;
  - `source_bias_check.py`, `source_bias_report.json`, `dryrun_r2_report.json`;
  - `calibrate_specialist6_r2.py`, `calibration_specialist6_r2.json`, `calibrate_control5_r2.py`, `calibration_control5_r2.json`;
  - `evaluate_stage4_r2.py`, `evaluation_r2_predictions.csv`, `evaluation_r2_predictions.json`, `evaluation_r2_results.json`, `evaluation_r2_tables.md`, `EVALUATION_STAGE4_R2.md`.

The release then contains **71 files, about 21 MB**. The largest are `duplicate_pairs.csv` (6.3 MB) and `eligibility_v6.csv` (5.7 MB).

**Changed but not tracked:**
- **`train_gate.py`:** docstring only. The negatives are now described with the approved wording, and the docstring names the manifest codes. The code is byte-identical to the script that trained the gate (`open_set_data/prep_v6/train_gate_v6_proposed.py`, sha256 `016ac563…`).
- **`FINAL_PROJECT_REPORT.md`:** the source table now says the gate error analysis and the spot-check file are local and not in the repository.

**Created locally, not for release:** `RELEASE_AUDIT_2026-12-11_initial.md` (the preserved earlier audit).

**Results:** every Stage 3 and Stage 4 result, manifest, calibration file, threshold and model file is byte-identical to before (full checksum snapshot; section 4).

## 3. Reproducibility from a fresh clone (verified)

The 71 release files were copied to a separate folder, with nothing else from the working copy. The three image datasets were then linked in, as a user would download them. Committed outputs were moved aside before each rerun so the scripts would regenerate them instead of refusing to overwrite.

| Check | Result |
|---|---|
| Test suite, no data and no models | 76 passed, 2 skipped (real dataset and real models absent) |
| All modules import (including Stage 4 scripts) | OK |
| `train_gate.validate_inputs()` (checksums of the five gate inputs) | OK |
| `train_gate.py --dry-run` | OK: 20,788 labelled images, all present |
| Real-dataset split test | Passed |
| Rebuild Stage 4 manifests r1 and r2 and the diagnostic split | **Byte-identical** to the committed files |
| `train_stage4.py --dry-run` | OK, all 18 checks |
| Stage 4 `analyse` from the committed predictions | Results JSON identical apart from the timestamp; tables byte-identical |
| `source_bias_check.py` | **Byte-identical** report |
| Stage 3 `calibrate_open_set.py` (with the two models supplied) | Same selected method (entropy), **all thresholds identical**, validation report identical |
| `predict.py --open-set` | Works |

**Not re-run:**
- **Model training:** forbidden.
- **The one-time test evaluations** (`evaluate_open_set.py`, `evaluate_stage4_r2.py predict`): they would be a further use of the test data.
- **The Stage 4 calibration scripts:** they need the Stage 4 weights, which are not distributed.

The requirements resolve on PyPI for macOS / Python 3.14 (`pip install --dry-run -r requirements-dev.txt`: 57 packages, all pins satisfied). Other platforms were not tested.

## 4. Integrity, tests and lint (in the working copy)

- **Snapshot comparison:** a full checksum snapshot (44,079 files outside `.git` and `.venv`) taken before this work shows that only the files listed in section 2 changed or were added.
- **Tests:** `python -m pytest`: **78 passed**.
- **Lint (`ruff check`) on the release set:** 6 findings, none new in behaviour:
  - 4 already committed: broad exception handlers in `evaluate_cnn.py`, `flower_data.py` and `path.py`, which are deliberate;
  - 2 in `train_gate.py` (import order inside a function; unused variable `train_rows`). **Not fixed**, so the gate script stays identical to the code that produced the committed gate results. Fixing them is safe if you prefer a clean lint run.

## 5. Cleanup findings (nothing deleted)

| Item | Finding | Proposal |
|---|---|---|
| `training_history.png`, `training_history_v2.png`, `training_history_mobilenet.png`, `training_history_mobilenet_finetuned.png` (project root) | Byte-identical to the copies in `results/`. The training scripts write them to the root (and would recreate them); nothing else references them | **Safe to delete** (`rm training_history.png training_history_v2.png training_history_mobilenet.png training_history_mobilenet_finetuned.png`). Already git-ignored, so release is unaffected either way |
| `backup_v1/` (`path.py`, `predict.py`, `train.py`, 28 Nov) | Differ from the current files **and** from the initial commit. This is the only copy of pre-repository versions, and nothing references it | **Keep** (git-ignored). It is research history, not an obsolete duplicate |
| `train_specialist6.py` | Superseded by `train_stage4.py`. It reads the r1 manifest and was never used for any run. Mentioned by name in `STAGE4_PROTOCOL.md` and the `train_stage4.py` docstring as "superseded, do not use" | **Keep locally** (git-ignored) as the record that the protocol refers to; or delete if you prefer. It has no effect on the release |
| `RELEASE_AUDIT_2026-12-11_initial.md` | The preserved earlier audit | Keep locally |

## 6. Licensing findings

| Item | What the primary source says | Implication |
|---|---|---|
| Kaggle Flowers Recognition (A. Mamaev) | Kaggle's licence field reads **"Unknown"**. I couldn't load the page directly; this comes from search results showing the Kaggle page. Images were collected from Flickr, Google Images and Yandex Images. Third-party mirrors claim CC0 or CC BY 4.0, which is not authoritative | Don't redistribute images. Treat trained weights as research-only |
| Oxford 102 (Nilsback & Zisserman, ICVGIP 2008) | **No licence or terms** on the project page or its README (both checked) | Cite. Don't redistribute images |
| Caltech-256 (Griffin, Holub & Perona, 2007) | The CaltechDATA record states **Creative Commons Attribution 4.0 International**, DOI 10.22002/D1.20087 (checked) | Attribution required; this is in the README |
| ImageNet / MobileNetV2 weights | The ImageNet terms of access limit use of the database to **non-commercial research and educational purposes**. The Keras MobileNetV2 code is Apache 2.0. No explicit licence for the pretrained weights was found | Whether the ImageNet restriction carries over to weights is **unresolved**. Keep weights unpublished, as decided, or publish only for non-commercial research after checking |

**Sources:**
- [Kaggle dataset page](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)
- [VGG Flowers 102 page](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) and its README (thor.robots.ox.ac.uk/flowers/102/README.txt)
- [CaltechDATA record](https://data.caltech.edu/records/nyy15-4j048)
- [ImageNet access agreement](https://image-net.org/accessagreement)
- [Keras MobileNetV2 documentation](https://www.tensorflow.org/api_docs/python/tf/keras/applications/MobileNetV2)

Contact sheets and review pages stay out of Git: `open_set_data/error_analysis`, `human_review` and `review` remain ignored.

## 7. Proposed commits

Four commits, in this order. Each leaves the tests passing.

**Commit 1: test tidy**
```bash
git add tests/test_flower_data.py
git commit -m "test: remove unused import and stale noqa in flower data tests"
```

**Commit 2: gate reproducibility**
```bash
git add .gitignore train_gate.py gate_report.json requirements.txt open_set_data/README.md \
  open_set_data/eligibility/v6/eligibility_v6.csv open_set_data/eligibility/v6/audit_v6.json \
  open_set_data/negatives/caltech256/final_r3/negatives_final_r3.csv \
  open_set_data/negatives/caltech256/final_r3/verification_final_r3.json \
  open_set_data/negatives/caltech256/c2/positive_image_stats_c2.csv \
  open_set_data/manifests/duplicate_pairs.csv
git commit -m "feat(gate): add flower gate training script and frozen input manifests"
```
`.gitignore` already lists the Stage 4 and report paths. Those files stay untracked until they are added in commits 3 and 4, so this is harmless.

**Commit 3: Stage 4**
```bash
git add train_stage4.py open_set_data/stage4/
git commit -m "feat(stage4): add outlier-exposure experiment, protocol and frozen evaluation"
```
`open_set_data/stage4/` adds only the allow-listed files; `runs_r2/` stays ignored.

**Commit 4: documentation**
```bash
git add README.md FINAL_PROJECT_REPORT.md RELEASE_AUDIT.md
git commit -m "docs: document all project stages, results, licences and release audit"
```

**Before pushing:** run `git status --short` (it should be empty), then `python -m pytest`.

## 8. Remaining blockers and open points

- **B1. Frozen manifests contain "AI" wording.**
  - **What:** `eligibility_v6.csv`, `audit_v6.json`, `negatives_final_r3.csv` and `verification_final_r3.json` contain the screening codes `ai_visual_screening_*` and phrases such as "AI-screened Caltech-256 negative … not human-verified" and "assistant".
  - **Why they can't simply be edited:** their SHA-256 checksums are verified by `train_gate.py` and recorded in the Stage 3 config and Stage 4 manifests.
  - **Resolved, option (a):** all four files are released byte for byte unchanged, keeping the full reproducibility chain.
  - **How the documentation explains the codes:** "Machine-assisted visual review, not human-verified." It makes clear this describes the screening process and does not mean every image was checked by a person (only a 300-image random sample was). See `open_set_data/README.md` → "About the AI-screening codes", `README.md` and `FINAL_PROJECT_REPORT.md` section 1.
- **B2. Licensing for weights** is unresolved (section 6). Not a blocker for this release, because weights are not published.
- **B3. Platform coverage.** Installation was verified only for macOS / Python 3.14 with TensorFlow 2.22.0rc0, a pre-release.
- **B4. `train_gate.py` lint** (2 cosmetic findings); see section 4.
- **B5. Stage 4 code has no unit tests**; it relies on its built-in dry-run checks. Stage 4 is also not in `predict.py`, as decided.
