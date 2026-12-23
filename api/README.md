# Inference API (localhost only)

A small Flask service that exposes three independent inference pipelines over
one endpoint. It imports the research code and never modifies it.

```bash
python -m api.run --check            # verify the model files, then exit
python -m api.run --port 8000        # binds 127.0.0.1 only
curl -s localhost:8000/api/health
curl -s localhost:8000/api/models
curl -s -F image=@photo.jpg -F pipeline=specialist6 localhost:8000/api/predict
```

## Pipelines

| `pipeline` | Shown as | Chain |
|---|---|---|
| `specialist6` (default) | Specialist6 | flower gate → six-class model → `P(other) >` threshold |
| `stage3_mobilenet` | Fine-tuned MobileNetV2 | `open_set.load_system()`, unmodified |
| `augmented_cnn` | Augmented CNN (five-class baseline) | argmax over five classes; **no gate, no rejection** |

Selector labels carry no stage numbers. Stage 3 / Stage 4 naming stays in the
Research and Models documentation.

The three chains share exactly one piece of code, `predict.prepare_image`,
which is re-exported unchanged: decode, bilinear resize to 128×128, pixels kept
in 0–255. Every model rescales inside itself, so this service must never
normalise.

## Before the first run

The trained weights are not in this repository and are not distributed. Run
`python -m api.run --check` first: it reports each model and calibration file
as OK, CHANGED or MISSING (and each class list, which has no recorded checksum,
as present or MISSING), then exits without starting a server.

This service runs **only** with the checkpoints it was calibrated against. The
gate threshold, the Stage 3 entropy threshold and the Specialist6 P(other)
threshold are properties of those specific weights, not constants of the
method, so a checkpoint that does not match is refused and there is no way to
override that. Models you train yourself are used through the research tools
(`predict.py`, `path.py`) instead — see the repository README, "Training the
models yourself".

## What is guaranteed at startup

Each pipeline is verified, loaded and warmed before the first request. Loading
is eager and permanent: nothing is loaded lazily and nothing is ever unloaded.

* **Checksums** — all four checkpoints plus `gate_threshold.json`,
  `open_set_config.json` and `calibration_specialist6_r2.json` are checked
  against the values recorded in the Phase 0 baseline and, where the repository
  records one, against their own in-repo authority. `open_set_config.json` is
  the root of trust for four other hashes and has no in-repo authority of its
  own, so its hash is pinned in `api/config.py`.
* **Thresholds** — read from the frozen JSON files and compared with the
  audited literals. A mismatch is fatal for that pipeline.
* **Class order** — `classes.json` files are compared element by element.
  Specialist6 derives its `other` column and its supported columns from its own
  checkpoint's `classes.json`; no index is hard-coded.
* **Warm-up** — every model a pipeline owns is invoked **directly**, so a gate
  decision can never skip the downstream classifier. Observed output shapes are
  reported by `/api/health`.

A pipeline that fails any of these is marked unavailable and answers 503; the
others keep serving. An unavailable **default** pipeline is fatal at startup,
so the site can never silently fall back to a weaker model.

## What this service never does

* It never serves model weights. Responses carry checkpoint names and hashes,
  never bytes. There is no static-file route (`Flask(..., static_folder=None)`).
* It never writes an upload to disk, and never uses the supplied filename to
  open, name or write anything.
* It never puts a traceback, an exception message, a filesystem path or the
  supplied filename in a response body. Tracebacks go to the server log only.
  A pipeline that fails to verify, load or warm up reports only a fixed
  message in `/api/health` and `/api/models` (for example "Model loading
  failed."); the exception itself is logged.
* It never decodes an image larger than 40 megapixels. The header is read
  first and an oversized image is rejected with 413
  (`image_dimensions_too_large`), so a small, highly compressible upload cannot
  expand into a large decoded array.
* It never writes to any research artefact. Every frozen file is opened
  read-only.

## Deployment

**Localhost only, by decision.** No CORS, no public binding and no hosting
configuration are included. The weights for Specialist6, the flower gate and
the fine-tuned MobileNetV2 all derive from ImageNet-pretrained MobileNetV2, and
whether ImageNet's non-commercial research restriction carries over to
pretrained weights is unresolved (see `RELEASE_AUDIT.md` §6). Resolve that
before any non-localhost deployment, and add request-rate limiting at a reverse
proxy at the same time.

Caltech-256, used to train the flower gate's negatives, is CC BY 4.0 and
requires attribution wherever the gate's behaviour is presented.
