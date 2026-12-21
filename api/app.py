"""Flask application: one endpoint, three independent pipelines.

Request handling order is deliberate:

  1. request.files is read OUTSIDE every try block, so an over-limit upload
     raises 413 here and reaches the 413 handler instead of being reported as
     an unreadable image.
  2. the pipeline id is validated against the registry (422 on anything else,
     never a silent fallback to the default).
  3. the image byte length is checked (413).
  4. the media type is checked (415).
  5. the image header is checked for oversized dimensions (413), then
     prepare_image runs inside a try that catches ONLY the expected decoding
     errors (400). Anything else is a bug or an environment failure and
     surfaces as a generic 500 with the traceback written to the server log
     only.
  6. the forward pass runs in its own try (500 on anything unexpected).
  7. the response is assembled outside every try, so a serialisation bug
     cannot masquerade as an image or inference failure.
"""
import datetime
import secrets
import time

from flask import Flask, g, jsonify, request

from api import config
from api.errors import CLIENT_ERRORS, ImageTooLarge, PipelineUnavailable
from api.pipelines import build_registry
from api.preprocess import EXPECTED_DECODE_ERRORS, check_image_dimensions, prepare_image


def _error(code):
    status, message = CLIENT_ERRORS[code]
    body = {"request_id": getattr(g, "request_id", None),
            "error": {"code": code, "message": message}}
    return jsonify(body), status


def _accepted_media_type(uploaded):
    """True when the upload looks like a JPEG, PNG or WebP.

    Some systems send no usable MIME type, so the filename extension is the
    documented fallback - the same rule the frontend applies.
    """
    mimetype = (uploaded.mimetype or "").lower()
    if mimetype in config.ACCEPTED_MIME_TYPES:
        return True
    if mimetype in ("", "application/octet-stream"):
        name = (uploaded.filename or "").lower()
        return name.endswith(config.ACCEPTED_EXTENSIONS)
    return False


def create_app(registry=None, prepare=True, fatal_if_default_unavailable=True):
    """Build the app.

    `registry` lets tests inject stand-in pipelines. With `prepare=True` the
    pipelines are verified, loaded and warmed up now, so no visitor ever pays
    the model load time, and nothing is loaded lazily later.
    """
    app = Flask(__name__, static_folder=None)     # no static-file route at all
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_REQUEST_BYTES
    app.json.sort_keys = False                    # keep the documented key order

    registry = registry if registry is not None else build_registry()
    app.extensions["flower_registry"] = registry
    app.extensions["flower_started_at"] = datetime.datetime.now().isoformat(timespec="seconds")

    if prepare:
        results = registry.prepare_all()
        for pipeline_id, available in results.items():
            state = registry.peek(pipeline_id).state
            if available:
                app.logger.info("pipeline %s ready (%s)", pipeline_id, state.warmed)
            else:
                app.logger.error("pipeline %s unavailable: %s", pipeline_id, state.load_error)
        if fatal_if_default_unavailable and not results.get(config.DEFAULT_PIPELINE, False):
            raise PipelineUnavailable(
                f"the default pipeline {config.DEFAULT_PIPELINE!r} is unavailable: "
                f"{registry.peek(config.DEFAULT_PIPELINE).state.load_error}"
            )

    @app.before_request
    def _assign_request_id():
        g.request_id = secrets.token_hex(8)

    # ------------------------------------------------------------- handlers
    @app.errorhandler(413)
    def _too_large(_error_obj):
        return _error("image_too_large")

    @app.errorhandler(405)
    def _not_allowed(_error_obj):
        return _error("method_not_allowed")

    @app.errorhandler(500)
    def _server_error(_error_obj):
        return _error("internal_error")

    # --------------------------------------------------------------- routes
    @app.get("/api/health")
    def health():
        import tensorflow as tf
        states = registry.health()
        status = "ok" if all(s["warmed"] is not None for s in states.values()) else "degraded"
        return jsonify({
            "status": status,
            "tensorflow": tf.__version__,
            "started_at": app.extensions["flower_started_at"],
            "pipelines": states,
        })

    @app.get("/api/models")
    def models():
        """Static descriptors plus current state.

        This endpoint performs no model access and no inference, and it never
        calls load(). After startup all pipelines are already resident and
        stay resident for the process lifetime; calling this changes nothing.
        """
        return jsonify({
            "default_pipeline": config.DEFAULT_PIPELINE,
            "pipelines": registry.descriptors(),
        })

    @app.post("/api/predict")
    def predict():
        # (1) Reading the upload must stay outside every try: an over-limit
        # request raises 413 right here and must reach the 413 handler.
        uploaded = request.files.get("image")
        pipeline_id = request.form.get("pipeline") or config.DEFAULT_PIPELINE

        if uploaded is None or not uploaded.filename:
            return _error("image_missing")

        # (2) explicit pipeline validation, never a silent fallback
        if pipeline_id not in registry:
            return _error("unknown_pipeline")
        try:
            pipeline = registry.get(pipeline_id)
        except PipelineUnavailable:
            return _error("pipeline_unavailable")

        data = uploaded.read()
        if len(data) > config.MAX_IMAGE_BYTES:          # (3)
            return _error("image_too_large")
        if not _accepted_media_type(uploaded):          # (4)
            return _error("unsupported_type")

        # (5) expected decoding problems are the caller's; anything else is ours
        started = time.perf_counter()
        try:
            check_image_dimensions(data)                # header only, before any decode
            batch = prepare_image(data)
        except ImageTooLarge:
            app.logger.info("request %s: image dimensions over the limit", g.request_id)
            return _error("image_dimensions_too_large")
        except EXPECTED_DECODE_ERRORS:
            app.logger.info("request %s: unreadable image rejected", g.request_id)
            return _error("image_unreadable")
        except Exception:
            app.logger.exception("request %s: unexpected preprocessing failure", g.request_id)
            return _error("internal_error")
        preprocess_ms = (time.perf_counter() - started) * 1000

        # (6) the forward pass
        started = time.perf_counter()
        try:
            result = pipeline.classify(batch)
        except PipelineUnavailable:
            return _error("pipeline_unavailable")
        except Exception:
            app.logger.exception("request %s: inference failed", g.request_id)
            return _error("internal_error")
        inference_ms = (time.perf_counter() - started) * 1000

        # (7) response assembly, outside every try
        body = {"request_id": g.request_id}
        body.update(result)
        body["timing_ms"] = {"preprocess": round(preprocess_ms, 1),
                             "inference": round(inference_ms, 1)}
        app.logger.info("request %s: %s -> %s (%d bytes)",
                        g.request_id, pipeline_id, result["outcome"], len(data))
        return jsonify(body)

    return app
