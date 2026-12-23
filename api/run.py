"""Development entry point: python -m api.run [--port 8000] [--check]

Binds 127.0.0.1 only. This service is localhost-only by decision: the trained
weights derive from ImageNet-pretrained MobileNetV2 and that licensing
question is unresolved, so no public deployment is configured.

`--check` runs the same verification the server does and prints what is
present, missing or different, then exits without listening. Use it first when
setting the project up.
"""
import argparse
import logging

from api import config, integrity
from api.app import create_app
from api.pipelines import build_registry

# label -> (path, audited SHA-256 or None when the file carries no audited hash)
REQUIRED_FILES = [
    ("augmented CNN checkpoint", config.AUGMENTED_CNN_MODEL, config.AUGMENTED_CNN_SHA256),
    ("fine-tuned MobileNetV2 checkpoint", config.FINETUNED_MODEL, config.FINETUNED_SHA256),
    ("Specialist6 checkpoint (seed 42)", config.SPECIALIST6_MODEL, config.SPECIALIST6_SHA256),
    ("flower gate checkpoint", config.GATE_MODEL, config.GATE_SHA256),
    ("gate threshold", config.GATE_THRESHOLD_JSON, config.GATE_THRESHOLD_SHA256),
    ("Stage 3 calibration", config.STAGE3_CONFIG_JSON, config.STAGE3_CONFIG_SHA256),
    ("Specialist6 calibration", config.SPECIALIST6_CALIBRATION_JSON,
     config.SPECIALIST6_CALIBRATION_SHA256),
    ("class names", config.ROOT_CLASSES_JSON, None),
    ("Specialist6 class names", config.SPECIALIST6_CLASSES_JSON, None),
]


def check():
    """Report what is present and whether it matches the audited values."""
    print("Inference API preflight\n")
    print(f"Repository root: {config.BASE_DIR}\n")

    missing, changed = [], []
    print("Files")
    for label, path, expected in REQUIRED_FILES:
        if not path.is_file():
            missing.append(path)
            print(f"  MISSING   {label}\n            expected at {path}")
            continue
        if expected is None:
            print(f"  present   {label}")
            continue
        actual = integrity.sha256(path)
        if actual == expected:
            print(f"  OK        {label}")
        else:
            changed.append(path)
            print(f"  CHANGED   {label}\n            has {actual}\n            audited "
                  f"{expected}")

    if missing:
        if any(integrity.is_training_output(path) for path in missing):
            print("\nTrained model files (or files saved beside them) are not present. They\n"
                  "are not distributed with this repository and cannot be downloaded; see\n"
                  "the README section 'What cloning gives you'.")
        if not all(integrity.is_training_output(path) for path in missing):
            print("\nCommitted configuration files are missing. They are part of this\n"
                  "repository: the checkout is incomplete or they were moved or deleted.\n"
                  "Restore them from the repository.")
        print("Until every MISSING file above is present, this API cannot run.")
        return 1

    print("\nPipelines")
    registry = build_registry()
    results = registry.prepare_all()
    for pipeline_id, state in registry.health().items():
        if results[pipeline_id]:
            print(f"  ready     {pipeline_id}")
        else:
            print(f"  FAILED    {pipeline_id}: {state['load_error']}")

    if changed:
        if any(integrity.is_training_output(path) for path in changed):
            print("\nSome checkpoints differ from the ones this service was calibrated against.\n"
                  "The frozen thresholds describe the original checkpoints, so they do not\n"
                  "describe these files, and the API will not serve them. Models you trained\n"
                  "yourself are used through the research tools instead: see the README\n"
                  "section 'Training the models yourself'.")
        if not all(integrity.is_training_output(path) for path in changed):
            print("\nSome committed configuration files differ from their audited versions,\n"
                  "and the API will not serve them. Restore them from the repository.")
        return 1
    if not results.get(config.DEFAULT_PIPELINE, False):
        print(f"\nThe default pipeline {config.DEFAULT_PIPELINE!r} cannot serve, so the API "
              "will refuse to start.")
        return 1
    print("\nReady. Start the API with: python -m api.run")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Flower classifier inference API (localhost).")
    parser.add_argument("--port", type=int, default=config.DEFAULT_PORT,
                        help=f"port to listen on (default: {config.DEFAULT_PORT})")
    parser.add_argument("--check", action="store_true",
                        help="verify the model files and exit without starting the server")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.check:
        raise SystemExit(check())

    print("Verifying, loading and warming up three pipelines...")
    app = create_app()
    registry = app.extensions["flower_registry"]
    for pipeline_id, state in registry.health().items():
        mark = "ok " if state["warmed"] is not None else "FAIL"
        print(f"  [{mark}] {pipeline_id}: {state['warmed'] or state['load_error']}")
    print(f"Listening on http://{config.BIND_HOST}:{args.port}  (localhost only)")
    app.run(host=config.BIND_HOST, port=args.port, debug=False)


if __name__ == "__main__":
    main()
