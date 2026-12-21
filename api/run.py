"""Development entry point: python -m api.run [--port 8000]

Binds 127.0.0.1 only. This service is localhost-only by decision: the trained
weights derive from ImageNet-pretrained MobileNetV2 and that licensing
question is unresolved, so no public deployment is configured.
"""
import argparse
import logging

from api import config
from api.app import create_app


def main():
    parser = argparse.ArgumentParser(description="Flower classifier inference API (localhost).")
    parser.add_argument("--port", type=int, default=config.DEFAULT_PORT,
                        help=f"port to listen on (default: {config.DEFAULT_PORT})")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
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
