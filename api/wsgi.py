"""WSGI entry point. Verifies, loads and warms every pipeline at import."""
from api.app import create_app

app = create_app()
