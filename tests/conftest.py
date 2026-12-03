import sys
from pathlib import Path

# Make the project's top-level modules (predict.py, train.py, ...) importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
