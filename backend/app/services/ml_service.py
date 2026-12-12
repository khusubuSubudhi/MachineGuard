import sys
from pathlib import Path

# Add the repository root so the backend can import the sibling ml package.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.src.csv_inference import predict_csv

__all__ = ["predict_csv"]
