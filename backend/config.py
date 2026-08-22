import os
from pydantic import BaseModel

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "data", "tesla.csv")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

LOOKBACK = 60
