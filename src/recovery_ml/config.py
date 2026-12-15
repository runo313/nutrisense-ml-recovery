"""Load the threshold and recovery configs, and locate the data folder."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "config"


def load_thresholds() -> dict:
    with open(CONFIG_DIR / "thresholds.json") as f:
        return json.load(f)


def get_threshold(threshold_id: str) -> dict:
    for row in load_thresholds()["baselineRows"]:
        if row["threshold_id"] == threshold_id:
            return row
    raise KeyError(f"threshold_id not found in config/thresholds.json: {threshold_id}")


def load_recovery_config() -> dict:
    with open(CONFIG_DIR / "recovery.json") as f:
        return json.load(f)


def data_dir() -> Path:
    """Folder holding one user's parser export. Set DATA_DIR in .env."""
    load_dotenv(REPO_ROOT / ".env")
    value = os.getenv("DATA_DIR")
    if not value:
        raise RuntimeError("DATA_DIR is not set. Copy .env.example to .env and set it.")
    path = Path(value)
    if not path.is_dir():
        raise RuntimeError(f"DATA_DIR does not exist: {path}")
    return path
