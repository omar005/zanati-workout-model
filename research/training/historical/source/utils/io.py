"""utils/io.py — JSON save/load helpers with atomic writes."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any


OUTPUTS_DIR = Path(os.environ.get("RLAIF_OUTPUTS_DIR", str(Path(__file__).parent.parent / "outputs"))).resolve()


def ensure_outputs_dir() -> Path:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUTS_DIR


def save_json(data: Any, filename: str, indent: int = 2) -> Path:
    """Atomically save data to outputs/<filename>."""
    ensure_outputs_dir()
    target = OUTPUTS_DIR / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    # Write to temp file first, then rename — prevents partial writes
    tmp_fd, tmp_path = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=indent, ensure_ascii=False, default=str)
        os.replace(tmp_path, target)
    except Exception:
        os.unlink(tmp_path)
        raise
    return target


def load_json(filename: str) -> Any:
    """Load from outputs/<filename>."""
    path = OUTPUTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run the previous stage first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
