"""Test setup: put src/ on the path and give LIBERO a config, so that importing it never prompts."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if not os.environ.get("LIBERO_CONFIG_PATH"):
    os.environ["LIBERO_CONFIG_PATH"] = tempfile.mkdtemp(prefix="libero-config-")
from optic.libero import ensure_libero_config  # noqa: E402

ensure_libero_config()
