"""LIBERO setup for the suite environments: import path and config file."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]


def configure_libero_import() -> Path | None:
    """Add the LIBERO checkout (LIBERO_SRC, else the third_party/LIBERO submodule) to Python's import path."""
    candidates: list[Path] = []
    if source := os.environ.get("LIBERO_SRC"):
        candidates.append(Path(source).expanduser())
    candidates += [REPO_ROOT / "third_party/LIBERO", REPO_ROOT / "LIBERO"]
    for candidate in candidates:
        resolved = candidate.resolve()
        if (resolved / "libero/libero/envs").is_dir():
            if str(resolved) not in sys.path:
                sys.path.insert(0, str(resolved))
            return resolved
    return None


def ensure_libero_config() -> None:
    """LIBERO asks for its paths on its first import when it has no config; write one for the LIBERO checkout instead.
    Without LIBERO_CONFIG_PATH the config goes to .libero-config/ in this repository; the variable is set for child
    processes too. Call it before LIBERO is imported."""
    root = os.environ.get("LIBERO_CONFIG_PATH")
    if not root:
        root = os.environ["LIBERO_CONFIG_PATH"] = str(REPO_ROOT / ".libero-config")
    source = configure_libero_import()
    if source is None or (Path(root) / "config.yaml").exists():
        return
    benchmark = source / "libero/libero"
    config = {"benchmark_root": str(benchmark), "bddl_files": str(benchmark / "bddl_files"),
              "init_states": str(benchmark / "init_files"), "assets": str(benchmark / "assets"),
              "datasets": str(Path(root).resolve() / "datasets")}
    Path(config["datasets"]).mkdir(parents=True, exist_ok=True)
    temporary = Path(root) / f"config.yaml.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(config, indent=2) + "\n")  # JSON is valid YAML
    temporary.replace(Path(root) / "config.yaml")
