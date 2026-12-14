"""Dataset-independent evaluation records and action timing contracts."""
from __future__ import annotations

import dataclasses
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

POLICY_CAMERAS = ("image", "wrist_image")


def object_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


_LOCATION = re.compile(r"^(/|[A-Za-z][A-Za-z0-9+.-]*://)")  # an absolute POSIX path or a URI


def read_binding(path: str | Path) -> Any:
    """A run's binding.json (JSON), or a bare model configuration in YAML."""
    text = Path(path).read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml
        return yaml.safe_load(text)


def deployment_neutral(value: Any) -> Any:
    """value with lists for tuples and a ("path", last component) leaf for every absolute path or URI."""
    if isinstance(value, dict):
        return {key: deployment_neutral(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [deployment_neutral(item) for item in value]
    if isinstance(value, str) and _LOCATION.match(value):
        return ("path", value.rstrip("/").rsplit("/", 1)[-1])
    return value


def _differences(supplied: Any, trained: Any, where: str) -> list[str]:
    if isinstance(supplied, dict) and isinstance(trained, dict):
        found = []
        for key in sorted(set(supplied) | set(trained), key=str):
            inner = f"{where}.{key}" if where else str(key)
            found += ([inner] if key not in supplied or key not in trained
                      else _differences(supplied[key], trained[key], inner))
        return found
    if isinstance(supplied, list) and isinstance(trained, list) and len(supplied) == len(trained):
        return [entry for index, (a, b) in enumerate(zip(supplied, trained))
                for entry in _differences(a, b, f"{where}[{index}]")]
    return [] if supplied == trained else [where or "<root>"]


def binding_differences(supplied: Any, trained: dict) -> list[str]:
    """Fields where a supplied binding.json (or bare model configuration) differs from the checkpoint's binding.

    binding.json is the checkpoint's binding written as JSON when training started, so every field must agree: seed,
    pairs, schedule, data receipts, source hashes, hyperparameters and model configuration. The one exception is an
    absolute path, which is compared by its last component only. Those paths record where training read the
    transformer configuration and the CrossMAE weight; they change when a run is moved or its paths are rewritten, and
    the files themselves are pinned by sha256 (crossmae_sha256, the model source lock), which the session checks."""
    trained = json.loads(json.dumps(trained))  # as binding.json stores it: tuples become lists, keys strings
    if not isinstance(supplied, dict) or "model_config" not in supplied:  # a bare model configuration
        supplied, trained = {"model_config": supplied}, {"model_config": trained.get("model_config")}
    return _differences(deployment_neutral(supplied), deployment_neutral(trained), "")


def evaluation_code_sha256() -> str:
    root = Path(__file__).parent
    files = {path.name: sha256_file(path) for path in sorted(root.glob("*.py"))}
    return object_sha256(files)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def append_result(path: str | Path, row: dict[str, Any]) -> None:
    import os
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


@dataclasses.dataclass
class ExpertEpisode:
    images: dict[str, np.ndarray]
    state: np.ndarray
    actions: np.ndarray
    path: Path


def read_expert(path: str | Path, cameras: tuple[str, ...] = POLICY_CAMERAS) -> ExpertEpisode:
    """Read full native-frequency data; never silently stride or rotate it."""
    import pyarrow.parquet as pq
    from PIL import Image
    path = Path(path)
    rows = pq.read_table(path, columns=[*cameras, "state", "actions"], use_threads=False).to_pydict()
    decoded: dict[str, np.ndarray] = {}
    for camera in cameras:
        frames = []
        for item in rows[camera]:
            if not item or item.get("bytes") is None:
                raise ValueError(f"Missing embedded image in {path}:{camera}")
            with Image.open(BytesIO(item["bytes"])) as image:
                frames.append(np.asarray(image.convert("RGB")).copy())
        decoded[camera] = np.stack(frames)
    state, actions = np.asarray(rows["state"], dtype=np.float32), np.asarray(rows["actions"], dtype=np.float32)
    if state.shape != (len(actions), 8) or actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(f"Invalid native state/action shapes: {state.shape}/{actions.shape}")
    if not np.isfinite(state).all() or not np.isfinite(actions).all():
        raise ValueError("Nonfinite expert values")
    return ExpertEpisode(decoded, state, actions, path)


def episode_path(root: str | Path, reference: dict[str, Any]) -> Path:
    root = Path(root)
    if reference.get("path"):
        path = root / reference["path"]
    elif reference.get("parquet_path"):
        path = root / reference["parquet_path"]
    else:
        dataset = reference.get("dataset", reference.get("split"))
        index = int(reference["episode_index"])
        prefix = root / "lerobot" / str(dataset) if dataset in {"train", "test", "test_oracle"} else root / str(dataset)
        path = prefix / f"data/chunk-{index // 1000:03d}/episode_{index:06d}.parquet"
    path = path.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Episode reference escapes suite dataset root")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def bounded_policy_action(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep the raw prediction; clip once at the native controller boundary."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != (7,) or not np.isfinite(raw).all():
        raise ValueError("Expected finite raw policy action[7]")
    return np.clip(raw, -1.0, 1.0), np.abs(raw) > 1.0


def video_frame(observation: dict[str, Any]) -> np.ndarray:
    """Include both policy cameras and the independent S3 overview if present."""
    cameras = ["image", "wrist_image"]
    if "agentview_image" in observation:
        cameras.append("agentview_image")
    return np.concatenate([observation[camera] for camera in cameras], axis=1)


def write_video(path: Path, frames: list[np.ndarray], fps: float = 10) -> None:
    if not frames:
        return
    import imageio.v2 as imageio
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)


def compare_initial_observation(observation: dict[str, Any], episode: ExpertEpisode,
                                reference_image_transform=None, state_tolerance: float = 1e-5,
                                image_mae_tolerance: float = 1.0) -> dict[str, Any]:
    difference = np.abs(np.asarray(observation["state"], dtype=np.float64) - episode.state[0])
    image_metrics = {}
    for camera, frames in episode.images.items():
        actual = np.asarray(observation[camera])
        if reference_image_transform is not None:
            actual = reference_image_transform(actual)
        error = np.abs(actual.astype(np.float32) - frames[0].astype(np.float32))
        image_metrics[camera] = {"mae": float(error.mean()), "max_abs": float(error.max()),
                                  "pixel_identical": bool(np.array_equal(actual, frames[0]))}
    return {"state_max_abs": float(difference.max()), "state_tolerance": state_tolerance,
            "image_mae_tolerance": image_mae_tolerance, "images": image_metrics,
            "passed": bool(difference.max() <= state_tolerance and
                           all(value["mae"] <= image_mae_tolerance for value in image_metrics.values()))}
