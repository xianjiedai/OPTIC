"""Independent OPTIC LeRobot reader and complete-demo ICRT contracts.

Stored JPEG pixels are policy-ready. Never rotate or flip them here.
OPTIC data of all three suites are recorded natively at 10 Hz (info.json fps 10) and are read with stride 1: every
recorded frame and action.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
from PIL import Image


MODES = {"object": 0, "location": 1, "match": 0}
CONDITION_MODES = {
    "object": ("object",), "location": ("location",), "match": ("match",),
    "unified": ("object", "location"),
}
# Input ablations: the listed input streams are zeroed in training and in evaluation alike. all_state zeroes the 8-D
# proprio of the support and the target before the proprio encoder; all_image replaces both cameras of the support and
# the target by the all-black frame that already pads short sequences. Labels are untouched (the loss reads only the
# target's actions).
INPUT_ABLATIONS = {
    "none": (),
    "all_state": ("support_state", "target_state"),
    "all_image": ("support_image", "target_image"),
}


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class RawEpisode:
    images: np.ndarray | None  # None only for the internal numeric-only sparse reader.
    state: np.ndarray  # [T,8], raw controller coordinates.
    actions: np.ndarray  # [T,7], raw OSC action coordinates.
    source_num_frames: int
    source_fps: int
    stride: int
    frame_indices: np.ndarray
    episode_index: int | None = None

    @property
    def effective_fps(self) -> float:
        return self.source_fps / self.stride

    def __len__(self) -> int:
        return len(self.state)


def _decode_image(value: Any, parquet_path: Path) -> np.ndarray:
    if isinstance(value, dict):
        payload = value.get("bytes")
        image_path = value.get("path")
        if payload is not None:
            image = Image.open(BytesIO(payload))
        elif image_path:
            image = Image.open(parquet_path.parent / image_path)
        else:
            raise ValueError("Image struct has neither bytes nor path")
    elif isinstance(value, (bytes, bytearray, memoryview)):
        image = Image.open(BytesIO(value))
    else:
        raise TypeError(f"Unsupported image payload: {type(value).__name__}")
    with image:
        # ImageOps.exif_transpose would change the saved policy pixel direction.
        return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def read_episode_path(
    path: str | Path, cameras: tuple[str, ...] = ("image", "wrist_image"),
    *, stride: int = 1, source_fps: int = 20, decode_workers: int = 0,
) -> RawEpisode:
    """Read one Parquet episode; stride=1 is useful for native expert replay."""
    import pyarrow.parquet as pq

    if (source_fps, stride) != (10, 1):
        raise ValueError("Supported: native 10 Hz data read with stride 1")
    path = Path(path)
    columns = [*cameras, "state", "actions", "frame_index", "timestamp", "episode_index"]
    table = pq.read_table(path, columns=columns)
    rows = table.to_pylist()
    if not rows:
        raise ValueError(f"Empty episode: {path}")
    size = len(rows)
    indices = np.asarray([row["frame_index"] for row in rows]).reshape(-1)
    if not np.array_equal(indices, np.arange(size)):
        raise ValueError(f"Noncontiguous frame_index in {path}")
    episode_ids = np.asarray([row["episode_index"] for row in rows]).reshape(-1)
    if len(np.unique(episode_ids)) != 1:
        raise ValueError(f"Multiple episode IDs in {path}")
    timestamp = np.asarray([row["timestamp"] for row in rows], dtype=np.float64).reshape(-1)
    if not np.allclose(timestamp, indices / source_fps, atol=2e-5, rtol=1e-6):
        raise ValueError(f"Timestamp does not match declared native {source_fps} Hz: {path}")
    state = np.asarray([row["state"] for row in rows], dtype=np.float32)
    actions = np.asarray([row["actions"] for row in rows], dtype=np.float32)
    if state.shape != (size, 8) or actions.shape != (size, 7):
        raise ValueError(f"Expected state8/action7, got {state.shape}/{actions.shape}: {path}")
    if not np.isfinite(state).all() or not np.isfinite(actions).all():
        raise ValueError(f"Nonfinite state/action: {path}")
    chosen = rows[::stride]
    def decode_row(row):
        return np.stack([_decode_image(row[camera], path) for camera in cameras])
    if decode_workers > 1:
        with ThreadPoolExecutor(max_workers=decode_workers) as executor:
            images = np.stack(list(executor.map(decode_row, chosen)))
    else:
        images = np.stack([decode_row(row) for row in chosen])
    if images.ndim != 5 or images.shape[-1] != 3:
        raise ValueError(f"Invalid images: {path}")
    return RawEpisode(
        images=np.ascontiguousarray(images), state=np.ascontiguousarray(state[::stride]),
        actions=np.ascontiguousarray(actions[::stride]), source_num_frames=size,
        source_fps=source_fps, stride=stride, frame_indices=indices[::stride].copy(),
        episode_index=int(episode_ids[0]),
    )


class EpisodeReader:
    def __init__(
        self, dataset_root: str | Path, cameras: tuple[str, ...] = ("image", "wrist_image"),
        *, stride: int = 2, cache_episodes: int = 4, decode_workers: int = 4,
    ):
        self.root = Path(dataset_root).resolve()
        self.cameras = cameras
        self.stride = stride
        self.cache_episodes = cache_episodes
        self.decode_workers = decode_workers
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.source_fps = self.info.get("fps")
        if (self.source_fps, stride) != (10, 1):
            raise ValueError("Expected native 10 Hz data read with stride 1")
        features = self.info["features"]
        if features["state"]["shape"] != [8] or features["actions"]["shape"] != [7]:
            raise ValueError("The reader requires raw state8/action7")
        if len(cameras) != 2 or any(camera not in features for camera in cameras):
            raise ValueError("Exactly two declared policy cameras are required")
        self._cache: OrderedDict[int, RawEpisode] = OrderedDict()
        self._lengths: dict[int, int] = {}

    def path(self, episode_index: int) -> Path:
        if not isinstance(episode_index, int) or not 0 <= episode_index < self.info["total_episodes"]:
            raise ValueError(f"Episode index outside dataset: {episode_index}")
        chunks_size = int(self.info.get("chunks_size", 1000))
        pattern = self.info["data_path"]
        return self.root / pattern.format(
            episode_chunk=episode_index // chunks_size, episode_index=episode_index,
        )

    def require_train(self, episode_index: int) -> None:
        explicit = self.info.get("explicit_split_file")
        if explicit:
            if not hasattr(self, "_explicit_train_ids"):
                path = (self.root / explicit).resolve()
                if not path.is_relative_to(self.root.resolve()):
                    raise ValueError("Explicit split must be inside the dataset")
                document = json.loads(path.read_text())
                train = [i for color in document["colors"].values() for i in color["train_episodes"]]
                dev = [i for color in document["colors"].values() for i in color["development_episodes"]]
                if len(set(train)) != len(train) or len(set(dev)) != len(dev) or set(train) & set(dev):
                    raise ValueError("Explicit training/development split overlaps or duplicates episodes")
                self._explicit_train_ids = frozenset(train)
            if episode_index not in self._explicit_train_ids:
                raise ValueError(f"Episode {episode_index} excluded from explicit training split")
            return
        split = self.info.get("splits", {}).get("train")
        if not isinstance(split, str) or ":" not in split:
            raise ValueError(f"Dataset is not an explicitly declared train root: {self.root}")
        first, last = (int(value) for value in split.split(":"))
        if not first <= episode_index < last:
            raise ValueError(f"Episode {episode_index} is not in train split of {self.root}")

    def source_length(self, episode_index: int) -> int:
        import pyarrow.parquet as pq

        if episode_index not in self._lengths:
            self._lengths[episode_index] = pq.ParquetFile(self.path(episode_index)).metadata.num_rows
        return self._lengths[episode_index]

    def length(self, episode_index: int) -> int:
        return (self.source_length(episode_index) + self.stride - 1) // self.stride

    def read(self, episode_index: int) -> RawEpisode:
        if episode_index in self._cache:
            self._cache.move_to_end(episode_index)
            return self._cache[episode_index]
        episode = read_episode_path(self.path(episode_index), self.cameras, stride=self.stride,
                                    source_fps=self.source_fps, decode_workers=self.decode_workers)
        if episode.episode_index != episode_index:
            raise ValueError("Requested episode ID differs from Parquet episode_index")
        if len(episode) != self.length(episode_index):
            raise ValueError("Parquet footer and decoded episode length differ")
        if self.cache_episodes > 0:
            self._cache[episode_index] = episode
            while len(self._cache) > self.cache_episodes:
                self._cache.popitem(last=False)
        return episode


@dataclass(frozen=True)
class PairRow:
    suite_id: int
    mode: str
    mode_id: int
    target_dataset: str
    target_episode: int
    support_dataset: str
    support_episode: int
    pair_id: str
    pass_index: int | None = None
    target_length_20hz: int | None = None
    support_length_20hz: int | None = None
    target_length_10hz: int | None = None
    support_length_10hz: int | None = None
    target_length: int | None = None  # native frames of the dataset's own rate (10 Hz)
    support_length: int | None = None
    # Two-demonstration pairs: a second support of the same dataset, prompted after support_episode.
    second_support_episode: int | None = None
    second_support_length: int | None = None

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "PairRow":
        required = ("suite_id", "mode", "mode_id", "target_dataset", "target_episode",
                    "support_dataset", "support_episode", "pair_id")
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"Canonical pair is missing {missing}")
        fields = cls.__dataclass_fields__
        result = cls(**{key: value for key, value in row.items() if key in fields})
        if result.mode not in MODES or result.mode_id != MODES[result.mode]:
            raise ValueError(f"Wrong mode/mode_id: {result}")
        if type(result.mode_id) is not int:
            raise ValueError("mode_id must be an integer")
        if result.suite_id not in (1, 2, 3):
            raise ValueError("Unknown Suite")
        if any(type(value) is not int or value < 0 for value in
               (result.target_episode, *(episode for _, episode in result.support_keys))):
            raise ValueError("Episode IDs must be nonnegative integers")
        if result.second_support_episode == result.support_episode:
            raise ValueError("The two supports of a pair must be different episodes")
        if result.pass_index is not None and (type(result.pass_index) is not int or result.pass_index < 0):
            raise ValueError("pass_index must be a nonnegative integer")
        return result

    @property
    def target_key(self) -> tuple[str, int]:
        return self.target_dataset, self.target_episode

    @property
    def support_keys(self) -> tuple[tuple[str, int], ...]:
        """Every support in prompt order: support_episode, then the optional second support."""
        if self.second_support_episode is None:
            return ((self.support_dataset, self.support_episode),)
        return (self.support_dataset, self.support_episode), (self.support_dataset, self.second_support_episode)


class PairPlan:
    """One canonical pair per target/mode/pass, with reproducible target ordering."""
    def __init__(self, path: str | Path | None, *, suite_id: int, rows: list[dict[str, Any]] | None = None):
        self.path = Path(path) if path is not None else None
        if rows is None:
            if self.path is None:
                raise ValueError("Pair plan requires a JSONL path or canonical rows")
            rows = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
            self.sha256 = file_sha256(self.path)
        else:
            self.sha256 = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.rows = [PairRow.from_dict(row) for row in rows]
        if not self.rows or any(row.suite_id != suite_id for row in self.rows):
            raise ValueError("Empty pair plan or mismatched Suite")
        self._pass_rows: dict[int | None, dict[str, dict[tuple[str, int], PairRow]]] = {}
        for row in self.rows:
            modes = self._pass_rows.setdefault(row.pass_index, {})
            targets = modes.setdefault(row.mode, {})
            if row.target_key in targets:
                raise ValueError(f"Duplicate target/mode/pass in pair plan: {row.target_key}/{row.mode}/{row.pass_index}")
            targets[row.target_key] = row
        for modes in self._pass_rows.values():
            if "object" in modes and "location" in modes and set(modes["object"]) != set(modes["location"]):
                raise ValueError("Object/location must expose exactly the same target episode pool")
            if "match" in modes and "object" in modes and set(modes["match"]) != set(modes["object"]):
                raise ValueError("Match and mismatch conditions must expose the same target pool")

    def modes(self, pass_index: int) -> dict[str, dict[tuple[str, int], PairRow]]:
        result = self._pass_rows.get(pass_index, self._pass_rows.get(None))
        if result is None:
            raise ValueError(f"No pair plan for pass {pass_index}")
        return result

    def groups(self, *, condition: str, pass_index: int, seed: int, target_batch: int) -> list[list[list[PairRow]]]:
        if condition not in CONDITION_MODES or target_batch <= 0:
            raise ValueError("Invalid condition or target batch")
        modes = self.modes(pass_index)
        required = CONDITION_MODES[condition]
        if any(mode not in modes for mode in required):
            raise ValueError(f"Pair plan does not provide modes {required}")
        keys = sorted(modes[required[0]])
        random.Random(f"{seed}:{pass_index}:target-order-v1").shuffle(keys)
        targets = [[modes[mode][key] for mode in required] for key in keys]
        return [targets[first:first + target_batch] for first in range(0, len(targets), target_batch)]


def future_labels(values: np.ndarray, horizon: int) -> np.ndarray:
    """Repeat the final label within THIS episode, never across demo/query boundaries."""
    if values.ndim != 2 or len(values) == 0 or horizon <= 0:
        raise ValueError("Future labels require a nonempty [T,D] episode and positive horizon")
    indices = np.minimum(np.arange(len(values))[:, None] + np.arange(horizon)[None], len(values) - 1)
    return values[indices].copy()


def join_pair(support: RawEpisode | tuple[RawEpisode, ...], target: RawEpisode, *, horizon: int = 16,
              include_observation: bool = True, vision_only_support: bool = False,
              input_ablation: str = "none") -> dict[str, np.ndarray]:
    """One support or several in prompt order; each support keeps its own EOS and future labels."""
    supports = (support,) if isinstance(support, RawEpisode) else tuple(support)
    if not supports or any(item.stride != target.stride or item.source_fps != target.source_fps for item in supports):
        raise ValueError("Support/query sampling rate differs")
    blank = INPUT_ABLATIONS[input_ablation]
    if vision_only_support and blank:
        raise ValueError("vision_only_support and an input ablation are separate experiments")
    from action_codec import blank_support_coordinates, encode
    def with_eos(episode: RawEpisode) -> np.ndarray:
        eos = np.zeros((len(episode), 1), dtype=np.float32)
        eos[-1] = 1.0
        return np.concatenate([encode(episode.state, episode.actions), eos], axis=-1)
    support_length = sum(len(item) for item in supports)
    support_proprio = np.concatenate([future_labels(item.state, horizon) for item in supports])
    support_action = np.concatenate([future_labels(with_eos(item), horizon) for item in supports])
    if vision_only_support:
        # The support contributes images only: its absolute proprio and control coordinates are blanked, so the
        # port it used cannot be copied from numbers. Its EOS flag stays; the target's own signals are untouched.
        support_proprio, support_action = blank_support_coordinates(support_proprio, support_action)
    target_proprio = future_labels(target.state, horizon)
    if "support_state" in blank:
        support_proprio = np.zeros_like(support_proprio)
    if "target_state" in blank:
        target_proprio = np.zeros_like(target_proprio)
    result = {
        "proprio": np.concatenate([support_proprio, target_proprio]),
        "action": np.concatenate([support_action, future_labels(with_eos(target), horizon)]),
        "prompt_mask": np.concatenate([np.zeros(support_length, dtype=np.float32), np.ones(len(target), dtype=np.float32)]),
        "weight_mask": np.ones(support_length + len(target), dtype=np.float32),
    }
    if include_observation:
        if any(item.images is None for item in supports) or target.images is None:
            raise ValueError("Public image batches require materialized saved pixels")
        support_images = [np.zeros_like(item.images) if "support_image" in blank else item.images for item in supports]
        target_images = np.zeros_like(target.images) if "target_image" in blank else target.images
        return {"observation": np.concatenate([*support_images, target_images]), **result}
    return result


def audit_pairs(plan: PairPlan, readers: dict[str, EpisodeReader], *, context: int) -> dict[str, Any]:
    seen_pairs: set[tuple] = set()
    targets: dict[str, set[tuple[str, int]]] = {mode: set() for mode in MODES}
    maximum = 0
    max_pair = None
    for row in plan.rows:
        if row.target_dataset not in readers or row.support_dataset not in readers:
            raise ValueError(f"Pair refers to unbound dataset root: {row}")
        tr, sr = readers[row.target_dataset], readers[row.support_dataset]
        tr.require_train(row.target_episode)
        for _, episode in row.support_keys:
            sr.require_train(episode)
        source_t, source_s = tr.source_length(row.target_episode), sr.source_length(row.support_episode)
        target_len, support_len = tr.length(row.target_episode), sr.length(row.support_episode)
        native_20 = tr.source_fps == 20
        for field, actual in (("target_length_20hz", source_t if native_20 else None),
                              ("support_length_20hz", source_s if native_20 else None),
                              ("target_length_10hz", (source_t + 1) // 2 if native_20 else source_t),
                              ("support_length_10hz", (source_s + 1) // 2 if native_20 else source_s),
                              ("target_length", source_t), ("support_length", source_s)):
            declared = getattr(row, field)
            if declared is not None and declared != actual:
                raise ValueError(f"Pair {row.pair_id} has wrong {field}: {declared} != {actual}")
        if row.second_support_episode is not None:
            second_len = sr.length(row.second_support_episode)
            if row.second_support_length is not None and row.second_support_length != sr.source_length(row.second_support_episode):
                raise ValueError(f"Pair {row.pair_id} has wrong second_support_length")
            support_len += second_len
        if row.target_key in row.support_keys:
            raise ValueError(f"Pair {row.pair_id} prompts the target with itself; every support is another episode")
        length = target_len + support_len
        if length > maximum:
            maximum, max_pair = length, row.pair_id
        if length > context:
            raise ValueError(f"Complete pair {row.pair_id} needs {length} sampled timesteps ({support_len} support+{target_len} target), context={context}; do not truncate")
        targets[row.mode].add(row.target_key)
        seen_pairs.add((row.mode, row.target_key, row.support_keys))
    return {
        "schema": "icrt_v2_data_audit_v1", "pair_sha256": plan.sha256,
        "pair_rows": len(plan.rows), "unique_pairs": len(seen_pairs),
        "unique_targets_by_mode": {mode: len(keys) for mode, keys in targets.items()},
        "source_fps": next(iter(readers.values())).source_fps, "stride": next(iter(readers.values())).stride,
        "effective_fps": next(iter(readers.values())).source_fps / next(iter(readers.values())).stride,
        "action_resampling": "zero_order_hold" if next(iter(readers.values())).stride == 2 else "native",
        "maximum_complete_pair_length": maximum, "maximum_pair_id": max_pair,
        "context": context, "support_truncation": False,
        # Only two-demonstration plans add this key; single-support audits keep their fields.
        **({"supports_per_pair": sorted({len(row.support_keys) for row in plan.rows})}
           if any(row.second_support_episode is not None for row in plan.rows) else {}),
        "cameras": list(next(iter(readers.values())).cameras),
        "dataset_info_sha256": {name: file_sha256(reader.root / "meta/info.json") for name, reader in readers.items()},
    }
