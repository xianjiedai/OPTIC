"""Train-only sparse JPEG materialization with unchanged numeric contracts.

Parquet IO is row-group/column granular. A partially needed camera chunk can
still contain cached JPEG bytes on disk; only missing payloads are converted
to Python and decoded. Completely cached camera columns/row groups are skipped.
"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from pair_data import RawEpisode, _decode_image, join_pair
from feature_cache import image_keys


class SparseEpisodeSource:
    def __init__(self, readers, *, signals_cache_mib=256):
        if not 0 < signals_cache_mib <= 256:
            raise ValueError("Numeric signal cache must be bounded at no more than 256 MiB")
        self.readers = readers
        self.capacity_bytes = int(signals_cache_mib * 1024 ** 2)
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.file_identities = {}
        shapes = {tuple(reader.info["features"][camera]["shape"])
                  for reader in readers.values() for camera in reader.cameras}
        if len(shapes) != 1:
            raise ValueError("Policy cameras must have the same saved H,W,3 shape")
        self.image_shape = shapes.pop()
        if len(self.image_shape) == 3 and self.image_shape[0] == 3 and self.image_shape[-1] != 3:
            self.image_shape = (self.image_shape[1], self.image_shape[2], 3)  # Suite 2 declares (3, H, W); frames decode as H, W, 3
        if len(self.image_shape) != 3 or self.image_shape[-1] != 3:
            raise ValueError("Expected declared saved H,W,3 RGB camera shape")
        self.counters = {"signals_reads": 0, "signals_hits": 0,
                         "camera_row_groups_read": 0, "encoded_payloads_materialized": 0,
                         "images_decoded": 0, "cached_published_images_skipped": 0,
                         "synthetic_padding_images": 0, "sparse_batches": 0}

    def _checked_path(self, role, episode_index):
        reader = self.readers[role]
        reader.require_train(episode_index)
        path = reader.path(episode_index)
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if path in self.file_identities and self.file_identities[path] != identity:
            raise ValueError(f"Published episode changed while frozen features are cached: {path}")
        self.file_identities[path] = identity
        return path

    def signals(self, role, episode_index):
        import pyarrow.parquet as pq

        reader = self.readers[role]
        path = self._checked_path(role, episode_index)
        key = (path, reader.stride)
        if key in self.cache:
            self.counters["signals_hits"] += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        # No image columns are read for numeric validation/supervision.
        rows = pq.read_table(path, columns=["state", "actions", "frame_index", "timestamp", "episode_index"]).to_pylist()
        if not rows:
            raise ValueError(f"Empty episode: {path}")
        size = len(rows)
        indices = np.asarray([row["frame_index"] for row in rows]).reshape(-1)
        if not np.array_equal(indices, np.arange(size)):
            raise ValueError(f"Noncontiguous frame_index in {path}")
        ids = np.asarray([row["episode_index"] for row in rows]).reshape(-1)
        if len(np.unique(ids)) != 1 or int(ids[0]) != episode_index:
            raise ValueError(f"Requested episode ID differs from Parquet episode_index: {path}")
        times = np.asarray([row["timestamp"] for row in rows], dtype=np.float64).reshape(-1)
        if not np.allclose(times, indices / reader.source_fps, atol=2e-5, rtol=1e-6):
            raise ValueError(f"Timestamp does not match declared native {reader.source_fps} Hz: {path}")
        state = np.asarray([row["state"] for row in rows], dtype=np.float32)
        actions = np.asarray([row["actions"] for row in rows], dtype=np.float32)
        if state.shape != (size, 8) or actions.shape != (size, 7):
            raise ValueError(f"Expected state8/action7: {path}")
        if not np.isfinite(state).all() or not np.isfinite(actions).all():
            raise ValueError(f"Nonfinite state/action: {path}")
        if size != reader.source_length(episode_index):
            raise ValueError(f"Parquet footer and signal length differ: {path}")
        episode = RawEpisode(images=None, state=np.ascontiguousarray(state[::reader.stride]),
                             actions=np.ascontiguousarray(actions[::reader.stride]),
                             source_num_frames=size, source_fps=reader.source_fps, stride=reader.stride,
                             frame_indices=indices[::reader.stride].copy(), episode_index=episode_index)
        self.counters["signals_reads"] += 1
        byte_count = sum(value.nbytes for value in (episode.state, episode.actions, episode.frame_indices))
        if byte_count <= self.capacity_bytes:
            while self.cache_bytes + byte_count > self.capacity_bytes:
                _, previous = self.cache.popitem(last=False)
                self.cache_bytes -= sum(value.nbytes for value in (previous.state, previous.actions, previous.frame_indices))
            self.cache[key] = episode
            self.cache_bytes += byte_count
        return episode

    def materialize(self, keys):
        import pyarrow as pa
        import pyarrow.parquet as pq

        requested = {}
        pixels = {}
        for key in keys:
            if key[0] == "suffix_padding_raw_zero":
                pixels[key] = np.zeros(self.image_shape, dtype=np.uint8)
                self.counters["synthetic_padding_images"] += 1
                continue
            if key[0] != "published_frame":
                raise ValueError("Unknown sparse pixel key domain")
            _, role, episode, frame, camera = key
            reader = self.readers[role]
            if camera not in reader.cameras or frame % reader.stride or not 0 <= frame < reader.source_length(episode):
                raise ValueError("Sparse image key is outside the declared episode/camera/stride contract")
            requested.setdefault((role, episode), {}).setdefault(camera, []).append((frame, key))
        payloads = []
        for (role, episode), cameras in requested.items():
            path = self._checked_path(role, episode)
            parquet = pq.ParquetFile(path)
            start = 0
            for group_index in range(parquet.num_row_groups):
                count = parquet.metadata.row_group(group_index).num_rows
                needed = {camera: [(frame - start, key) for frame, key in items if start <= frame < start + count]
                          for camera, items in cameras.items()}
                needed = {camera: items for camera, items in needed.items() if items}
                if needed:
                    table = parquet.read_row_group(group_index, columns=list(needed))
                    for camera, items in needed.items():
                        self.counters["camera_row_groups_read"] += 1
                        selected = table[camera].take(pa.array([index for index, _ in items], type=pa.int64())).to_pylist()
                        payloads.extend((key, value, path) for (_, key), value in zip(items, selected))
                start += count
        self.counters["encoded_payloads_materialized"] += len(payloads)
        def decode(item):
            key, value, path = item
            image = _decode_image(value, path)
            if image.shape != self.image_shape:
                raise ValueError(f"Saved camera shape differs from metadata: {path}")
            return key, image
        workers = max(reader.decode_workers for reader in self.readers.values())
        if workers > 1 and payloads:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                pixels.update(executor.map(decode, payloads))
        else:
            pixels.update(map(decode, payloads))
        self.counters["images_decoded"] += len(payloads)
        if set(pixels) != set(keys):
            raise RuntimeError("Sparse materialization failed to produce all uncached real pixels")
        return pixels

    def build_batch(self, rows, preprocessor, device, *, padded_length, chunk_steps, feature_cache,
                    vision_only_support=False, input_ablation="none"):
        import torch

        joined = [join_pair(tuple(self.signals(role, episode) for role, episode in row.support_keys),
                            self.signals(row.target_dataset, row.target_episode),
                            horizon=16, include_observation=False, vision_only_support=vision_only_support,
                            input_ablation=input_ablation)
                  for row in rows]
        arrays = {}
        for name in joined[0]:
            shape = (len(rows), padded_length, *joined[0][name].shape[1:])
            arrays[name] = np.zeros(shape, dtype=joined[0][name].dtype)
            for index, item in enumerate(joined):
                if len(item[name]) > padded_length:
                    raise ValueError("Complete support/query exceeds agreed padding bucket")
                arrays[name][index, :len(item[name])] = item[name]
        keys = image_keys(rows, self.readers, padded_length, input_ablation)
        unique = list(dict.fromkeys(keys))
        missing = [key for key in unique if not feature_cache.contains(key)]
        self.counters["cached_published_images_skipped"] += sum(
            key[0] == "published_frame" and feature_cache.contains(key) for key in unique)
        pixels = self.materialize(missing)
        width = chunk_steps * len(rows) * len(self.readers[rows[0].target_dataset].cameras)
        processed = []
        for first in range(0, len(missing), width):
            block = np.stack([pixels[key] for key in missing[first:first + width]])
            raw = torch.from_numpy(block)[None, :, None].to(device)
            processed.append(preprocessor(raw).reshape(-1, 3, 224, 224))
        sparse_images = torch.cat(processed) if processed else torch.empty((0, 3, 224, 224), dtype=torch.float32, device=device)
        batch = {name: torch.from_numpy(value).to(device) for name, value in arrays.items()}
        # Only the encoder wrapper sees this placeholder. Its explicit key guard
        # refuses to encode it for any absent real feature. All misses have real
        # decoded and identically preprocessed pixels in sparse_images.
        cameras = len(self.readers[rows[0].target_dataset].cameras)
        batch["observation"] = torch.zeros((len(rows), padded_length, cameras, 3, 1, 1), dtype=torch.float32, device=device)
        batch["mode_id"] = torch.tensor([row.mode_id for row in rows], dtype=torch.long, device=device)
        feature_cache.set_sparse_inputs(keys, missing, sparse_images)
        self.counters["sparse_batches"] += 1
        return batch

    def stats(self):
        return {**self.counters, "signals_resident_bytes": self.cache_bytes,
                "signals_capacity_bytes": self.capacity_bytes, "signals_entries": len(self.cache),
                "jpeg_pixels_preserve_original_direction": True,
                "parquet_io_granularity": "column_row_group",
                "partial_camera_chunk_may_contain_cached_bytes_on_disk": True}
