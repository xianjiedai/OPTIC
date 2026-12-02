"""Bounded, native-dtype CPU LRU of frozen pre-attention ViT patch features.

The cache contains no trainable pooling, normalization, or proprioceptive
features. Keys refer to original published frame indices, never to a position
in a concatenated support/query batch. Padding has its own key domain.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Hashable


class FrozenFeatureCache:
    def __init__(self, *, encoder, original_forward, capacity_gib: float, chunk_images: int, identity: str):
        if capacity_gib <= 0 or chunk_images < 1:
            raise ValueError("Require positive CPU cache capacity and encoder chunk size")
        self.encoder = encoder
        self.original_forward = original_forward
        self.capacity_bytes = int(capacity_gib * (1024 ** 3))
        self.chunk_images = chunk_images
        self.identity = identity
        self.entries: OrderedDict[Hashable, object] = OrderedDict()
        self.keys = None
        self.bytes = 0
        self.peak_bytes = 0
        self.requests = 0
        self.hits = 0
        self.misses = 0
        self.within_batch_duplicates = 0
        self.evictions = 0
        self.feature_dtype = None
        self.autocast_identity = None
        self.sparse_inputs = None

    def set_keys(self, keys):
        self.keys = tuple((self.identity, key) for key in keys)
        self.sparse_inputs = None

    def contains(self, key):
        return (self.identity, key) in self.entries

    def set_sparse_inputs(self, keys, materialized_keys, images):
        self.set_keys(keys)
        materialized_keys = tuple((self.identity, key) for key in materialized_keys)
        if len(materialized_keys) != len(images) or len(set(materialized_keys)) != len(materialized_keys):
            raise ValueError("Sparse encoder inputs require one real image per unique materialized key")
        self.sparse_inputs = (images, {key: index for index, key in enumerate(materialized_keys)})

    def _put(self, key, feature):
        size = feature.numel() * feature.element_size()
        if size > self.capacity_bytes:
            return
        while self.bytes + size > self.capacity_bytes:
            _, previous = self.entries.popitem(last=False)
            self.bytes -= previous.numel() * previous.element_size()
            self.evictions += 1
        self.entries[key] = feature
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)

    def forward(self, images):
        import torch

        if self.encoder.training or any(parameter.requires_grad for parameter in self.encoder.parameters()):
            raise RuntimeError("Frozen feature caching requires an eval-only frozen encoder")
        leading = images.shape[:-3]
        flat = images.reshape(-1, *images.shape[-3:])
        keys, self.keys = self.keys, None
        sparse, self.sparse_inputs = self.sparse_inputs, None
        if keys is None or len(keys) != len(flat):
            raise ValueError("Image cache keys must match this complete B,T,camera forward")
        autocast = (torch.is_autocast_enabled(images.device.type),
                    str(torch.get_autocast_dtype(images.device.type)), str(images.dtype))
        if self.autocast_identity is None:
            self.autocast_identity = autocast
        elif autocast != self.autocast_identity:
            raise ValueError("Encoder autocast/dtype changed within a cache identity")

        # Keep this forward's references alive even if the LRU evicts them while
        # inserting other misses. The extra live memory is bounded by one batch.
        features = {}
        missing = []
        seen = set()
        for index, key in enumerate(keys):
            self.requests += 1
            if key in seen:
                self.within_batch_duplicates += 1
                continue
            seen.add(key)
            if key in self.entries:
                self.hits += 1
                self.entries.move_to_end(key)
                features[key] = self.entries[key]
            else:
                self.misses += 1
                missing.append((index, key))
        if sparse is not None:
            materialized, positions = sparse
            if materialized.device != flat.device or materialized.dtype != flat.dtype:
                raise ValueError("Sparse preprocessed pixels must share observation device and native input dtype")
            absent = [key for _, key in missing if key not in positions]
            if absent:
                raise RuntimeError("Uncached image key has no verified real pixels; refusing placeholder encoding")
        with torch.no_grad():
            for first in range(0, len(missing), self.chunk_images):
                subset = missing[first:first + self.chunk_images]
                selected = torch.tensor([positions[key] if sparse is not None else index
                                         for index, key in subset], device=flat.device, dtype=torch.long)
                actual_images = materialized.index_select(0, selected) if sparse is not None else flat.index_select(0, selected)
                encoded = self.original_forward(actual_images).detach()
                # Preserve the actual encoder output dtype. Under bf16 autocast,
                # ViT residuals can still be FP32; quantizing them is not allowed.
                cpu = encoded.to("cpu")
                if self.feature_dtype is None:
                    self.feature_dtype = str(cpu.dtype)
                elif str(cpu.dtype) != self.feature_dtype:
                    raise ValueError("Encoder feature dtype changed within the cache")
                for index, (_, key) in enumerate(subset):
                    # Own each image's storage: evicting one image must release
                    # its bytes independently of other images in this chunk.
                    feature = cpu[index].clone().contiguous()
                    features[key] = feature
                    self._put(key, feature)
                del cpu, encoded, selected, actual_images
            example = features[keys[0]]
            result = torch.empty((len(flat), *example.shape), dtype=example.dtype, device=flat.device)
            for first in range(0, len(keys), self.chunk_images):
                block = torch.stack([features[key] for key in keys[first:first + self.chunk_images]])
                result[first:first + len(block)].copy_(block)
        return result.reshape(*leading, *result.shape[1:])

    def stats(self):
        unique = self.hits + self.misses
        return {
            "capacity_bytes": self.capacity_bytes, "resident_bytes": self.bytes,
            "peak_resident_bytes": self.peak_bytes, "entries": len(self.entries),
            "requests": self.requests, "hits": self.hits, "misses": self.misses,
            "within_batch_duplicates": self.within_batch_duplicates,
            "evictions": self.evictions, "unique_hit_fraction": self.hits / unique if unique else 0.0,
            "feature_dtype": self.feature_dtype, "precision": "native_lossless",
            "storage": "bounded_cpu_ram_lru_no_disk", "identity": self.identity,
        }


def image_keys(rows, readers, padded_length, input_ablation="none"):
    """B,T,camera order; support/query share keys for the same original frame.

    A frame zeroed by an input ablation is the raw-zero padding image and shares its key."""
    from pair_data import INPUT_ABLATIONS
    blank = INPUT_ABLATIONS[input_ablation]
    keys = []
    for row in rows:
        actual = 0
        for part, role, episode_index in (*(("support", *key) for key in row.support_keys),
                                          ("target", row.target_dataset, row.target_episode)):
            reader = readers[role]
            for source_frame in range(0, reader.source_length(episode_index), reader.stride):
                if f"{part}_image" in blank:
                    keys.extend(("suffix_padding_raw_zero", camera) for camera in reader.cameras)
                else:
                    keys.extend(("published_frame", role, episode_index, source_frame, camera)
                                for camera in reader.cameras)
                actual += 1
        if actual > padded_length:
            raise ValueError("Cannot key a truncated complete support/query sequence")
        cameras = readers[row.target_dataset].cameras
        for _ in range(padded_length - actual):
            keys.extend(("suffix_padding_raw_zero", camera) for camera in cameras)
    return keys
