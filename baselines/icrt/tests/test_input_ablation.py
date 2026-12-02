"""Input ablations zero exactly the named support/target streams and nothing else, with one or two supports."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest



import action_codec  # noqa: E402
from pair_data import INPUT_ABLATIONS, RawEpisode, join_pair  # noqa: E402
from feature_cache import image_keys  # noqa: E402


def episode(rng, length):
    state = rng.uniform(-0.3, 0.3, (length, 8)).astype(np.float32)
    state[:, 7] = 0.02
    return RawEpisode(images=rng.integers(1, 255, (length, 2, 8, 8, 3), dtype=np.uint8), state=state,
                      actions=rng.uniform(-0.5, 0.5, (length, 7)).astype(np.float32), source_num_frames=length,
                      source_fps=10, stride=1, frame_indices=np.arange(length))


def test_the_ablations_are_state_and_image():
    assert INPUT_ABLATIONS == {"none": (), "all_state": ("support_state", "target_state"),
                               "all_image": ("support_image", "target_image")}


@pytest.mark.parametrize("supports", (1, 2))
@pytest.mark.parametrize("name", INPUT_ABLATIONS)
def test_only_the_named_streams_are_zeroed(name, supports):
    action_codec.select_codec("delta", 10)
    rng = np.random.default_rng(0)
    support = tuple(episode(rng, length) for length in (5, 3)[:supports])
    target = episode(rng, 4)
    s = sum(len(item) for item in support)
    base, result, blank = join_pair(support, target), join_pair(support, target, input_ablation=name), INPUT_ABLATIONS[name]
    streams = {"support_state": ("proprio", slice(None, s)), "target_state": ("proprio", slice(s, None)),
               "support_image": ("observation", slice(None, s)), "target_image": ("observation", slice(s, None))}
    for stream, (key, part) in streams.items():
        if stream in blank:
            assert not result[key][part].any()
        else:
            assert np.array_equal(result[key][part], base[key][part])
    assert np.array_equal(result["action"], base["action"])  # support actions and target labels are untouched

    reader = SimpleNamespace(stride=1, cameras=("image", "wrist_image"), source_length={0: 5, 1: 4, 2: 3}.get)
    row = SimpleNamespace(support_keys=(("d", 0), ("d", 2))[:supports], target_dataset="d", target_episode=1)
    keys = image_keys([row], {"d": reader}, 16, name)
    for part, segment in (("support", keys[:2 * s]), ("target", keys[2 * s:2 * s + 8])):
        domain = "suffix_padding_raw_zero" if f"{part}_image" in blank else "published_frame"
        assert all(key[0] == domain for key in segment)
