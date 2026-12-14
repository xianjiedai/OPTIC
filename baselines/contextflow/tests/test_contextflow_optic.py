"""CPU tests of the ContextFlow adapter: pairs, text, the training samples, the server's inputs, the empty context and
the protocol."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest

from contextflow_optic import check, norm_stats, pairs, policy_server, suites, train_config

REPOSITORY = Path(__file__).resolve().parents[3]
SERVER = policy_server.Server


@pytest.mark.parametrize("suite", suites.SUITES)
def test_the_benchmark_pairs_cover_training_and_unified_merges_object_then_location(suite):
    document = json.loads((REPOSITORY / f"benchmarks/suite{suite}/training_pairs.json").read_text())
    n = len(document["conditions"]["match"])
    for model in ("match", "object", "location"):
        rows = pairs.load(suite, model)
        assert [t for t, _ in rows] == list(range(n))
        assert all(t not in s and all(0 <= x < n for x in s) for t, s in rows)
    obj, loc = dict(pairs.load(suite, "object")), dict(pairs.load(suite, "location"))
    unified = pairs.load(suite, "unified")
    assert [t for t, _ in unified] == [t for t, _ in pairs.load(suite, "object")]
    assert all(s == obj[t] + loc[t] for t, s in unified)


def test_recipe(suite_files, tmp_path):
    config = train_config.make(suite=3, model="object", text="fixed", data_dir=suite_files, run_dir=tmp_path,
                               exp_name="t")
    assert config.num_train_steps == 35_000 and config.lr_schedule.decay_steps == 35_000
    assert config.lr_schedule.warmup_steps == 1_000 and config.lr_schedule.peak_lr == 2.5e-5
    assert config.batch_size == 32 and config.seed == 42 and config.num_workers == 8
    assert config.data.sample_frames == 8 and config.data.sample_actions == 128 and config.model.action_horizon == 50


def test_pair_check(suite_files):
    for model in suites.MODELS:
        report = pairs.audit(3, model, suite_files)
        assert report["ok"], report
    assert pairs.audit(3, "unified", suite_files)["supports_per_target"] == {"5": 12}


@pytest.fixture(scope="module")
def run_dir(fake, tmp_path_factory):
    """A run directory with the statistics of the synthetic training episodes (as train --stats-only writes them)."""
    run = tmp_path_factory.mktemp("run")
    data = fake[0]
    for model in suites.MODELS:
        config = train_config.make(suite=3, model=model, text=suites.DEFAULT_TEXT[model], data_dir=data,
                                   run_dir=run, exp_name="t", num_workers=0)
        stats, receipt = norm_stats.compute(data, suites.train_episodes(data))
        norm_stats.write(train_config.norm_stats_dir(config), stats, receipt)
    return run


@pytest.mark.parametrize("model,text", [("location", "fixed"), ("unified", "description")])
def test_samples_use_the_pairs_and_the_text(suite_files, run_dir, model, text):
    config = train_config.make(suite=3, model=model, text=text, data_dir=suite_files, run_dir=run_dir,
                               exp_name="t", num_workers=0)
    dataset = config.data.build_dataset(config.model)
    expanded = pairs.expand(pairs.load(3, model))
    instructions = suites.instructions(suite_files)
    seen = set()
    for index in range(len(dataset)):
        target, _, support = dataset.sample_key(index)
        seen.add((target, support))
    assert seen == set(expanded)
    for index in (0, len(dataset) // 2, len(dataset) - 1):
        target, _, support = dataset.sample_key(index)
        item = dataset[index]
        assert int(item["episode_index"]) == target and int(item["selected_episode"][0]) == support
        assert item["prompt"] == (suites.FIXED_TEXT if text == "fixed" else instructions[target])


def run_check(data, run, model, build):
    check.build_observation = build
    try:
        return check.run(argparse.Namespace(suite=3, model=model, text=None, data=data, run_dir=run, samples=6,
                                            seed=1))
    finally:
        check.build_observation = policy_server.build_observation


@pytest.mark.parametrize("model", ["match", "unified"])
def test_server_inputs_equal_training_inputs(suite_files, run_dir, model):
    report = run_check(suite_files, run_dir, model, policy_server.build_observation)
    assert report["ok"], report["mismatches"][:3]


@pytest.mark.parametrize("change", ["text", "state", "image"])
def test_the_check_catches_a_server_difference(suite_files, run_dir, change):
    good = policy_server.build_observation

    def build(image, wrist, state, text, demo):
        if change == "text":
            text = text + " now"
        if change == "state":
            state = np.asarray(state) + 1e-3
        if change == "image":
            image = image[::-1, ::-1]
        return good(image, wrist, state, text, demo)

    assert not run_check(suite_files, run_dir, "match", build)["ok"]


class FakePolicy:
    def __init__(self):
        self.calls, self._rng = [], None

    def infer(self, observation):
        self.calls.append(observation)
        return {"actions": np.tile(np.arange(50, dtype=np.float32)[:, None] + 100 * len(self.calls), (1, 7))}


def fake_server(text, replan=5, empty_context=False):
    server = SERVER.__new__(SERVER)
    server.policy, server.replan, server.text_mode, server.identity = FakePolicy(), replan, text, {"model": "fake"}
    server.empty_context = empty_context
    server.reader = policy_server.SupportReader(8, 128, 50)
    server.demo = server.text = server.chunk = None
    server.step = 0
    return server


def observation_request(shape=(32, 32, 3)):
    image = check.encode_png(np.zeros(shape, np.uint8))
    return {"operation": "predict", "observation": {"state": [0.0] * 8,
                                                     "images_png_base64": {"image": image, "wrist_image": image}}}


def test_server_replans_and_uses_the_text(suite_files):
    path = str(norm_stats.episode_parquet(suite_files, 7))
    server = fake_server("description")
    with pytest.raises(ValueError):
        server.handle({"operation": "reset", "support_path": path, "mode_id": 0, "seed": 1})
    with pytest.raises(ValueError):
        server.handle({"operation": "reset", "support_path": [path, path], "mode_id": 0, "seed": 1,
                       "instruction": "x"})
    reply = server.handle({"operation": "reset", "support_path": path, "mode_id": 0, "seed": 1, "instruction": "x"})
    assert reply["support_episode"] == 7 and reply["instruction"] == "x"
    firsts = [server.handle(observation_request())["actions"][0][0] for _ in range(11)]
    assert firsts == [100, 101, 102, 103, 104, 200, 201, 202, 203, 204, 300] and len(server.policy.calls) == 3
    assert server.policy.calls[0]["prompt"] == "x"
    fixed = fake_server("fixed")
    reply = fixed.handle({"operation": "reset", "support_path": path, "mode_id": 1, "seed": 2, "instruction": "x"})
    assert reply["instruction"] == suites.FIXED_TEXT
    fixed.handle(observation_request())
    assert fixed.policy.calls[0]["prompt"] == suites.FIXED_TEXT


def test_empty_context_reads_no_support(tmp_path):
    server = fake_server("fixed", empty_context=True)
    for support in (str(tmp_path / "missing.parquet"), [str(tmp_path / "a.parquet"), str(tmp_path / "b.parquet")]):
        reply = server.handle({"operation": "reset", "support_path": support, "mode_id": 0, "seed": 1})
        assert reply["support_episode"] is None and reply["instruction"] == suites.FIXED_TEXT
    server.handle(observation_request())
    demo = server.policy.calls[0]
    images = demo["dem_prompt_images"]
    assert images["image"].shape == images["wrist_image"].shape == (8, 256, 256, 3)
    assert not images["image"].any() and not images["wrist_image"].any()
    assert demo["dem_prompt_states"].shape == (128, 8) and demo["dem_prompt_actions"].shape == (128, 7)
    assert not demo["dem_prompt_states"].any() and not demo["dem_prompt_actions"].any()
    assert demo["selected_episode"].tolist() == [-1]


def test_empty_context_masks_only_the_demonstration(suite_files, run_dir):
    """Through the server's real input transforms: every demonstration mask False, every other input unchanged."""
    config = train_config.make(suite=3, model="match", text="fixed", data_dir=suite_files, run_dir=run_dir,
                               exp_name="t", num_workers=0)
    stats = config.data.create(config.assets_dirs, config.model).norm_stats
    policy = FakePolicy()
    policy._input_transform = check.policy_input_transform(config, stats)
    plain = policy._input_transform
    policy_server.install_empty_context(policy)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    observation = policy_server.build_observation(image, image[::-1], rng.normal(size=8), suites.FIXED_TEXT,
                                                  policy_server.empty_demo(8, 128))
    full, empty = dict(check.flatten(plain(dict(observation)))), dict(check.flatten(policy._input_transform(dict(observation))))
    masks = [k for k in full if k.startswith(("dem_prompt_images_mask/", "dem_prompt_all_states_mask",
                                              "dem_prompt_all_actions_mask"))]
    assert len(masks) == 5 and set(full) == set(empty)
    assert all(np.asarray(full[k]).any() for k in masks if not k.endswith("right_wrist_0_rgb"))
    assert not any(np.asarray(empty[k]).any() for k in masks)
    for key in set(full) - set(masks):
        assert np.array_equal(np.asarray(full[key]), np.asarray(empty[key])), key


def test_support_path_must_be_an_episode_of_a_dataset(suite_files, tmp_path):
    root, episode = policy_server.SupportReader.locate(str(norm_stats.episode_parquet(suite_files, 3)))
    assert (root, episode) == (suite_files.resolve(), 3)
    with pytest.raises(ValueError):
        policy_server.SupportReader.locate(str(tmp_path / "episode_000003.parquet"))


@pytest.mark.parametrize("text,empty", [("fixed", False), ("description", False), ("fixed", True)])
def test_ready_file_and_protocol(suite_files, tmp_path, monkeypatch, text, empty):
    """main() with the model stubbed: the ready file (extras only for description models) and one case."""
    from optic.policy import PolicyClient

    class Stub:
        def __init__(self, checkpoint, suite, model, text_mode, replan, dtype, empty_context):
            self.inner = fake_server(text_mode, replan, empty_context)
            self.identity = {"model": "contextflow", "text": text_mode, "empty_context": empty_context}

        def warm_up(self):
            pass

        def handle(self, request):
            return self.inner.handle(request)

    monkeypatch.setattr(policy_server, "Server", Stub)
    ready = tmp_path / f"ready_{text}.json"
    monkeypatch.setattr("sys.argv", ["policy_server", "--checkpoint", str(tmp_path), "--suite", "3", "--text", text,
                                     "--ready", str(ready)] + ["--empty-context"] * empty)
    thread = threading.Thread(target=policy_server.main, daemon=True)
    thread.start()
    for _ in range(100):
        if ready.exists():
            break
        time.sleep(0.05)
    record = json.loads(ready.read_text())
    assert record.get("extras") == ({"instruction": True} if text == "description" else None)
    assert record["empty_context"] is empty
    client = PolicyClient("127.0.0.1", record["port"], timeout_seconds=30)
    path = str(norm_stats.episode_parquet(suite_files, 5))
    reply = client.request({"operation": "reset", "support_path": path, "mode_id": 0, "seed": 3, "stride": 1,
                            "instruction": "insert the plug"})
    assert reply["support_episode"] == (None if empty else 5)
    image = np.zeros((256, 256, 3), np.uint8)
    actions = client.predict({"state": np.zeros(8, np.float32), "image": image, "wrist_image": image})
    assert actions.shape == (50, 7)
    client.record_executed_action(actions[0])
    client.close()
    thread.join(timeout=10)
    assert not thread.is_alive()
