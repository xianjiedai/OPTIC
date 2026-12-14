"""The policy session's context: one or two supports, input ablations and the empty context (CPU, fake model)."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import base64
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "icrt_optic/_training"), str(ROOT)]

torch = pytest.importorskip("torch")
pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")
from PIL import Image  # noqa: E402

from icrt_optic._evaluation.session import OpticIcrtSession  # noqa: E402
from icrt_optic._training.action_codec import select_codec  # noqa: E402


def png(value: int) -> dict:
    stream = BytesIO()
    Image.fromarray(np.full((4, 4, 3), value, np.uint8)).save(stream, format="PNG")
    return {"bytes": stream.getvalue(), "path": None}


def support(path: Path, length: int, value: int) -> str:
    rng = np.random.default_rng(value)
    table = pa.table({"image": [png(value)] * length, "wrist_image": [png(value + 1)] * length,
                      "state": rng.uniform(-0.2, 0.2, (length, 8)).astype(np.float32).tolist(),
                      "actions": rng.uniform(-0.5, 0.5, (length, 7)).astype(np.float32).tolist()})
    pq.write_table(table, path)
    return str(path)


class FakeModel:
    def __init__(self):
        self.calls = []

    def reset(self, action_exec_horizon):
        pass

    def modules(self):
        return []

    def forward_inference(self, data, start_pos):
        self.calls.append((start_pos, {key: value.clone() for key, value in data.items()}))


def session(ablation: str = "none", intervention: str = "none") -> OpticIcrtSession:
    select_codec("delta", fps=10)
    s = OpticIcrtSession.__new__(OpticIcrtSession)
    s.torch, s.device, s.model, s.precision = torch, torch.device("cpu"), FakeModel(), "fp32"
    s.preprocessor = lambda images: images.float()
    s.binding = {"stride": 1, "condition": "location", "passes": 20, "suite_id": 1,
                 **({"input_ablation": ablation} if ablation != "none" else {})}
    s.completed_passes, s.trained_context_frames, s.checkpoint_sha256 = 20, 512, "sha"
    s.test_support_intervention = intervention
    s.last_observation = s.last_action = None
    return s


def test_two_supports_fill_the_context_in_order(tmp_path: Path) -> None:
    s = session()
    first, second = support(tmp_path / "a.parquet", 20, 10), support(tmp_path / "b.parquet", 5, 50)
    receipt = s.reset([first, second], 1, 0, 1)
    assert receipt["support_count"] == 2 and receipt["support_native_frames"] == 25 and s.start_pos == 50
    assert [start for start, _ in s.model.calls] == [0, 32, 40]  # chunks of 16 frames, two tokens per frame
    eos = torch.cat([data["action"][0, :, -1] for _, data in s.model.calls])
    assert torch.nonzero(eos).flatten().tolist() == [19, 24]  # each support ends with its own EOS
    assert "support_count" not in session().reset(first, 1, 0, 1)


def test_ablations_zero_the_trained_streams(tmp_path: Path) -> None:
    path = support(tmp_path / "a.parquet", 6, 10)
    for ablation, zero, kept in (("all_state", "proprio", "observation"), ("all_image", "observation", "proprio")):
        s = session(ablation)
        assert s.reset(path, 1, 0, 1)["input_ablation"] == ablation
        (_, data), = s.model.calls
        assert not data[zero].any() and data[kept].any() and data["action"].any()
    observation = {"state": [0.5] * 8, "images_png_base64": {"image": base64.b64encode(png(200)["bytes"]).decode()}}
    blank = session("all_image")._blank_target(observation)
    with Image.open(BytesIO(base64.b64decode(blank["images_png_base64"]["image"]))) as image:
        assert not np.asarray(image).any()
    assert session("all_state")._blank_target(observation)["state"] == [0.0] * 8
    assert session()._blank_target(observation) is observation


def test_only_completed_pass_20_checkpoints_are_served(tmp_path: Path) -> None:
    path = support(tmp_path / "a.parquet", 6, 10)
    s = session()
    s.completed_passes = 10
    with pytest.raises(ValueError, match="pass-20"):
        s.reset(path, 1, 0, 1)
    s = session()
    s.binding["passes"] = 10
    with pytest.raises(ValueError, match="pass-20"):
        s.reset(path, 1, 0, 1)


def test_empty_context_reads_no_support(tmp_path: Path) -> None:
    s = session(intervention="empty")
    receipt = s.reset(str(tmp_path / "missing.parquet"), 0, 0, 1)
    assert s.model.calls == [] and s.start_pos == 0
    assert receipt["support_encoded_frames"] == 0 and receipt["test_support_intervention"] == "empty"
