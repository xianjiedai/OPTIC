"""optic.extras and its protocol path: the declaration, array encoding, the messages with and without extras, and the
extras of a small MuJoCo model; no dataset or simulator suite. Rendering tests need an offscreen OpenGL context
(MUJOCO_GL=egl or osmesa) and are skipped without one."""
import json
from pathlib import Path
import socket
import sys
import threading

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from optic import evaluate, extras as ex, policy  # noqa: E402

SCENE = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1" group="1"/>
    <camera name="top" pos="0 0 1.5" xyaxes="1 0 0 0 1 0" fovy="45"/>
    <body name="robot0_base" pos="-1 0 0.1">
      <geom name="robot0_link" type="box" size="0.05 0.05 0.05" group="1"/>
      <body name="gripper0_hand" pos="0 0 0.2">
        <geom name="gripper0_pad" type="box" size="0.02 0.02 0.02" group="1"/>
        <site name="gripper0_grip_site" pos="0.01 0.02 0.03" quat="0.9 0.1 0.3 0.2"/>
      </body>
    </body>
    <body name="cup_1_main" pos="0.3 0 0.1">
      <freejoint/>
      <geom name="cup_1_visual" type="box" size="0.05 0.05 0.1" group="1"/>
      <geom name="cup_1_collision" type="box" size="0.07 0.07 0.1" group="0" rgba="1 0 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""


# ------------------------------------------------------------------------------------------------ declaration

def test_arrays_round_trip_bit_for_bit():
    rng = np.random.default_rng(0)
    for array in (rng.integers(0, 256, (8, 6, 3)).astype(np.uint8), rng.normal(size=(8, 6)).astype(np.float32),
                  rng.integers(-1, 300, (8, 6)).astype(np.int16), np.array([np.nan, -0.0, np.inf], np.float32)):
        text = ex.encode_array(array)
        assert isinstance(text, str) and json.loads(json.dumps(text)) == text
        decoded = ex.decode_array(text)
        assert decoded.dtype == array.dtype and decoded.shape == array.shape and decoded.tobytes() == array.tobytes()


def test_float64_poses_round_trip_through_json():
    values = np.random.default_rng(1).normal(size=12)
    assert np.array_equal(np.array(json.loads(json.dumps(values.tolist()))), values)


def test_declaration_defaults_and_errors():
    spec = ex.validate({"cameras": {"agentview": ["depth"]},
                        "add_cameras": {"side": {"position": [1, 0, 1], "look_at": [0, 0, 0]}}})
    assert spec["camera_size"] == 256 and spec["geom_groups"] == [0, 1, 1, 0, 0, 0]
    assert spec["add_cameras"]["side"]["fovy"] == 50 and not spec["instruction"] and spec["sites"] == []
    for bad in ({"camera": {}}, {"cameras": {"agentview": ["normals"]}}, {"cameras": {"agentview": []}},
                {"camera_size": 0}, {"geom_groups": [1, 1]}, {"instruction": "yes"}, {"sites": "gripper0_grip_site"},
                {"add_cameras": {"side": {"position": [1, 0, 1]}}},
                {"add_cameras": {"side": {"position": [1, 0, 1], "look_at": [1, 0, 1]}}}):
        with pytest.raises(ValueError):
            ex.validate(bad)


def test_ready_file_without_extras_declares_none(tmp_path):
    ready = tmp_path / "ready.json"
    ready.write_text(json.dumps({"port": 1234}))
    assert ex.ObservationExtras.from_ready_file(ready) is None
    ready.write_text(json.dumps({"port": 1234, "extras": {"instruction": True}}))
    assert ex.ObservationExtras.from_ready_file(ready).instruction


def test_wait_ready_reports_extras(tmp_path):
    class Running:
        def poll(self):
            return None
    ready = tmp_path / "ready.json"
    ready.write_text(json.dumps({"port": 4321}))
    assert evaluate.wait_ready(ready, Running(), 5, tmp_path / "log") == (4321, False)
    ready.write_text(json.dumps({"port": 4321, "extras": {"sites": ["gripper0_grip_site"]}}))
    assert evaluate.wait_ready(ready, Running(), 5, tmp_path / "log") == (4321, True)


def test_scene_instruction_reads_the_suite_meta(tmp_path):
    (tmp_path / "meta").mkdir()
    rows = [{"episode_index": 7, "instruction": "put the cup in the basket"}, {"episode_index": 8, "instruction": "x"}]
    (tmp_path / "meta/scenes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert ex.scene_instruction(tmp_path, 7) == "put the cup in the basket"


# ------------------------------------------------------------------------------------------------ messages

class Recorder:
    """A policy server that records every request and answers ok (one action of zeros)."""

    def __init__(self, reply_extra: dict | None = None):
        self.requests, self.raw = [], []
        self.reply_extra = reply_extra or {}
        self.server = socket.create_server(("127.0.0.1", 0))
        self.port = self.server.getsockname()[1]
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        connection, _ = self.server.accept()
        with connection:
            while True:
                try:
                    header = policy._receive_exact(connection, 4)
                except ConnectionError:
                    return
                body = policy._receive_exact(connection, int.from_bytes(header, "big"))
                self.raw.append(body)
                request = json.loads(body)
                self.requests.append(request)
                reply = {"status": "ok"}
                if request["operation"] == "predict":
                    reply = {"status": "ok", "actions": [[0.0] * 7], **self.reply_extra}
                policy.send_json(connection, reply)

    def close(self):
        self.thread.join(timeout=5)
        self.server.close()


def observation():
    rng = np.random.default_rng(2)
    return {"image": rng.integers(0, 256, (256, 256, 3)).astype(np.uint8),
            "wrist_image": rng.integers(0, 256, (256, 256, 3)).astype(np.uint8),
            "state": rng.normal(size=8).astype(np.float32)}


def exchange(extras, instruction=None, reply_extra=None):
    server = Recorder(reply_extra)
    client = policy.PolicyClient("127.0.0.1", server.port, extras=extras)
    client.reset("/data/episode_000001.parquet", 0, 17, instruction=instruction)
    obs = observation()
    client.predict(obs)
    client.record_executed_action(np.zeros(7, np.float32))
    client.close()
    server.close()
    return server, obs


def test_default_messages_are_unchanged():
    server, obs = exchange(None, instruction="ignored without a declaration")
    expected = [{"operation": "reset", "support_path": "/data/episode_000001.parquet", "mode_id": 0, "seed": 17,
                 "stride": 1},
                {"operation": "predict", "observation": policy.encode_observation(obs)},
                {"operation": "record", "action": [0.0] * 7}]
    assert server.raw == [json.dumps(message, allow_nan=False).encode() for message in expected]


def test_instruction_only_adds_the_reset_field():
    extras = ex.ObservationExtras({"instruction": True})
    server, _ = exchange(extras, instruction="pour the candies into the yellow bin")
    reset, predict = server.requests[:2]
    assert reset["instruction"] == "pour the candies into the yellow bin"
    assert "extras" not in predict["observation"]
    server = Recorder()
    client = policy.PolicyClient("127.0.0.1", server.port, extras=ex.ObservationExtras({"instruction": True}))
    with pytest.raises(ValueError):
        client.reset("/data/episode_000001.parquet", 0, 17)
    client.close()
    server.close()
    assert server.requests == []


# ------------------------------------------------------------------------------------------------ live extras

class Sim:
    """The two attributes of a robosuite MjSim that the extras read: model._model and data._data."""

    def __init__(self, xml: str = SCENE):
        import mujoco
        self.model = type("Model", (), {"_model": mujoco.MjModel.from_xml_string(xml)})()
        self.data = type("Data", (), {"_data": mujoco.MjData(self.model._model)})()
        mujoco.mj_forward(self.model._model, self.data._data)


def test_sites_and_geom_table_without_rendering():
    pytest.importorskip("mujoco")
    extras = ex.ObservationExtras({"geoms": True, "sites": ["gripper0_grip_site"]})
    sim = Sim()
    extras.start(sim)
    first, second = extras.collect(), extras.collect()
    site = sim.model._model.site("gripper0_grip_site").id
    pose = first["sites"]["gripper0_grip_site"]
    assert np.array_equal(pose["position"], sim.data._data.site_xpos[site])
    assert np.array_equal(np.reshape(pose["rotation"], -1), sim.data._data.site_xmat[site])
    table = first["geoms"]
    assert table["geom_name"] == ["floor", "robot0_link", "gripper0_pad", "cup_1_visual", "cup_1_collision"]
    assert table["geom_root_body"][2] == "robot0_base" and table["geom_role"][3] == "object"
    assert table["geom_group"] == [1, 1, 1, 1, 0]
    assert "geoms" not in second and "sites" in second  # the geom table comes once per reset
    extras.start(sim)
    assert "geoms" in extras.collect()
    with pytest.raises(ValueError):
        ex.ObservationExtras({"sites": ["no_such_site"]}).start(sim)


def test_added_cameras_follow_the_declaration():
    pytest.importorskip("mujoco")
    import mujoco
    extras = ex.ObservationExtras({"add_cameras": {"side": {"position": [1.0, 1.0, 1.0], "look_at": [0.3, 0, 0.1]},
                                                   "wide": {"position": [0, 2, 1], "look_at": [0, 0, 0], "fovy": 70}}})
    model = mujoco.MjModel.from_xml_string(extras.scene_xml(SCENE))
    assert [model.camera(i).name for i in range(model.ncam)] == ["top", "side", "wide"]
    assert model.cam_fovy.tolist() == [45, 50, 70]
    assert ex.ObservationExtras({"sites": []}).scene_xml(SCENE) == SCENE


def _started_or_skip(extras, sim):
    try:
        extras.start(sim)
    except Exception as error:  # no offscreen OpenGL context on this machine
        pytest.skip(f"offscreen rendering unavailable: {error}")


def test_renders_and_render_next():
    pytest.importorskip("mujoco")
    from optic import render3d as r3
    extras = ex.ObservationExtras({"cameras": {"top": ["rgb", "depth", "segmentation"]}, "camera_size": 64})
    sim = Sim()
    state = np.concatenate([sim.data._data.qpos, sim.data._data.qvel, [sim.data._data.time]]).copy()
    _started_or_skip(extras, sim)
    try:
        camera = extras.collect()["cameras"]["top"]
        rgb, depth, seg = (ex.decode_array(camera[k]) for k in ("rgb", "depth", "segmentation"))
        assert (rgb.dtype, depth.dtype, seg.dtype) == (np.uint8, np.float32, np.int16)
        assert rgb.shape == (64, 64, 3) and depth.shape == seg.shape == (64, 64)
        # The same arrays as optic.render3d, with its intrinsics and (numerically) its camera pose.
        renderer = r3.CameraRenderer(sim.model._model, sim.data._data, ["top"], size=64)
        try:
            reference = renderer.render("top", rgb=True)
            pose = renderer.pose("top")
        finally:
            renderer.close()
        for key, value in (("rgb", rgb), ("depth", depth), ("segmentation", seg)):
            assert value.tobytes() == reference[key].tobytes()
        assert camera["fovy"] == 45 and np.array_equal(camera["intrinsics"], r3.intrinsics(45.0, 64))
        assert np.array_equal(camera["extrinsics"], pose)
        extras.update({"status": "ok", "actions": [[0] * 7], "render_next": False})
        assert "cameras" not in extras.collect()
        extras.update({"status": "ok", "actions": [[0] * 7]})
        assert "cameras" in extras.collect()
        with pytest.raises(ValueError):
            extras.update({"render_next": 0})
    finally:
        extras.close()
    after = np.concatenate([sim.data._data.qpos, sim.data._data.qvel, [sim.data._data.time]])
    assert after.tobytes() == state.tobytes()  # rendering leaves the simulator state as it was
