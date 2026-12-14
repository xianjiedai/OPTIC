"""The executor: straight lines to IMOP's keyposes, gripper holds, and the render_next promise (no model weights)."""
from __future__ import annotations

import numpy as np

from imop_optic import policy
from imop_optic.common import CLOSED, OPEN


def pose(x, y, z):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


class FakeImop:
    """Keyposes 10 cm apart along x; the second closes the gripper, the third opens it."""

    def __init__(self, n=4):
        self.targets = [(pose(0.1 * (k + 1), 0, 1), 1.0 if k in (1, 2) else -1.0) for k in range(n - 1)]
        self.cursor, self.calls = 0, []

    @property
    def finished(self):
        return self.cursor >= len(self.targets)

    def query(self, cloud, T_now, pose0, open_t):
        self.calls.append((cloud, open_t))
        target = self.targets[self.cursor]
        self.cursor += 1
        return target


def run(steps=200):
    imop = FakeImop()
    executor = policy.Executor(imop.query, lambda: imop.finished)
    T, fingers, needs, actions, clouds = pose(0, 0, 1), 0.04, True, [], []

    def cloud():
        clouds.append(len(actions))
        assert needs, "the executor queried at a step it had promised not to"
        return "cloud"
    for _ in range(steps):
        state = np.array([0, 0, 0, 0, 0, 0, fingers / 2, -fingers / 2], np.float32)
        a = executor.step(T, state, cloud)
        actions.append(a)
        needs = executor.needs_cloud
        T = pose(*(T[:3, 3] + a[:3] * policy.OSC_POS_MAX_M))          # an ideal arm
        fingers = max(0.0, fingers - 0.02) if a[6] > 0 else min(0.04, fingers + 0.02)
    return imop, executor, np.array(actions), clouds, T


def test_every_keypose_is_queried_once_and_reached() -> None:
    imop, executor, actions, clouds, T = run()
    assert executor.queries == 3 and len(imop.calls) == 3 and executor.done
    assert np.allclose(T[:3, 3], [0.3, 0, 1], atol=1e-6)
    assert [c[1] for c in imop.calls] == [OPEN, OPEN, CLOSED]   # the live gripper state at each query
    assert set(np.unique(actions[:, 6])) == {-1.0, 1.0}
    assert np.abs(actions[:, :6]).max() <= 1


def test_a_gripper_change_holds_the_arm_before_the_next_query() -> None:
    imop, executor, actions, clouds, T = run()
    close_step = int(np.argmax(actions[:, 6] > 0))
    assert clouds[2] > close_step + 2                       # the third query waits for the fingers
    assert np.allclose(actions[close_step:clouds[2], :3], 0, atol=1e-6)


def test_straight_line_steps() -> None:
    line = policy.straight_line(pose(0, 0, 0), pose(0.1, 0, 0))
    assert len(line) == 7 and np.allclose(line[-1], pose(0.1, 0, 0))
    steps = np.diff([w[0, 3] for w in [pose(0, 0, 0)] + line])
    assert np.all(steps <= policy.STEP_M + 1e-12)
