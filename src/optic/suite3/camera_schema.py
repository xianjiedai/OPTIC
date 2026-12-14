"""Suite 3 cameras: the policy camera (panel close-up), the wrist camera and LIBERO's agentview.

Policy frames are the robosuite observations rotated by 180 degrees (both image axes reversed). Lane numbers are
physical labels defined by the panel view: target_lane 0/1/2 from left to right.
"""
from __future__ import annotations

from typing import Any

CAMERA_MANIFEST: dict[str, Any] = {
    "cameras": [
        {"key": "image", "sim_name": "panel_closeup", "observation_key": "panel_closeup_image", "mount": "fixed"},
        {"key": "wrist_image", "sim_name": "robot0_eye_in_hand", "observation_key": "robot0_eye_in_hand_image",
         "mount": "robot"},
        {"key": "agentview_image", "sim_name": "agentview", "observation_key": "agentview_image", "mount": "fixed"},
    ],
}
