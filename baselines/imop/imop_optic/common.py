"""Shared definitions of the IMOP baseline: cameras, instance labels, point clouds, invariant-region labels and the
sample layout of IMOP's pair dataset.

IMOP works on world-frame point clouds fused from four RGB-D cameras with the table and the robot removed, pooled in
5 mm voxels, with normals, and farthest-point sampled to at most 5,000 points. Each point carries xyz, rgb in [-1, 1],
its normal and an instance label; the gripper enters as its pose (IMOP's utils/icp.py pose7_to_frame).

Cameras: agentview, frontview and two fixed side cameras added to each scene (no mass, no joints), 256 x 256, MuJoCo
geom groups 0-2 (mujoco.Renderer's default). Foreground: every geom whose top-level body is not the robot, its mount,
the gripper, the table, the floor or the world.

Instance labels (training only; the policy needs the foreground alone): one instance per top-level body of the scene;
in Suite 2 the candies are one instance; in Suite 3 each socket (geoms named *_port_<lane>_*, with its coloured sleeve)
is its own instance, since the three sockets are geoms of one panel body.

Invariant-region labels (IMOP paper, Eq. 2: the region whose pose the next gripper pose is fixed to), per keyframe of a
pick-and-place demonstration: before the grasp, the grasped instance (nearest to the grip site at the grasp keyframe);
from the grasp on, the receiving instance (nearest to the held instance at the release keyframe, the object still in
hand over its receiver; without a release, at the last keyframe). The grasped instance itself is excluded there: it
moves with the gripper, so it is trivially invariant.
"""
from __future__ import annotations

import base64
from io import BytesIO
import re

import numpy as np

CAMERAS = ("agentview", "frontview", "ip_left", "ip_right")
IMAGE_SIZE = 256
GEOM_GROUPS = [1, 1, 1, 0, 0, 0]
SIDE_FOVY = 50
# The two added side cameras per suite: name -> (position, look-at point), world frame, metres.
SIDE_CAMERAS = {
    1: {"ip_left": ((0.35, 0.80, 0.70), (0.0, 0.05, 0.05)), "ip_right": ((0.35, -0.80, 0.70), (0.0, 0.05, 0.05))},
    2: {"ip_left": ((0.45, 0.85, 1.65), (-0.12, -0.05, 0.95)), "ip_right": ((0.45, -0.95, 1.65), (-0.12, -0.05, 0.95))},
    3: {"ip_left": ((0.35, 0.75, 1.55), (0.0, 0.0, 0.95)), "ip_right": ((0.35, -0.75, 1.55), (0.0, 0.0, 0.95))},
}
GRIP_SITE = "gripper0_grip_site"
EXCLUDE_PREFIX = ("robot0_", "mount0_", "gripper0_", "table", "world", "floor")
CANDY_PATTERN = re.compile(r"cand(y|ies)(?!_cup)|sweet|sugar", re.I)   # candy_ball_*, not candy_cup_* (grasped)
PORT_PATTERN = re.compile(r"_port_(\d+)_")
GRID_SIZE = 0.005           # IMOP configs data.grid_size
MAX_POINTS = 5000           # IMOP configs data.max_pts
OPEN, CLOSED = 1.0, 0.0     # IMOP's gripper_open convention


def extras_declaration(suite: int) -> dict:
    """The observation extras the policy server asks the OPTIC runner for (optic.extras)."""
    return {"cameras": {camera: ["rgb", "depth", "segmentation"] for camera in CAMERAS},
            "camera_size": IMAGE_SIZE, "geom_groups": list(GEOM_GROUPS), "geoms": True, "sites": [GRIP_SITE],
            "add_cameras": {name: {"position": list(position), "look_at": list(target), "fovy": SIDE_FOVY}
                            for name, (position, target) in SIDE_CAMERAS[suite].items()}}


# --- labels ------------------------------------------------------------------------------------------------------

def instance_labels(geoms: dict, suite: int) -> tuple[np.ndarray, list[str]]:
    """Per-geom instance label (0: background) and the instance names (label k is names[k - 1]), from the geom table
    of the observation extras (geom_name, geom_body, geom_root_body: names per geom id)."""
    names: list[str] = []
    index: dict[str, int] = {}

    def label(name: str) -> int:
        if name not in index:
            names.append(name)
            index[name] = len(names)
        return index[name]

    out = np.zeros(len(geoms["geom_name"]), np.int32)
    for g, (gname, own, root) in enumerate(zip(geoms["geom_name"], geoms["geom_body"], geoms["geom_root_body"])):
        if own == "world" or root.startswith(EXCLUDE_PREFIX):
            continue
        if suite == 2 and (CANDY_PATTERN.search(root) or CANDY_PATTERN.search(own)):
            out[g] = label("candies")
        elif suite == 3 and (m := PORT_PATTERN.search(gname) or PORT_PATTERN.search(own)):
            out[g] = label(f"{root}_port_{m.group(1)}")
        else:
            out[g] = label(root)
    return out, names


# --- point clouds ------------------------------------------------------------------------------------------------

def backproject(depth: np.ndarray, valid: np.ndarray, fovy: float, cam_pos: np.ndarray, cam_mat: np.ndarray):
    """World xyz of the valid pixels of one MuJoCo camera (unmirrored render, depth in metres, the camera looking along
    its -z axis; cam_mat is MuJoCo's cam_xmat) and the (row, col) of each point."""
    H, W = depth.shape
    mask = valid & (depth > 0)
    f = (H / 2) / np.tan(np.deg2rad(fovy) / 2)
    r, c = np.nonzero(mask)
    d = depth[r, c].astype(np.float64)
    cam = np.stack([(c - W / 2 + 0.5) / f * d, -(r - H / 2 + 0.5) / f * d, -d], 1)
    return cam @ np.asarray(cam_mat).T + np.asarray(cam_pos), (r, c)


def decode_array(text: str) -> np.ndarray:
    """An array sent as the base64 text of its .npy file (optic.extras.encode_array)."""
    return np.load(BytesIO(base64.b64decode(text)), allow_pickle=False)


def camera_points(block: dict, foreground: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """xyz and uint8 rgb of the foreground pixels of one camera of the observation extras. The extras store images
    mirrored left-right like the policy images and extrinsics in OpenCV axes; both are turned back into MuJoCo's own
    render and cam_xmat (exact: a column flip and sign changes)."""
    rgb, depth, geom = (np.ascontiguousarray(decode_array(block[key])[:, ::-1])
                        for key in ("rgb", "depth", "segmentation"))
    pose = np.asarray(block["extrinsics"], dtype=np.float64)
    cam_mat = pose[:3, :3] * np.array([1.0, -1.0, -1.0])
    geom = geom.astype(np.int64)
    valid = (geom >= 0) & foreground[np.clip(geom, 0, None)]
    xyz, (r, c) = backproject(depth, valid, float(block["fovy"]), pose[:3, 3].copy(), cam_mat)
    return xyz, rgb[r, c]


def live_cloud(cameras: dict, foreground: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The fused foreground cloud of the four cameras (in CAMERAS order) from the extras of one predict request."""
    xyz, rgb = zip(*(camera_points(cameras[camera], foreground) for camera in CAMERAS))
    return np.concatenate(xyz), np.concatenate(rgb)


def process_cloud(xyz: np.ndarray, rgb_u8: np.ndarray, label: np.ndarray):
    """IMOP's preprocessing of a fused cloud: rgb -> [-1, 1], Open3D normals, 5 mm voxel pooling (voxel centre,
    features of the nearest point), then farthest-point sampling to MAX_POINTS (fpsample; random start point from
    numpy's global generator). Returns pcd, rgb, normal (float32) and label (int64)."""
    from imop_optic.compat import voxel_pool
    if len(xyz) < 8:
        raise ValueError(f"empty foreground cloud ({len(xyz)} points)")
    import open3d as o3d
    rgb = rgb_u8.astype(np.float64) / 127.5 - 1
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.asarray(xyz, np.float64))
    pc.estimate_normals()
    normal = np.asarray(pc.normals)
    feats = np.concatenate([rgb, normal, np.asarray(label, np.float64)[:, None]], 1)
    p, f = voxel_pool(np.asarray(xyz, np.float64), feats, GRID_SIZE)
    if len(p) > MAX_POINTS:
        import fpsample
        idx = fpsample.fps_sampling(p, MAX_POINTS)
        p, f = p[idx], f[idx]
    return (p.astype(np.float32), f[:, :3].astype(np.float32), f[:, 3:6].astype(np.float32),
            np.rint(f[:, 6]).astype(np.int64))


def pose7(T: np.ndarray) -> np.ndarray:
    """World 4x4 -> IMOP's pose7 [x, y, z, qx, qy, qz, qw] (scipy quaternion order)."""
    from scipy.spatial.transform import Rotation
    return np.concatenate([T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat()]).astype(np.float64)


def pose_matrix(position, rotation) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(rotation, dtype=np.float64)
    T[:3, 3] = np.asarray(position, dtype=np.float64)
    return T


# --- training labels ---------------------------------------------------------------------------------------------

def key_instances(labels_per_kf: list[np.ndarray], points_per_kf: list[np.ndarray], eef_per_kf: np.ndarray,
                  open_per_kf: np.ndarray, names: list[str]) -> tuple[list[int], dict]:
    """The invariant instance of every keyframe (module doc) and diagnostics."""
    n = len(labels_per_kf)
    closed_kfs = [i for i in range(n) if open_per_kf[i] == CLOSED]
    if not closed_kfs:
        raise ValueError("the gripper never closes")
    g = closed_kfs[0]                                    # grasp keyframe
    lab, pts = labels_per_kf[g], points_per_kf[g]
    ids = [i for i in np.unique(lab) if i > 0 and names[i - 1] != "candies"]
    site = eef_per_kf[g][:3, 3]
    near = {i: float(np.min(np.linalg.norm(pts[lab == i] - site, axis=1))) for i in ids}
    grasped = min(near, key=near.get)
    after = [i for i in range(g, n) if open_per_kf[i] == OPEN]
    carry_end = after[0] if after else n - 1              # release keyframe: object still in hand, over the receiver
    carry_end = max(carry_end, g)
    lab, pts = labels_per_kf[carry_end], points_per_kf[carry_end]
    held = pts[lab == grasped]
    if len(held) == 0:
        held = eef_per_kf[carry_end][:3, 3][None]
    cands = [i for i in np.unique(lab) if i > 0 and i != grasped and names[i - 1] != "candies"]
    dist = {}
    for i in cands:
        q = pts[lab == i]
        step = max(1, len(held) // 512)
        dist[i] = float(np.min(np.linalg.norm(q[None, :, :] - held[::step, None, :], axis=-1)))
    receiver = min(dist, key=dist.get)
    out = [int(grasped) if i < g else int(receiver) for i in range(n)]
    diag = {"grasp_kf": g, "carry_end_kf": carry_end, "grasped": names[grasped - 1], "receiver": names[receiver - 1],
            "grasp_dist_m": round(near[grasped], 4), "receiver_dist_m": round(dist[receiver], 4)}
    return out, diag


def frame_item(cloud: dict, pose_t: np.ndarray, pose0: np.ndarray, open_t: float, names: dict[int, str],
               next_: dict | None = None, **meta) -> dict:
    """One keyframe in the layout of IMOP's RLBenchDataset.get() (the fields its pair dataset, collator and networks
    read). cloud: pcd, rgb, normal, mask (processed). next_: {pose, open} of the next keyframe (training, support)."""
    from utils.icp import Rt_2_X, X_to_frame, arun, h_transform, inv, pose7_to_X, pose7_to_frame
    frame0 = pose7_to_frame(pose0)
    X_02t = pose7_to_X(pose_t) @ inv(pose7_to_X(pose0))
    frame_t = h_transform(X_02t, frame0)
    item = {
        "pcd": cloud["pcd"].astype(np.float64), "rgb": cloud["rgb"].astype(np.float64),
        "normal": cloud["normal"].astype(np.float64), "mask": cloud["mask"].astype(np.int64),
        "id2names": dict(names), "name2ids": {v: k for k, v in names.items()},
        "robot_pcd_0": frame0, "robot_pcd_t": frame_t, "X_02t": X_02t,
        "X_to_robot_frame": Rt_2_X(*arun(frame_t, X_to_frame(np.eye(4)))),
        "pose_t": np.asarray(pose_t, np.float64), "open_t": float(open_t), "ignore_col_t": 0.0,
        "key_id": -1, "key_ids": [-1],
        "instruction_classes": [], "instruction_positions": [], "instruction_class_names": [],
        "object_ids": [], "object_instructions": [], "desc": "", **meta,
    }
    if next_ is not None:
        X_t2tp1 = pose7_to_X(next_["pose"]) @ inv(pose7_to_X(pose_t))
        item.update({"X_t2t+1": X_t2tp1, "robot_pcd_t+1": h_transform(X_t2tp1, frame_t),
                     "pose_t+1": np.asarray(next_["pose"], np.float64), "open_t+1": float(next_["open"]),
                     "ignore_col_t+1": 0.0})
    return item
