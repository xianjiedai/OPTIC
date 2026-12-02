# Raw 3D data

The demonstrations were recorded with RGB only; their 3D data (depth, segmentation and camera parameters) were
rendered afterwards by replaying each episode, not recorded.

Each episode was restored to its recorded start state and its recorded actions were applied one per 10 Hz step; at
every frame, the two dataset cameras were rendered with MuJoCo. The files are frame-aligned with the episodes: frame
`t` of a 3D file belongs to row `t` of the episode's parquet (`image`, `wrist_image`, `state`, `actions`).

## Files

| Path | Content |
| --- | --- |
| `suiteN/3d/chunk-XXX/episode_XXXXXX.npz` | one file per episode, same numbering as `suiteN/data/` |

Each file is a NumPy archive (`np.load`). `C` is `image` or `wrist_image`, the camera of that parquet column (Suite 1
and 2: `agentview` and the wrist camera; Suite 3: the panel close-up and the wrist camera).

| Key | Shape, type | Meaning |
| --- | --- | --- |
| `frame_index` | (T,) int64 | parquet row of each frame (0 … T−1) |
| `C_depth` | (T, 256, 256) float16 | depth in metres along the camera's optical axis |
| `C_segmentation` | (T, 256, 256) int16 | MuJoCo geom id seen at each pixel; −1 where no geom is seen |
| `C_intrinsics` | (3, 3) float64 | `K`: camera coordinates → pixel coordinates of the stored image (see below) |
| `C_extrinsics` | (T, 4, 4) float64 | camera-to-world pose at each frame (OpenCV axes: x right, y down, z forward); the wrist camera moves |
| `C_fovy` | () float64 | vertical field of view of the camera, degrees |
| `geom_name`, `geom_body`, `geom_root_body` | (G,) str | per geom id: its name, its body and its top-level body |
| `geom_role` | (G,) str | per geom id: `robot`, `gripper`, `table`, `arena` (floor, walls) or `object` (everything else: the objects, basket, cups, receivers, panel, cradle, cable) |
| `state_replayed` | (T, 8) float32 | the 8-D `state` of the replay, for comparison with the recorded `state` |

The replay follows the recording closely. In 95% of the episodes, the end effector stays within 1.6 mm of its
recorded position in Suite 1, 0.6 mm in Suite 2 and 0.3 mm in Suite 3. A few Suite 1 training episodes drift further
(10 of 2,015 by more than 5 mm, at most 33 mm); `state_replayed` shows where.

Units: metres and the MuJoCo world frame (z up). Depth is measured along the optical axis, not along the ray.

**Orientation.** The depth and segmentation images are stored like `image` and `wrist_image`: rotated by 180°
from the simulator's render, which is the camera image mirrored left-right. Pixel `(v, u)` of `C_depth[t]` is pixel
`(v, u)` of the frame's `C` image. Because of the mirror, `K[0, 0]` is negative; with `K` as given, the usual
pinhole formulas hold for the stored images.

**Geoms.** The images show the visual geometry, as the RGB images do (MuJoCo geom groups 1 and 2); the collision
geometry (group 0) is not drawn.

**Rendering.** MuJoCo 3.2.3 `mujoco.Renderer`, 256×256, with Mesa's software OpenGL renderer (llvmpipe) through EGL.
Depth is stored as float16: its step is below 0.5 mm up to 1 m and below 2 mm up to 4 m. Re-rendering with another
OpenGL implementation gives slightly different depth and edge pixels (for example, about 1 mm on the floor with an
NVIDIA GPU).

## A point cloud from one frame

```python
import io
import numpy as np
import pandas as pd
from PIL import Image

episode, t = 0, 30
z = np.load(f"DATA/suite1/3d/chunk-000/episode_{episode:06d}.npz")
depth = z["image_depth"][t].astype(np.float32)               # metres
K, pose = z["image_intrinsics"], z["image_extrinsics"][t]     # pose: camera to world
v, u = np.nonzero(depth > 0)
rays = np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)])  # camera coordinates at depth 1
xyz = (pose[:3, :3] @ (rays * depth[v, u])).T + pose[:3, 3]   # world coordinates, metres

frames = pd.read_parquet(f"DATA/suite1/data/chunk-000/episode_{episode:06d}.parquet", columns=["image"])
rgb = np.asarray(Image.open(io.BytesIO(frames["image"][t]["bytes"])))[v, u]
geom = z["image_segmentation"][t][v, u]                          # -1: no geom
role = np.where(geom >= 0, z["geom_role"][np.maximum(geom, 0)], "none")
objects = xyz[role == "object"]                                 # e.g. the task objects only
```

Clouds of several cameras or frames are fused by concatenating their world points.

## Rendering other cameras

The same code renders any camera of the scene, or a camera added at a given position, for any episode:

```bash
PYTHONPATH=src python tools/render_3d.py --suite 1 --data DATA/suite1 --output OUT/3d --episodes 0:10 \
  --camera frontview=frontview --look-at side=0.35,0.8,0.7:0,0.05,0.05 --rgb frontview
```

`src/optic/render3d.py` is the module behind it. A replay restores the start state from `suiteN/sim/` (Suite 1:
scene models and start states; Suite 2: start states) or from `meta/scenes.jsonl` (Suite 3).
