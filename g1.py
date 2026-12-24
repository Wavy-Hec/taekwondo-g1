"""The G1 and its motions, shared by convert.py, check.py and render.py.

A motion is a table with a row for every frame, the way MuJoCo wants it: the robot's position, its direction as a
quaternion (w x y z), and the angles of its 29 joints, in meters and radians.
"""

import pickle
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

MODEL_FILE = Path(__file__).parent / "mujoco_menagerie" / "unitree_g1" / "g1.xml"
if not MODEL_FILE.exists():
    raise SystemExit(f"{MODEL_FILE} is missing. setup.sh downloads it")
MODEL = mujoco.MjModel.from_xml_path(str(MODEL_FILE))
JOINTS = [MODEL.joint(i).name for i in range(1, MODEL.njnt)]  # joint 0 is the robot moving through the world
COLUMNS = ["root_x", "root_y", "root_z", "root_qw", "root_qx", "root_qy", "root_qz", *JOINTS]
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


class Motion(NamedTuple):
    fps: float
    qpos: np.ndarray

    @property
    def seconds(self):
        return (len(self.qpos) - 1) / self.fps


def load_motion(path, prefix=""):
    """Read a .pkl from GMR, a .csv from convert.py, or a .npz from Isaac Lab, KungfuAthleteBot or replay.py.

    Isaac Lab lists the joints in another order than the model, so they are looked up by name. GMR's files have no
    names, but the same order as the model. replay.py's files also have the motion that the robot followed, with the
    prefix "motion_".
    """
    path = Path(path)
    if path.suffix == ".pkl":
        data = pickle.loads(path.read_bytes())
        if data["dof_pos"].shape[1] != len(JOINTS):
            raise SystemExit(f"{path} is for a robot with other joints. GMR needs --robot unitree_g1")
        quat = data["root_rot"][:, [3, 0, 1, 2]]
        return Motion(data["fps"], first_twice(np.hstack([data["root_pos"], quat, data["dof_pos"]])))
    if path.suffix == ".csv":
        with open(path) as file:
            names = file.readline().strip().split(",")
            if "root_x" not in names:
                raise SystemExit(f"{path} has no joint names in it. Make it again with convert.py")
            table = np.loadtxt(file, delimiter=",")
        return Motion(30, table[:, [names.index(name) for name in COLUMNS]])
    if path.suffix != ".npz":
        raise SystemExit(f"{path}: expected a .pkl, .csv or .npz file")
    data = np.load(path)
    fps = data["fps"].item()
    if "qpos" in data:  # KungfuAthleteBot made its clips with GMR
        return Motion(fps, first_twice(data["qpos"]))
    pelvis, names = list(data["body_names"]).index("pelvis"), list(data["joint_names"])
    position, quat = data[prefix + "body_pos_w"][:, pelvis], data[prefix + "body_quat_w"][:, pelvis]
    joints = data[prefix + "joint_pos"][:, [names.index(name) for name in JOINTS]]
    return Motion(fps, np.hstack([position, quat, joints]))


def first_twice(qpos):
    """GMR leaves out a video's first picture, so all times would be a frame early. Its first frame twice fixes that."""
    return np.vstack([qpos[:1], qpos])


def play(motion):
    """Put the robot in the pose of every frame. MuJoCo then knows where its parts are and which ones touch."""
    data = mujoco.MjData(MODEL)
    for qpos in motion.qpos:
        data.qpos[:] = qpos
        mujoco.mj_forward(MODEL, data)
        yield data


def foot_height(motion):
    """How high the lowest point of the feet is in every frame, in meters."""
    heights = []
    for foot in FEET:
        geom, mesh = MODEL.body(foot).geomadr[0], MODEL.mesh(foot)
        points = MODEL.mesh_vert[mesh.vertadr[0] :][: mesh.vertnum[0]]
        # the last row of a rotation turns points into heights
        heights.append([data.geom_xpos[geom][2] + (points @ data.geom_xmat[geom][6:]).min() for data in play(motion)])
    return np.min(heights, axis=0)
