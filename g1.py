"""The G1 and its motions, shared by convert.py, check.py and render.py.

A motion is the robot's position and direction plus its 29 joint angles, frame by frame. Isaac Lab's
ready-made clips list the joints in a different order than GMR does, so each joint is looked up by name.
"""

import csv
import pickle
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

MODEL = Path(__file__).parent / "mujoco_menagerie" / "unitree_g1" / "g1.xml"
ROOT_COLUMNS = ["root_x", "root_y", "root_z", "root_qx", "root_qy", "root_qz", "root_qw"]
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


@dataclass
class Motion:
    fps: float
    root_pos: np.ndarray  # frames x 3, meters, z up
    root_quat: np.ndarray  # frames x 4, x y z w
    joints: np.ndarray  # frames x 29, radians, in joint_names' order
    joint_names: list[str]

    def __len__(self):
        return len(self.root_pos)

    @property
    def seconds(self):
        return (len(self) - 1) / self.fps


def load_model(path=MODEL):
    if not Path(path).exists():
        raise SystemExit(f"The G1 model is not at {path}. The README's setup downloads it.")
    return mujoco.MjModel.from_xml_path(str(path))


def model_joints(model):
    """The model's 29 joints in its own order: left leg, right leg, waist, left arm, right arm."""
    names = [model.joint(i).name for i in range(model.njnt)]
    return [name for name in names if model.joint(name).type != mujoco.mjtJoint.mjJNT_FREE]


def first_twice(frames):
    """GMR leaves out a video's first picture. With the second one twice, the motion's time is the video's again."""
    return np.concatenate([frames[:1], frames])


def load_motion(path, model):
    """Read a motion from GMR (.pkl), from convert.py (.csv), or from Isaac Lab or KungfuAthleteBot (.npz)."""
    path = Path(path)
    if path.suffix == ".pkl":
        with open(path, "rb") as file:
            data = pickle.load(file)
        # GMR moves this same model, so its joints come in the model's order
        parts = (first_twice(data[key]) for key in ("root_pos", "root_rot", "dof_pos"))
        motion = Motion(float(data["fps"]), *parts, model_joints(model))
    elif path.suffix == ".npz":
        data = np.load(path)
        fps = float(np.ravel(data["fps"])[0])
        if "qpos" in data:  # KungfuAthleteBot's clips, made with GMR: see poses() for the order
            qpos = first_twice(data["qpos"])
            motion = Motion(fps, qpos[:, :3], qpos[:, [4, 5, 6, 3]], qpos[:, 7:], model_joints(model))
        else:
            root = list(data["body_names"]).index("pelvis")
            quat = data["body_quat_w"][:, root][:, [1, 2, 3, 0]]  # stored as w x y z
            names = [str(name) for name in data["joint_names"]]
            motion = Motion(fps, data["body_pos_w"][:, root], quat, data["joint_pos"], names)
    elif path.suffix == ".csv":
        with open(path, newline="") as file:
            header = next(csv.reader(file))
        if header[:7] != ROOT_COLUMNS:
            raise SystemExit(f"{path} has no joint names in it. Make it again with convert.py.")
        rows = np.loadtxt(path, delimiter=",", skiprows=1)
        motion = Motion(30.0, rows[:, :3], rows[:, 3:7], rows[:, 7:], header[7:])
    else:
        raise SystemExit(f"{path.name}: expected a .pkl, .csv or .npz file")
    if motion.joints.shape != (len(motion), len(motion.joint_names)):
        raise SystemExit(
            f"{path.name}: {motion.joints.shape[1]} joint columns, {len(motion.joint_names)} names"
        )
    missing = set(model_joints(model)) - set(motion.joint_names)
    if missing:
        raise SystemExit(f"{path.name} is missing these joints: {', '.join(sorted(missing))}")
    return motion


def poses(motion, model):
    """Every frame as one row of MuJoCo's qpos: position, direction as w x y z, then the joints."""
    qpos = np.zeros((len(motion), model.nq))
    qpos[:, :3] = motion.root_pos
    qpos[:, 3:7] = motion.root_quat[:, [3, 0, 1, 2]]
    for column, name in enumerate(motion.joint_names):
        qpos[:, model.joint(name).qposadr[0]] = motion.joints[:, column]
    return qpos


def sole_heights(qpos, model):
    """How high the lowest point of each foot is, in meters: frames x (left, right)."""
    data = mujoco.MjData(model)
    soles = []
    for foot in FEET:
        body = model.body(foot).id
        geom = next(
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        )
        mesh = model.geom_dataid[geom]
        first = model.mesh_vertadr[mesh]
        soles.append((geom, model.mesh_vert[first : first + model.mesh_vertnum[mesh]]))
    heights = np.zeros((len(qpos), 2))
    for frame, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        for side, (geom, vertices) in enumerate(soles):
            up = data.geom_xmat[geom].reshape(3, 3)[2]
            heights[frame, side] = (vertices @ up).min() + data.geom_xpos[geom][2]
    return heights


def center_heights(qpos, model):
    """How high the robot's center of mass is in every frame, in meters."""
    data = mujoco.MjData(model)
    heights = np.zeros(len(qpos))
    for frame, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        heights[frame] = data.subtree_com[0][2]
    return heights
