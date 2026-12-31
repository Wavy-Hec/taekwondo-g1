"""Isaac Lab's motion tracking task with two robots in it, the attacker and the defender of a drill. spar.py uses it."""

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab_tasks.core.motion_tracking.config.g1 import env_cfg as g1_task
from isaaclab_tasks.core.motion_tracking.motion_tracking_env_cfg import EventCfg

from replay import GRIP
from tracking import PartnerPolicyCfg

PARTNER = {"attacker": "defender", "defender": "attacker"}
ROLES = tuple(PARTNER)
# Isaac Lab's usual G1 has only 8 solid parts, so a kick would go straight through an arm. Here everything is solid, but
# not the hands: this robot has none, and the model only shows them
G1 = g1_task.G1_CFG
SOLID_G1 = replace(G1, spawn=replace(G1.spawn, variants={**G1.spawn.variants, "Physics": "PhysX"}))


@configclass
class Nothing:
    """No rewards, because nobody learns here. And no rule ends a try, so that both robots keep the same clock."""


@configclass
class SceneCfg(g1_task.G1SceneCfg):
    robot = None
    self_collision = None
    attacker = replace(SOLID_G1, prim_path="{ENV_REGEX_NS}/Attacker")
    defender = replace(SOLID_G1, prim_path="{ENV_REGEX_NS}/Defender")
    touches = ContactSensorCfg(  # what of the attacker touches what of the defender
        prim_path="{ENV_REGEX_NS}/Attacker/[^/]*",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Defender/[^/]*"],
        history_length=4,
    )


def place(task, command_name):
    """How far a robot is from its place, as it sees it. In a drill, its place moves along with the partner."""
    mine, partner = (task.command_manager.get_term(role) for role in (command_name, PARTNER[command_name]))
    spot = mine.anchor_pos_w + partner.robot_anchor_pos_w - partner.anchor_pos_w
    spot[:, 2] = mine.anchor_pos_w[:, 2]  # but not up and down
    seen, _ = subtract_frame_transforms(mine.robot_anchor_pos_w, mine.robot_anchor_quat_w, spot)
    return seen


def make_config(files, tries, seed, device):
    """Isaac Lab's task with everything twice, once for each robot and under its name."""
    cfg = g1_task.G1MotionTrackingEnvCfg(scene=SceneCfg(num_envs=tries, env_spacing=5.0))
    cfg.observations, cfg.actions, cfg.commands, cfg.events = Nothing(), Nothing(), Nothing(), Nothing()
    cfg.rewards = cfg.terminations = Nothing()
    for role, file in zip(ROLES, files, strict=True):
        motion = replace(g1_task.G1CommandsCfg().motion, asset_name=role, motion_file=str(file), sampling_mode="start")
        motion.csv.header = True  # match the joints by name
        sees = PartnerPolicyCfg(enable_corruption=tries > 1, concatenate_terms=True)
        for term in (sees.command, sees.motion_anchor_ori_b, sees.place):
            term.params = {"command_name": role}
        for term in (sees.base_ang_vel, sees.joint_pos, sees.joint_vel):
            term.params = {"asset_cfg": SceneEntityCfg(role)}
        sees.actions.params = {"action_name": role}
        sees.place.func = place
        events = EventCfg()
        events.physics_material.params["asset_cfg"] = SceneEntityCfg(role, body_names=".*")
        events.base_mass.params["asset_cfg"] = SceneEntityCfg(role, body_names="torso_link")
        events.push_robot.params["asset_cfg"] = SceneEntityCfg(role)
        events.push_robot.resample_interval_on_reset = True
        if tries == 1:  # calm, like in replay.py
            motion.pose_range = motion.velocity_range = {}
            motion.joint_position_range = (0.0, 0.0)
            grip = events.physics_material.params
            grip["static_friction_range"] = grip["dynamic_friction_range"] = (GRIP, GRIP)
            events.base_mass = events.push_robot = None
        setattr(cfg.commands, role, motion)
        setattr(cfg.observations, role, sees)
        setattr(cfg.actions, role, replace(g1_task.G1ActionsCfg().joint_pos, asset_name=role))
        for name, event in vars(events).items():
            setattr(cfg.events, f"{role}_{name}", event)
    cfg.sim.physics.solver_cfg.njmax, cfg.sim.physics.solver_cfg.nconmax = 512, 128  # room for twice as many contacts
    cfg.sim.device, cfg.seed = device, seed
    return cfg
