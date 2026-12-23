# Taekwondo G1

Teaching a Unitree G1 humanoid my own taekwondo routine, in simulation.

I film myself, turn the video into robot motion, and train a policy with reinforcement learning until the robot can
follow the motion without falling. Then I score it over 1,000 tries.

**Status: just started.** The scripts work, but I haven't trained anything yet, so there are no results.

## The routine

Bow, front kick, jumping spin kick, bow. A backflip at the end if it works.

## Setup

Needs an NVIDIA graphics card, driver 595.58.03 or newer, Ubuntu 22.04 or newer, and
[uv](https://docs.astral.sh/uv/).

This repository and the G1's 3D model:

```bash
git clone https://github.com/Wavy-Hec/taekwondo-g1 ~/taekwondo-g1
```

```bash
cd ~/taekwondo-g1 && git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie && git -C mujoco_menagerie sparse-checkout set unitree_g1
```

Isaac Lab, at the exact version I use:

```bash
git clone https://github.com/isaac-sim/IsaacLab ~/isaaclab-g1
```

```bash
cd ~/isaaclab-g1 && git checkout d1ee50a27686bce95ea839a707b01f7ea5e7dbf2 && uv sync --extra rsl-rl --extra video
```

To see that it works, watch the jump that comes already trained, then score it. Both run from `~/isaaclab-g1`:

```bash
uv run isaaclab play --rl_library rsl_rl --task Isaac-Motion-Tracking-G1 --num_envs 1 --checkpoint pretrained --viz newton_gl
```

```bash
uv run python ~/taekwondo-g1/score.py --checkpoint pretrained
```

## Step 1: the spin kick that comes with Isaac Lab

The clip is two jumping spin kicks in a row. The foot reaches 1.40 m, and the G1 is about 1.32 m tall.

```bash
curl -o ~/taekwondo-g1/g1_spinkick.npz https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/Motions/G1/v1/g1_spinkick.npz
```

```bash
uv run isaaclab train --rl_library rsl_rl --task Isaac-Motion-Tracking-G1 --num_envs 2048 --experiment_name spinkick env.commands.motion.motion_file=$HOME/taekwondo-g1/g1_spinkick.npz
```

```bash
uv run python ~/taekwondo-g1/score.py --motion ~/taekwondo-g1/g1_spinkick.npz --checkpoint logs/rsl_rl/spinkick/<run>/model_29999.pt --save ~/taekwondo-g1/results/spinkick.json
```

## Step 2: my own moves

1. Film the move: phone on a tripod, 60 fps, bright light, whole body in frame the whole time.
2. Get the body motion from the video with [GVHMR](https://github.com/zju3dv/GVHMR). I use its Google Colab, because its
   own install needs a PyTorch from before RTX 50 cards.
3. Move it onto the G1 with [GMR](https://github.com/YanjieZe/GMR), from its folder:

```bash
uv run scripts/gvhmr_to_robot.py --gvhmr_pred_file hmr4d_results.pt --robot unitree_g1 --save_path ~/taekwondo-g1/kick.pkl
```

4. Convert it, keeping only the seconds with the move in them, and check it:

```bash
cd ~/taekwondo-g1 && uv run convert.py kick.pkl kick.csv --start 1.5 --end 6
```

```bash
uv run check.py kick.csv --show
```

5. Train on it from `~/isaaclab-g1`. The last setting tells Isaac Lab to match the joints by name:

```bash
uv run isaaclab train --rl_library rsl_rl --task Isaac-Motion-Tracking-G1 --num_envs 2048 --experiment_name kick env.commands.motion.motion_file=$HOME/taekwondo-g1/kick.csv env.commands.motion.csv.header=true
```

## Later

- Put a target where the foot passes and count hits.
- A backflip, starting from a motion capture recording.

## The scripts

| File | What it does |
| --- | --- |
| `convert.py` | Turns GMR's motion into a file Isaac Lab trains on, with every joint named |
| `check.py` | Looks for a broken recording before a night is spent training on it |
| `score.py` | Runs 1,000 tries and reports how many finish, why the rest end, and how high the kick goes |
| `g1.py` | Loads the robot and its motions, for `convert.py` and `check.py` |
| `test_motion.py` | Tests for those three: `uv run test_motion.py` |

## Worth knowing

**Shoves.** Training shoves the robot every 10 to 15 seconds to make it robust. A try lasts less than 10, so when Isaac
Lab's own evaluation scores first tries, none of them get shoved. `score.py` shoves every robot at a random moment.

**Joint order.** GMR and the simulated G1 list the joints leg by leg. Isaac Lab's ready-made clips list them across the
body: left hip, right hip, waist. Joints in the wrong order load without an error, so everything here goes by name.

## Credits

The training task and the spin kick are from [Isaac Lab](https://github.com/isaac-sim/IsaacLab). The G1 model is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), made by Unitree Robotics. The motion comes from
video with [GVHMR](https://github.com/zju3dv/GVHMR) and [GMR](https://github.com/YanjieZe/GMR).
