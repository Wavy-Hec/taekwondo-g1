# Taekwondo G1

Teaching a Unitree G1 humanoid my own taekwondo routine, in simulation.

I film myself, turn the video into robot motion, and train a policy with reinforcement learning until the robot can
follow the motion without falling. Then I score it over 1,000 tries.

**Status: just started.** The scripts work, but I haven't trained anything yet, so there are no results.

<img src="docs/spinkick.gif" width="360" alt="A G1 does two jumping spin kicks in a row"> <img src="docs/backflip.gif" width="360" alt="A G1 does a backflip from standing">

These are recordings, not results: two of the motions the robot has to learn.

## The routine

Bow, front kick, jumping spin kick, bow. A backflip at the end if it works.

## Setup

Needs an NVIDIA graphics card, driver 595.58.03 or newer, Ubuntu 22.04 or newer, [uv](https://docs.astral.sh/uv/) and
about 10 GB of disk space, plus 5 GB for every run with SuperMimic. I use an RTX 5080.

```bash
git clone https://github.com/Wavy-Hec/taekwondo-g1 ~/taekwondo-g1
```

```bash
bash ~/taekwondo-g1/setup.sh
```

This checks the driver, downloads the G1's 3D model and the spin kick, and installs Isaac Lab in `~/isaaclab-g1` at the
exact version I use. At the end it scores a jump that comes already trained, and draws it in `results/jump`. Nearly all
of its 1,000 tries should finish.

Everything below runs from this folder, `~/taekwondo-g1`. Find out how many robots the card can train at once:

```bash
uv run bench.py
```

## Step 1: the spin kick that comes with Isaac Lab

The clip is two jumping spin kicks in a row. The foot reaches 1.40 m, and the G1 is about 1.32 m tall. Look at it first:

```bash
uv run check.py g1_spinkick.npz --show
```

Then train on it, with the number of robots that `bench.py` found best:

```bash
uv run train.py g1_spinkick.npz --name spinkick --robots 4096
```

This runs for hours, so turn off automatic suspend first, or the computer may fall asleep. While it runs, GIFs of what
the robot can do so far appear in `results/spinkick`. The grey robot is the policy, and the blue one is the motion it
tries to follow. At the end there are two more files: `progress.gif`, with all of them side by side, and `score.json`.

Ctrl+C stops the training early, and still makes the GIFs and the score, with the last checkpoint. The up to 500
iterations after it are lost. To carry on with it later:

```bash
uv run train.py --resume spinkick
```

To see the training's numbers as graphs:

```bash
uv run --directory ~/isaaclab-g1 tensorboard --logdir logs/rsl_rl
```

## Step 2: my own moves

1. Film the move: phone on a tripod, 60 fps, bright light, whole body in frame the whole time.
2. Get the body motion from the video with GVHMR. Use [this fork](https://github.com/ryanrudes/gvhmr): it installs on
   RTX 50 cards, and it brings a 60 fps video down to the 30 that GVHMR expects. The original would play it at half
   speed. Set it up once. It needs `exiftool` to read the camera's lens from the phone's original file, or distances come
   out wrong. It also asks for free [SMPL-X](https://smpl-x.is.tue.mpg.de/) and [SMPL](https://smpl.is.tue.mpg.de/)
   accounts:

```bash
sudo apt install libimage-exiftool-perl
```

```bash
git clone https://github.com/ryanrudes/gvhmr ~/gvhmr && cd ~/gvhmr && scripts/install.sh --cuda cu128 -y && bin/gvhmr auth smpl
```

   Then, for every video, from `~/gvhmr`:

```bash
bin/gvhmr demo ~/taekwondo-g1/kick.mp4 -s
```

   The motion is now in `~/gvhmr/outputs/demo/kick/hmr4d_results.pt`. `-s` says that the camera stood still, and takes
   the body's path from how it looks to the camera. If a jump comes out too high or too low, delete `outputs/demo/kick`
   and add `--no-incam-world-traj`. Delete that folder for a new video with the same name too, or it shows the old result.

3. Move it onto the G1 with [GMR](https://github.com/YanjieZe/GMR), from its folder. Once, give it the body model that
   GVHMR downloaded:

```bash
mkdir -p assets/body_models/smplx && cp ~/gvhmr/inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz assets/body_models/smplx/
```

   Then, for every motion:

```bash
uv run scripts/gvhmr_to_robot.py --gvhmr_pred_file ~/gvhmr/outputs/demo/kick/hmr4d_results.pt --robot unitree_g1 --save_path ~/taekwondo-g1/kick.pkl
```

4. Back in `~/taekwondo-g1`, convert it, keeping only the seconds with the move in them, and check it. The whole
   routine can be one clip of up to 60 seconds:

```bash
uv run convert.py kick.pkl kick.csv --start 1.5 --end 6
```

```bash
uv run check.py kick.csv --show
```

   `LOOK` marks what is likely to go wrong. Three things go wrong a lot with fast moves from a video:

   - **The kick is too low.** Compare the highest foot with the video. The G1 is 1.32 m tall, so a kick at the height of
     my head should come out at about 1.3 m. If it's much lower, the foot may have been too fast for the camera. Then
     brighter light or a slower kick can help.
   - **A jump floats or drops too fast.** For each jump, `check.py` says how far the body rises, and how far gravity
     would make it rise. If those are far apart, convert the clip again and add the times that `check.py` lists:

```bash
uv run convert.py kick.pkl kick.csv --start 1.5 --end 6 --jumps 1.73-2.37
```

   - **A hand or foot is too fast to follow.** Add `--speed 0.7` to play the whole motion at 70% of its speed. The
     jumps move with it, so look up their times again.

5. Train on it:

```bash
uv run train.py kick.csv
```

## Step 3: the backflip

[KungfuAthleteBot](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot) is a free collection of martial arts moves
that are already on the G1. Number 278 starts with a backflip:

```bash
curl --location --output backflip.npz https://huggingface.co/datasets/LuluCao/KungfuAthleteBot/resolve/ff09f3795dc99bef73b21413b03fa8470917a22c/kungfu_athlete_for_g1_29dof/datasets/org_smooth/kongfu_jump_smoothed/278/278.npz
```

```bash
uv run convert.py backflip.npz backflip.csv --end 1.3 --jumps 0.60-1.17
```

`check.py` says that the feet are too fast. A flip can't be played slower, because gravity doesn't get slower with it.
So give the hands and feet more room in training instead. They may then be 50 cm too high or low before a try ends:

```bash
uv run train.py backflip.csv env.terminations.ee_body_pos.params.threshold=0.5
```

The collection's kicks are less useful. Its tornado kicks only reach 0.3 to 0.7 m.

## Trying ideas

Any of Isaac Lab's settings can go at the end of `train.py`. Give the run its own name. Then this puts all runs in one
table, with the best on top, and draws a GIF with all of them side by side:

```bash
uv run compare.py
```

Every run gets the same test, whatever was changed for its training: Isaac Lab's own rules, shoves, sensor noise,
starting positions, and random weight and grip. I haven't tried any of these yet:

| Idea | Add this |
| --- | --- |
| Train with SuperMimic, the newer method in Isaac Lab. It practices in its own predictions of what the robot will do. [Someone else's version](https://github.com/rzc156/supermimic-rtx5080) learned 38 of 40 motions in 2.7 hours on an RTX 5080 | `--trainer supermimic` |
| Start from the spin kick instead of from nothing | `--start-from spinkick` |
| Give a fast kick more room. A foot may be 50 cm too high or low before a try ends, instead of 25 | `env.terminations.ee_body_pos.params.threshold=0.5` |
| Scale everything the policy sees to a similar size, like [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking), where this task comes from | `agent.actor.obs_normalization=true agent.critic.obs_normalization=true` |
| Practice the two seconds before a mistake too, as BeyondMimic's paper describes | `env.commands.motion.adaptive_kernel_size=3` |
| BeyondMimic's sensor noise for joint speeds, a third of Isaac Lab's | `env.observations.policy.joint_vel.noise.n_min=-0.5 env.observations.policy.joint_vel.noise.n_max=0.5` |

The spin kick's jumps float, too. To see if the robot learns it faster with real ones, train on this instead:

```bash
uv run convert.py g1_spinkick.npz spinkick-real.csv --jumps 2.06-2.84 4.66-5.44
```

## Later

- Kicks without filming: [ACCAD](https://accad.osu.edu/research/motion-lab/mocap-system-and-data) has 21 motion-captured
  martial arts kicks, free to use with credit. GMR reads them in the SMPL-X format from
  [AMASS](https://amass.is.tue.mpg.de/).
- Put a target where the foot passes and count hits.

## The scripts

| File | What it does |
| --- | --- |
| `setup.sh` | Gets a new computer ready |
| `bench.py` | Finds out how many robots to train at once |
| `convert.py` | Turns GMR's motion into a file Isaac Lab trains on, with every joint named. Can also repair jumps |
| `check.py` | Looks for a broken recording, and for moves the robot can't follow, before a night is spent on it |
| `train.py` | Trains on one motion, and calls the next three while it does |
| `replay.py` | Lets a checkpoint try the motion once and saves what the robot did |
| `render.py` | Draws that as a GIF, or any other motion |
| `score.py` | Runs 1,000 tries and reports how many finish, why the rest end, and how high the kick goes |
| `compare.py` | Puts the scores of all runs in one table, and their last tries in one GIF |
| `g1.py` | Loads the robot and its motions |
| `tracking.py` | Sets up Isaac Lab's task for `score.py` and `replay.py` |
| `test_motion.py`, `test_training.py` | The tests: `uv run test_motion.py`. GitHub also runs them after every push |

## Worth knowing

**Shoves.** Training shoves the robot every 10 to 15 seconds to make it robust. A try lasts less than 10, so when Isaac
Lab's own evaluation scores first tries, none of them get shoved. `score.py` gives every robot one shove at a random
moment.

**Finished, or finished roughly.** Isaac Lab ends a try when the robot tips over, or when its body, a hand or a foot is
25 cm too high or too low. In a fast kick, a foot is that far off as soon as the robot is a moment late. So in the score
a hand or foot doesn't end a try. If the robot then gets to the end, the try counts as finished roughly. Training still
uses Isaac Lab's rule.

**Finished doesn't mean it turned.** The rules only look at heights and at tilt. A robot that does the spin kick without
spinning breaks none of them. So look at the GIF, and at two numbers in the score: `angle_error_deg` is how far the
robot is turned or tilted away, and `place_error_cm` is how far it is from its place.

**GIFs are not the score.** For a GIF, a checkpoint gets one calm try: no shoves, no sensor noise, a robot of normal
weight, and average grip. The label says when a hand or foot was off, and when the robot "lost it", because its body was
off or it tipped over. The robot then carries on, to show what happens next.

**The spin kick floats.** In the clip, both feet are off the floor for 0.78 s while the body rises only 16 cm. Real
gravity needs 75 cm for that. The robot can't copy it exactly, so in the GIFs it will land before the blue one does.

**What `--jumps` changes.** A video shows how a body moves, but not well how high it is. I checked 139 clips with jumps
from KungfuAthleteBot, which was made with GVHMR and GMR too. Typically a foot sinks 7 cm into the floor, and only 13% of
the 406 jumps rise about as far as gravity makes them. `--jumps` moves the robot up and down until the lower foot stands
on the floor in every frame outside the jumps, and until the body follows gravity inside them. It makes a jump shorter if
the body would have to rise more than 36 cm. That is how high the jump that comes already trained goes.

**What `check.py` calls too fast.** The trained jump's feet are 0.02 to 0.04 s behind its motion. If being 0.04 s late
puts a hand or foot more than 25 cm too high or too low, training ends the try there, even if all else is right.

**Where the numbers come from.** 4,096 robots and 30,000 iterations are Isaac Lab's own. SuperMimic gets 2,048 robots
and batches of 2,048 instead of Isaac Lab's 4,096, which ran out of memory on [someone else's RTX
5080](https://github.com/rzc156/supermimic-rtx5080). That run was at its best after 40,000 iterations, so that is how
long it trains here. A GIF comes after 0, 500, 1,000, 2,000, 4,000... iterations, so each one shows twice the practice of
the one before. SuperMimic skips 500.

**Compare iterations only within a run.** In one iteration, every robot takes 24 steps with PPO and 1 with SuperMimic. A
run with `--start-from` goes on counting where the other one stopped. With 8,192 robots, `--iterations 15000` is as much
practice as 30,000 with 4,096.

**Joint order.** GMR and the simulated G1 list the joints leg by leg. Isaac Lab's ready-made clips list them across the
body: left hip, right hip, waist. Joints in the wrong order load without an error, so everything here goes by name.

## Credits

The training task and the spin kick are from [Isaac Lab](https://github.com/isaac-sim/IsaacLab). The G1 model is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), made by Unitree Robotics. The motion comes from
video with [GVHMR](https://github.com/zju3dv/GVHMR) and [GMR](https://github.com/YanjieZe/GMR). The backflip is from
[KungfuAthleteBot](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot) (Apache 2.0).
