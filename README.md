# Taekwondo G1

Teaching a Unitree G1 humanoid my own taekwondo routine, in simulation.

<img src="docs/routine.gif" width="66%" alt="A G1 bows, does a front kick and two jumping spin kicks, bows again and does a backflip">

<img src="docs/spinkick.gif" width="49%" alt="A G1 does two jumping spin kicks in a row"> <img src="docs/backflip.gif" width="49%" alt="A G1 does a backflip from standing">

*The trained robot, in simulation. At the top, one policy does the whole routine. The jumps play at a third of the
speed, and the orange line is the path of the foot. The tiles are 1 m wide.*

I film myself, turn the video into robot motion, and train a policy with reinforcement learning until the robot can
follow the motion without falling. Then I score it over 1,000 tries.

**Status:** it does the whole routine, put together from ready-made recordings. Next it gets a
[sparring partner](#next-a-sparring-partner), and later my own moves.

## The routine

Bow, front kick, two jumping spin kicks, bow, backflip. That is 19 seconds, and one policy does all of it.

## Results

| Motion | Trained for | Finished | Foot |
| --- | --- | --- | --- |
| Two jumping spin kicks | 1.1 hours | 1,000 of 1,000 tries | 1.41 m high, and the G1 is 1.32 m tall |
| Backflip | 1.7 hours | 992 of 1,000 tries | 1.27 m high |
| The whole routine | 3.1 hours | 994 of 1,000 tries | 1.44 m high |

This is on an RTX 5080, with 8,192 robots at once. In every try the robot gets a shove at a random moment, and its weight,
its grip and the noise of its sensors are random too. [What counts as finished](docs/rules.md#the-score).

**A robot can only learn what is possible.** At first it fell in all 1,000 tries. In the recording, the body
floats: it is in the air for 0.8 s, but rises only 16 cm. Gravity would bring it down in less than half that time. So
`convert.py` gave the jumps real gravity, and they became 0.54 s long and 36 cm high. I tried that and one other idea,
each for 2,000 iterations or 18 minutes:

| Spin kick | Finished, out of 1,000 |
| --- | --- |
| As recorded | 0 |
| Practice the two seconds before a mistake too | 0 |
| Real jumps | 991 |
| Both | 1,000 |

**A score only sees what it looks for.** The first backflip got to the end in 995 of 1,000 tries. Then I measured how
close its head came to the floor, and it touched it nearly every time. The next one kept its head up, but put a hand
through the floor, because the hands of the simulated robot aren't solid. So now a try ends when either happens, and
training is stricter still. The robot learned to jump higher instead. Its head now stays about 18 cm above the floor.

**First learn it, then learn it cleanly.** After 2.3 hours, 995 of 1,000 tries got through the whole routine. But only
708 finished: in the others a hand or foot was more than 25 cm too high or too low on the way. In training it was allowed
to be off by 50 cm, because the backflip needs that at first. So how clean a checkpoint was came down to luck: 603 clean
tries after 8,000 iterations, 1 after 10,000 and 768 after 12,000. Then I trained the same policy for 46 more minutes, now
with a limit of 25 cm. That was enough: 994 of 1,000 finish. And it isn't luck anymore. Four checkpoints on the way there
finished 989 to 997.

## Setup

Needs an NVIDIA graphics card, driver 595.58.03 or newer, Ubuntu 22.04 or newer, [uv](https://docs.astral.sh/uv/) and
10 GB of disk space. I use an RTX 5080.

```bash
git clone https://github.com/Wavy-Hec/taekwondo-g1 ~/taekwondo-g1
```

```bash
cd ~/taekwondo-g1 && bash setup.sh
```

This installs Isaac Lab in `~/isaaclab-g1`, at the exact version I use. If it stops, it says what is missing. Fix that
and run it again. At the end it draws a jump that comes already trained, in `results/jump`, and scores it. Nearly all of
its 1,000 tries should finish.

Everything below runs from `~/taekwondo-g1`. Find out how many robots the card should train at once. Take the row with
the fewest hours. It ends with the options for `train.py`:

```bash
uv run bench.py
```

## Step 1: the spin kick that comes with Isaac Lab

The clip is two jumping spin kicks in a row. Give its jumps real gravity, and then train on it, with the options from
`bench.py` here and in the next steps:

```bash
uv run convert.py g1_spinkick.npz spinkick.csv --jumps 2.07-2.87 4.67-5.47
```

```bash
uv run train.py spinkick.csv --robots 8192 --iterations 15000 env.commands.motion.adaptive_kernel_size=3
```

This runs for 2.2 hours on an RTX 5080, so turn off automatic suspend first. GIFs of what the robot can do so far appear
in `results/spinkick`. The grey robot is the policy, and the blue one is the motion it follows. At the end come a GIF
with all of them side by side, and [the score](docs/rules.md#the-score). I stopped mine with Ctrl+C after half of it,
because it finished every try.

Ctrl+C stops the training and goes straight to the end. To carry on later:

```bash
uv run train.py --resume spinkick
```

To see the training's numbers as graphs:

```bash
uv run --directory ~/isaaclab-g1 tensorboard --logdir logs/rsl_rl
```

## Step 2: my own moves

Set up two tools once. [GVHMR](https://github.com/ryanrudes/gvhmr) gets the body motion out of a video. This fork
installs on RTX 50 cards, and the original would play a 60 fps video at half speed. It reads the camera's lens from the
video with exiftool. mpv is for finding the moments of a jump:

```bash
sudo apt install libimage-exiftool-perl mpv
```

GVHMR asks for free [SMPL-X](https://smpl-x.is.tue.mpg.de/) and [SMPL](https://smpl.is.tue.mpg.de/) accounts:

```bash
git clone https://github.com/ryanrudes/gvhmr ~/gvhmr && cd ~/gvhmr && scripts/install.sh --cuda cu128 -y && bin/gvhmr auth smpl
```

[GMR](https://github.com/YanjieZe/GMR) moves it onto the G1. It needs a body model that GVHMR has downloaded:

```bash
git clone https://github.com/YanjieZe/GMR ~/GMR && mkdir -p ~/GMR/assets/body_models/smplx && cp ~/gvhmr/inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz ~/GMR/assets/body_models/smplx/
```

Then, for every move:

1. Film it: phone on a tripod, 60 fps, bright light, whole body in frame the whole time. Copy the original file from the
   phone to `~/taekwondo-g1/kick.mp4`. Only that one says which lens it was, and without it distances come out wrong.
2. Get the body motion. `-s` says that the camera stood still. For a new video with the same name, delete
   `~/gvhmr/outputs/demo/kick` first:

   ```bash
   cd ~/gvhmr && bin/gvhmr demo ~/taekwondo-g1/kick.mp4 -s
   ```

3. Move it onto the G1:

   ```bash
   cd ~/GMR && uv run scripts/gvhmr_to_robot.py --gvhmr_pred_file ~/gvhmr/outputs/demo/kick/hmr4d_results.pt --robot unitree_g1 --save_path ~/taekwondo-g1/kick.pkl
   ```

4. Find out when the move starts and ends, and for every jump the last picture with a foot on the floor and the first
   one with a foot back. mpv shows the time. Space pauses, and `.` and `,` go one picture forward and back:

   ```bash
   cd ~/taekwondo-g1 && mpv --osd-level=2 --osd-fractions kick.mp4
   ```

5. Convert it with these times. Several jumps get a space in between. For a move without one, write `--jumps` with
   nothing after it:

   ```bash
   uv run convert.py kick.pkl kick.csv --start 1.5 --end 6 --jumps 3.23-3.87
   ```

6. Check it. If it says `LOOK`, [here is what helps](docs/rules.md#checkpy):

   ```bash
   uv run check.py kick.csv --show
   ```

7. Train on it. If I change the motion later, it needs a new name, or `compare.py` mixes them up:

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
uv run convert.py backflip.npz backflip.csv --end 1.3 --speed 0.6 --jumps 0.72-1.02
```

```bash
uv run train.py backflip.csv --robots 8192 --iterations 15000 env.terminations.ee_body_pos.params.threshold=0.5 env.commands.motion.adaptive_kernel_size=3
```

The file says 50 frames per second, but it was recorded at 30, so `--speed 0.6` is the real speed. The jump is from 1.20
to 1.70 s in [the video](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot/resolve/ff09f3795dc99bef73b21413b03fa8470917a22c/kungfu_gvhmr_video_demo/collection_gvhmr/jump/278/278.mp4), and at 0.6 times that in the file.
`check.py` marks `0.04 s late`: the feet are too fast, and a flip can't be slower. So the last setting lets hands and
feet be 50 cm too high or too low before a try ends, instead of 25.

I trained mine in three steps, 12,000 iterations in all, because I added the rules about its head and hands on the way.
They are now there from the start, and one run gets most of the way: after 1.2 hours and 7,000 iterations, 996 of 1,000
tries reached the end without a fall. But only 475 did it cleanly. In the others a hand or a foot was off, so the result
above, with more training, is still the better one.

## Step 4: the whole routine

`routine.py` makes the bow and puts the moves together. Each one starts where the last one ended. The front kick is
number 439 of the same collection, and the spin kick is cut off after its landing:

```bash
curl --location --output frontkick.npz https://huggingface.co/datasets/LuluCao/KungfuAthleteBot/resolve/ff09f3795dc99bef73b21413b03fa8470917a22c/kungfu_athlete_for_g1_29dof/datasets/org_smooth/ground_smoothed/439/439.npz
```

```bash
uv run convert.py frontkick.npz frontkick.csv --start 0.4 --end 1.78 --speed 0.6 --jumps
```

Unlike the backflip, this one really was recorded at 50 frames per second. So the front kick is at 60% of its real speed
here, and still has to get faster.

```bash
uv run convert.py g1_spinkick.npz spinkick-short.csv --end 7.2 --jumps 2.07-2.87 4.67-5.47
```

```bash
uv run routine.py bow frontkick.csv spinkick-short.csv bow backflip.csv --save routine.csv
```

```bash
uv run train.py routine.csv --robots 8192 --iterations 15000 env.terminations.ee_body_pos.params.threshold=0.5 env.commands.motion.adaptive_kernel_size=3
```

This runs for 2.3 hours. Then it goes on for another 46 minutes from there, without the setting that gives hands and feet
more room:

```bash
uv run train.py routine.csv --name routine-finer --start-from routine --robots 8192 --iterations 4500 env.commands.motion.adaptive_kernel_size=3
```

The same works with my own moves later: any file from `convert.py` can take the place of these.

## Trying ideas

Any of Isaac Lab's settings can go at the end of `train.py`. Give the run its own `--name`. Then this puts all runs on
the same motion in one table, with the best on top, and in one GIF:

```bash
uv run compare.py
```

The results above use real jumps and practice before mistakes. I haven't tried the other ideas yet:

| Idea | Add this |
| --- | --- |
| SuperMimic, a newer, experimental method in Isaac Lab. [Someone else's version](https://github.com/rzc156/supermimic-rtx5080) learned 38 of 40 motions in 2.7 hours on an RTX 5080 | `--trainer supermimic` |
| Start from the spin kick instead of from nothing. `pretrained` starts from the jump that comes already trained | `--start-from spinkick` |
| More room for a fast kick, as for the backflip | `env.terminations.ee_body_pos.params.threshold=0.5` |
| Scale everything the policy sees to a similar size, like [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking), where this task comes from | `agent.actor.obs_normalization=true agent.critic.obs_normalization=true` |
| BeyondMimic's sensor noise for joint speeds, a third of Isaac Lab's | `env.observations.policy.joint_vel.noise.n_min=-0.5 env.observations.policy.joint_vel.noise.n_max=0.5` |
| Practice the two seconds before a mistake too, as in BeyondMimic's paper | `env.commands.motion.adaptive_kernel_size=3` |

## Next: a sparring partner

1. **Arranged sparring.** One robot attacks. The other one steps back, blocks and answers, as in the one-step sparring
   drill of taekwondo. Both follow recordings that fit together.
2. **Free sparring.** Both learn by sparring against each other. [RoboStriker](https://arxiv.org/abs/2601.22517) did this
   for boxing, with the same robot and one graphics card, in three stages: copy recorded moves, which this project does
   for one recording at a time, learn to do them on a short command, and then fight by choosing commands. Even then, it
   first practiced on an opponent that only stood there. Without that practice, hits were too rare to learn from.

## Later

- Kicks without filming: [ACCAD](https://accad.osu.edu/research/motion-lab/mocap-system-and-data) has 21 motion-captured
  martial arts kicks, free to use with credit. GMR reads them in [AMASS](https://amass.is.tue.mpg.de/)'s SMPL-X format.
- Put a target where the foot passes and count hits.

## The scripts

Every limit and default that changes a result is in [docs/rules.md](docs/rules.md), with the reason for it.

| File | What it does |
| --- | --- |
| `setup.sh` | Gets a new computer ready |
| `bench.py` | Finds out how many robots to train at once |
| `convert.py` | Turns GMR's motion into a file Isaac Lab trains on, and repairs its jumps |
| `routine.py` | Makes a bow, and puts several moves together into one routine |
| `check.py` | Looks for a broken recording before a night is spent training on it |
| `train.py` | Trains on one motion, and calls the next three for the GIFs and the score |
| `replay.py` | Lets a checkpoint try the motion once and saves what the robot did |
| `render.py` | Draws that as a GIF, or any other motion |
| `film.py` | Makes the GIFs at the top of this page: the trained robot, with its jumps in slow motion |
| `score.py` | Runs 1,000 tries and reports how many finish, why the rest end, and how high the kick goes |
| `compare.py` | Puts all runs on the same motion in one table and one GIF |
| `g1.py` | Shared by the scripts for motions: the robot, and how to read a motion |
| `runs.py` | Shared by the scripts for training: the two methods, and a run with its files |
| `tracking.py` | Shared by the scripts inside Isaac Lab: the task and its rules |
| `test_motion.py`, `test_training.py` | The tests: `uv run test_motion.py`. GitHub also runs them after every push |

## Credits

The training task and the spin kick are from [Isaac Lab](https://github.com/isaac-sim/IsaacLab). The G1 model is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), made by Unitree Robotics. The motion comes from
video with [GVHMR](https://github.com/zju3dv/GVHMR) and [GMR](https://github.com/YanjieZe/GMR). The front kick and the
backflip are from [KungfuAthleteBot](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot) (Apache 2.0).

The code here is under the [MIT License](LICENSE). The motions, the robot's model and the tools keep their own licenses.
