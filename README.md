# Taekwondo G1

Teaching a Unitree G1 humanoid my own taekwondo routine, in simulation.

<img src="docs/routine.gif" width="49%" alt="A G1 bows, does a front kick and two jumping spin kicks, bows again and does a backflip"> <img src="docs/sparring.gif" width="49%" alt="Two G1s bow. The blue one steps in and does a front kick. The red one steps back and answers with an axe kick. They bow again">

<img src="docs/spinkick.gif" width="49%" alt="A G1 does two jumping spin kicks in a row"> <img src="docs/backflip.gif" width="49%" alt="A G1 does a backflip from standing">

*The trained robots, in simulation. Top left, one policy does the whole routine. Top right, two robots do an arranged
drill: both know what comes, so it isn't a fight. The jumps and the kicks of the drill play at a third of the speed, and
the line is the path of the foot. The tiles are 1 m wide.*

I film myself, turn the video into robot motion, and train a policy with reinforcement learning until the robot can
follow the motion without falling. Then I score it over 1,000 tries.

**Status:** it does the whole routine, put together from ready-made recordings, and a
[sparring drill](#step-5-a-sparring-drill) with a second robot. Next they learn to [spar freely](#next-free-sparring),
and later my own moves.

## The routine

Bow, front kick, two jumping spin kicks, bow, backflip. That is 19 seconds, and one policy does all of it.

## Results

| Motion | Trained for | Finished | Foot |
| --- | --- | --- | --- |
| Two jumping spin kicks | 1.1 hours | 1,000 of 1,000 tries | 1.41 m high, and the G1 is 1.32 m tall |
| Backflip | 1.7 hours | 992 of 1,000 tries | 1.27 m high |
| The whole routine | 3.1 hours | 994 of 1,000 tries | 1.44 m high |
| A sparring drill, two robots together | 1 hour each, from the routine on | both of them in 988 of 1,000 tries | front kick 0.72 m, axe kick 1.31 m high |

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

## Step 5: a sparring drill

In taekwondo you learn to spar with drills first: one attacks, and the other one already knows what comes. Here both
bow, the attacker steps in and does a front kick, and the defender steps back and answers with an axe kick. Then the
attacker steps back too, and they bow again.

The moves are recordings of a martial artist. They are from ACCAD, a part of [AMASS](https://amass.is.tue.mpg.de), and
[Kun Zhao moved them onto the G1](https://huggingface.co/datasets/fleaven/Retargeted_AMASS_for_robotics). AMASS is only
for non-commercial use, so the files are not in this repo:

```bash
from=https://huggingface.co/datasets/fleaven/Retargeted_AMASS_for_robotics/resolve/275c4c4a028cadf5241c10a613c2f11913531ad2/g1/ACCAD
curl --location --output ready.npy "$from/Male2MartialArtsStances_c3d/D8%20-%20bow%20to%20ready_poses_120_jpos.npy"
curl --location --output relax.npy "$from/Male2MartialArtsStances_c3d/D4%20-%20ready%20to%20relax_poses_120_jpos.npy"
curl --location --output stepin.npy "$from/MartialArtsWalksTurns_c3d/E3%20-%20advance_poses_120_jpos.npy"
curl --location --output stepback.npy "$from/MartialArtsWalksTurns_c3d/E5%20-%20retreat_poses_120_jpos.npy"
curl --location --output fastkick.npy "$from/Male2MartialArtsKicks_c3d/G3%20-%20front%20kick_poses_120_jpos.npy"
curl --location --output axekick.npy "$from/Male2MartialArtsKicks_c3d/G6%20-%20%20axe%20kick_poses_120_jpos.npy"
```

`--ahead` is the direction in which the opponent stands. The front kick is at 74% of its real speed, because the motor in
the robot's knee is not faster:

```bash
uv run convert.py ready.npy ready.csv --end 3.2 --ahead 90 --jumps
uv run convert.py stepin.npy stepin.csv --start 0.4 --end 1.45 --ahead 90 --jumps
uv run convert.py fastkick.npy fastkick.csv --start 0.2 --end 1.7 --speed 0.74 --ahead 129 --jumps
uv run convert.py stepback.npy stepback.csv --start 5.1 --end 6.2 --speed 1.25 --ahead 90 --jumps
uv run convert.py axekick.npy axekick.csv --start 0.9 --end 2.85 --speed 0.85 --ahead 80 --jumps
uv run convert.py relax.npy relax.csv --start 1.4 --end 4 --ahead 90 --jumps
```

`drill.py` puts them on one clock. `5.3=fastkick.csv` means that the kick starts after 5.3 seconds:

```bash
uv run drill.py --distance 1.35 \
    --attacker 0=ready.csv 3.8=stepin.csv 5.3=fastkick.csv 7.8=stepback.csv 10=relax.csv 13.1=bow \
    --defender 0=ready.csv 5.3=stepback.csv 7.3=axekick.csv 10=relax.csv 13.1=bow
```

Both kicks would hit if the other robot stayed where it is. They miss by 9 and 7 cm, because the other one steps back
in time.

On its own, a robot can't see where it stands. That didn't matter in the routine, but two robots have to keep their
distance. So now each one also sees how far it is from its place next to the other one. Those are three more numbers,
and `widen.py` makes room for them in the policy of the routine. That way nobody starts from zero:

```bash
cd ~/isaaclab-g1
uv run python ~/taekwondo-g1/widen.py logs/rsl_rl/routine-finer/<run>/model_19499.pt logs/wide/model_19499.pt
```

`presets=partner` turns the new sense on. The other new setting makes the training twice as strict about the place. Each
robot trains for an hour, without the other one:

```bash
cd ~/taekwondo-g1
uv run train.py attacker.csv --start-from ~/isaaclab-g1/logs/wide/model_19499.pt --robots 8192 --iterations 6000 env.commands.motion.adaptive_kernel_size=3 env.rewards.motion_global_anchor_pos.params.std=0.15 presets=partner
uv run train.py defender.csv --start-from ~/isaaclab-g1/logs/wide/model_19499.pt --robots 8192 --iterations 6000 env.commands.motion.adaptive_kernel_size=3 env.rewards.motion_global_anchor_pos.params.std=0.15 presets=partner
```

`spar.py` puts both into one simulation, where they can touch and push each other:

```bash
cd ~/isaaclab-g1
uv run python ~/taekwondo-g1/spar.py --tries 1000 --device cuda:0 --save ~/taekwondo-g1/results/sparring \
    --attacker logs/rsl_rl/attacker/<run>/model_25499.pt --defender logs/rsl_rl/defender/<run>/model_25499.pt
```

**In 988 of 1,000 tries both stay on their feet,** although each of them gets a shove at a random moment. On average
they are 3.8 cm away from where they should be. With the policy of the routine, which doesn't see its place and never
practiced the drill, it was 27 cm. The attacker's foot never touched the defender. The defender's foot brushed an arm of
the attacker in 15 tries, and a leg in one.

**It is arranged.** Both know the order by heart. If the attacker stood still, the defender would step back and kick
anyway.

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

## Next: free sparring

For that, the robots have to learn four more things, one after the other:

1. **Stay up when a kick lands.** In a test a robot landed 56 jumping kicks on another one, and fell itself in 29 of
   them. So one policy learns 24 moves in any order (`moves.py`), and gets hit while it does them (`blows.py`). The code
   is here and tested, but the training hasn't run yet.
2. **Aim.** A second, small network looks at the opponent and picks the next move (`aim.py`). The opponent is a dummy
   without a body, which stands there or walks about (`ghost.py`). A move that lands earns a point, and a fall costs one.
   This is ready too, and trains after the first step.
3. **React.** Without the clock of a drill, nobody knows when the other one attacks.
4. **Fight.** Both learn by sparring against each other. [RoboStriker](https://arxiv.org/abs/2601.22517) did this for
   boxing, with the same robot and one graphics card. It first practiced on an opponent that only stood there. Without
   that practice, hits were too rare to learn from.

## Later

- More kicks without filming: [ACCAD](https://accad.osu.edu/research/motion-lab/mocap-system-and-data) has 21
  motion-captured martial arts kicks, and the drill uses two of them.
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
| `film.py` | Makes the GIFs at the top of this page: one or two trained robots, with jumps and kicks in slow motion |
| `score.py` | Runs 1,000 tries and reports how many finish, why the rest end, and how high the kick goes |
| `compare.py` | Puts all runs on the same motion in one table and one GIF |
| `drill.py` | Puts the moves of an attacker and a defender on one clock |
| `widen.py` | Makes room in a trained policy for the new sense: how far it is from its place |
| `spar.py`, `ring.py` | Lets two policies do a drill in one simulation, and the task with two robots for that |
| `moves.py`, `blows.py` | For the next step: 24 moves that can follow each other in any order, and hits from outside |
| `aim.py`, `ghost.py` | For the step after that: one move after the other against a dummy, and the dummy itself |
| `chooser.py`, `aim_task.py` | The small network that picks these moves, and how it trains |
| `aim_score.py`, `aim_film.py` | Test it against a rule written by hand, and make a GIF of a try |
| `g1.py` | Shared by the scripts for motions: the robot, and how to read a motion |
| `runs.py` | Shared by the scripts for training: the two methods, and a run with its files |
| `tracking.py` | Shared by the scripts inside Isaac Lab: the task and its rules |
| `test_motion.py`, `test_training.py` | The tests: `uv run test_motion.py`. GitHub also runs them after every push |
| `test_blows.py`, `test_aim.py` | The tests that need Isaac Lab: `cd ~/isaaclab-g1 && uv run --with pytest pytest ~/taekwondo-g1/test_blows.py ~/taekwondo-g1/test_aim.py` |

## Credits

The training task and the spin kick are from [Isaac Lab](https://github.com/isaac-sim/IsaacLab). The G1 model is from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), made by Unitree Robotics. The motion comes from
video with [GVHMR](https://github.com/zju3dv/GVHMR) and [GMR](https://github.com/YanjieZe/GMR). The front kick and the
backflip are from [KungfuAthleteBot](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot) (Apache 2.0). The moves of
the sparring drill are ACCAD's martial arts recordings in [AMASS](https://amass.is.tue.mpg.de), which
[Kun Zhao](https://huggingface.co/datasets/fleaven/Retargeted_AMASS_for_robotics) moved onto the G1. They are for
non-commercial use.

The code here is under the [MIT License](LICENSE). The motions, the robot's model and the tools keep their own licenses.
