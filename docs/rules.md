# Rules and numbers

Every limit and default that changes a result, and why it is there.

## `convert.py`

| Rule | Why |
| --- | --- |
| With `--jumps`, gravity shapes the jumps, and the lower foot stands on the floor the rest of the time. The pose stays the same | A video doesn't show well how high a body is. In 139 clips made with GVHMR and GMR, a foot typically sinks 7 cm into the floor |
| Without `--jumps`, the whole clip moves up or down until the lower foot's median height is 0 | The median ignores jumps and single bad pictures |
| In a jump the body rises 36 cm at most. That takes 0.54 s, and a longer jump gets shorter | The jump that comes already trained goes this high |
| `--speed 0.7` also makes a jump longer, so the body has to rise twice as far | Gravity doesn't get slower |
| Other moments in the air are named, if both feet are 10 cm up at some point and it's not within 0.2 s of a jump. They start and end at 3 cm | Maybe I forgot a jump. The times come from the recording and can be half a second off, so read them off the video. If I'm not in the air there, `--jumps` has already fixed it |
| `--start`, `--end` and `--jumps` are seconds of the video. After that, seconds count from the start of the clip | `uv run render.py kick.csv` draws a GIF with that clock |
| Every clip starts at the origin and has 30 frames per second | Isaac Lab expects 30. Jumps start and end on the nearest 1/30 s |
| In motions from GMR and KungfuAthleteBot, the first frame is there twice | GMR leaves out the video's first picture, so all times would be a frame early |
| Joints go by name | GMR and the simulated G1 list them leg by leg, and Isaac Lab's clips across the body: left hip, right hip, waist. In the wrong order they load without an error |

## `routine.py`

| Rule | Why |
| --- | --- |
| The robot bows by 40°. It takes 1 s to go down, stays there for 0.6 s and takes 1 s to come up. Its hips go back at the same time | Its center of mass has to stay above its feet, or it falls forward |
| Every move is turned and shifted, so that it starts where the last one ended and faces the same way | On their own, all clips start at the origin |
| Between two moves, no joint turns faster than 2.5 rad/s on average, and the change takes at least 0.4 s | The end of one move and the start of the next are different poses, and the robot can't jump from one to the other |

## `drill.py`

| Rule | Why |
| --- | --- |
| In the drill of the README, the two start 1.35 m apart | There, both kicks would hit if the other robot stayed where it is. It steps back, so the front kick misses by 9 cm and the axe kick by 7 cm |
| A move starts at its second, from where the robot stands then. The defender's whole motion is turned around, so that the two face each other | So both follow one clock, and their moves fit together |
| Before a move the robot waits in its last pose, and changes into the new one just in time | As in `routine.py`, no joint may turn too fast |

## `check.py`

`LOOK` marks what is over its limit. Passing means that the recording isn't broken, not that the robot can do it. All
six of Isaac Lab's own G1 clips pass.

| Check | Limit | What it is |
| --- | --- | --- |
| foot in the floor | 5 cm | How deep the lowest point of a foot is in the floor |
| joint past its range | 30° | How much further a joint bends than the G1's can |
| motor speed | 100% | How fast a joint turns, compared with the top speed of its motor in Isaac Lab. In rad/s, that is 20 for knee and hip roll, 32 for hip pitch, hip yaw and waist yaw, 22 for wrist pitch and yaw, and 37 for the rest |
| body speed | 4 m/s | How fast the pelvis moves |
| 0.04 s late | 25 cm | How much too high or too low a hand or foot is if the robot does everything right, but a moment too late. Sideways doesn't count. Training ends a try at 25 cm, and the trained jump's feet are 0.02 to 0.04 s late |
| parts overlap | 3 cm | How deep two parts of the robot are in each other |

| Problem | What helps |
| --- | --- |
| Too fast: `0.04 s late`, `motor speed` or `body speed` | `convert.py --speed 0.7`. In a jump, give hands and feet more room in training instead, as for the backflip |
| The highest foot is lower than in the video. It is measured at the ankle, so a kick at the height of my head should reach about 1.3 m | It was too fast for the camera. Film it in brighter light, or kick slower |
| Anything else | The recording may be wrong there. At the start or the end, cut it off |

## `train.py` and `bench.py`

50 times a second, the policy, a small neural network, says where every joint should go. That is one step. The robot
earns points for being close to the motion, and loses some for jerky commands, for joints at their limits and for
hitting itself. After every iteration, the policy is changed a little towards what earned more.

| | PPO, the default | `--trainer supermimic` |
| --- | --- | --- |
| Learns from | what the robots try out | its own predictions of what they would do |
| Robots | 4,096 | 2,048 |
| Iterations | 30,000 | 40,000 |
| Steps per robot in an iteration | 24 | 1 |
| Checkpoint every | 500 iterations | 1,000 iterations |
| GIFs after | 0, 500, 1,000, 2,000, 4,000... 64,000, and at the end | 0, 1,000, 2,000, 4,000... 64,000, and at the end |
| Disk space per run | 0.4 GB | 5 GB |
| Why | Isaac Lab's own numbers | Isaac Lab's 4,096 robots and batches of 4,096 ran out of memory on [someone else's RTX 5080](https://github.com/rzc156/supermimic-rtx5080), so both are 2,048. That run was at its best after 40,000 iterations. `presets=state_obs`, because Isaac Lab demands it |

| Rule | Why |
| --- | --- |
| Ctrl+C loses the iterations since the last checkpoint | Isaac Lab only saves there |
| After an error, training goes on from the last checkpoint. It gives up if there is no new one since the last start | One error shouldn't end the night |
| If a robot falls so badly that its simulation breaks, its try ends, and that step earns no points. Only with PPO, because SuperMimic refuses these rules | Isaac Lab would end the whole training. It is rare, 17 of 42,295 tries in a test, but a night has millions |
| In training, a try also ends when the middle of the head is less than 20 cm above the floor, or when the fingertips go below it. Only with PPO | Without this, the robot learned to flip over its head |
| `--start-from` goes on counting where the other run stopped, but learns at full speed again | The motion is new |
| Training and the score use the same random numbers every time, seed 42 | To see if an idea is better or was only lucky, train both runs again with `agent.seed=7`, under other names |
| `bench.py` tries 2,048, 4,096, 8,192 and 16,384 robots, or those after `--robots`. It trains for 60 iterations and measures the last 30. All rows are for the same amount of practice: 8,192 robots get as much in 15,000 iterations as 4,096 in 30,000 | If two rows are close, take fewer robots. PPO then changes the policy more often |

## The score

1,000 tries at the whole motion, with the run's last checkpoint, even if an earlier one was better.

Every run gets the same test, even if these were changed for its training: Isaac Lab's own rules, sensor noise, starting
positions, and random weight and grip. All other settings stay, because the policy may need them. So a run with a
changed robot or changed physics, like `env.sim.gravity`, can't be compared with the rest.

| Result | The robot |
| --- | --- |
| finished | got to the end and broke no rule |
| finished roughly | got to the end, but a hand or foot was more than 25 cm too high or too low on the way |
| body too high or too low | was more than 25 cm off |
| tilted differently than the motion | fell, or leaned by 78° when the motion stands upright |
| its head touched the floor | had the middle of its head less than 11 cm above the floor. From there the head reaches 10 cm down |
| a hand went through the floor | had its fingertips more than 5 cm below the floor. The hands of Isaac Lab's robot aren't solid |
| fell so badly that its simulation broke | had a position or speed that was no longer a number |

Training also ends a try when a hand or foot is off. In a fast kick that happens as soon as the robot is a moment late,
so the score doesn't.

`compare.py` puts the run with the most finished tries on top. Finished roughly decides a tie, so if no run finishes,
look at how high the foot gets before believing the order. The hours are the training up to the scored checkpoint,
without the run that it started from.

**Shoves.** Training shoves the robot every 10 to 15 seconds to make it robust. A try there lasts 10 at most, so when
Isaac Lab's own evaluation scores first tries, none of them get shoved. `score.py` shoves every robot once, at a random
moment and as hard as in training: by up to 0.5 m/s in x and in y.

**Two robots.** `spar.py` uses the same rules, for each of the two. It gives each of them one shove, at its own random
moment. If both fall, only the first one counts, because it often takes the other one along. After a fall, nothing else
counts in that try. A foot touches the other robot from 1 N on. Everything is solid but the hands, which this robot
doesn't have. `distance_error_cm` is how far the attacker is from its place next to the defender, on average over all
moments in which both stand. In training, a robot sees its own place with an error of up to 5 cm.

**Finished doesn't mean it kicked, turned or bowed.** The rules only look at heights and at tilt. A robot that never
spins in the spin kick can finish, and so can one that skips a bow. One that only stands still during the whole spin
kick finishes roughly. So look at the GIF, and at these averages over the tries that got to the end:

| | In `score.json` | What it is |
| --- | --- | --- |
| foot | `kick_height_m` | How high the ankle gets, of the foot that goes highest in the motion |
| pose | `body_error_cm` | How far off the pose is |
| place | `place_error_cm` | How far the robot is from its place |
| angle | `worst_angle_deg`, `worst_angle_at_s` | How far it is turned or tilted away at the worst moment, and when. A robot that skips a bow of 45° gets 44°. The trained jump gets 29°, when its fastest turn begins |

The last line, like "Most go wrong between 2.0 and 2.5 s", counts every try that didn't finish, also those that finished
roughly. What counts is the first moment a hand or foot was off, or else the end of the try.

## The GIFs

A checkpoint gets one calm try: it starts exactly on the motion, without shoves and sensor noise, and with a robot of
normal weight and average grip. So a good GIF doesn't mean a good score.

The label says when a hand or foot was off, and when the try failed by the rules of the score. The robot then carries
on, to show what happens next. The tiles are 1 m wide.

`film.py` makes the ones at the top of the README. It shows the same calm try without the blue robot, and in slow motion
while both feet are at least 4 cm above the floor. With two robots, the kicks are in slow motion.

The processor plays these tries, so the graphics card can go on training. A GIF is 480 pixels wide. Side by side, each
try gets 256, with four in a row. `render.py` has options for the size and the angle.

## `moves.py` and `blows.py`

These are for the next step, and no policy has trained with them yet.

| Rule | Why |
| --- | --- |
| Each of the 24 moves starts and ends in the same guard | So they can follow each other in any order |
| One step ahead is there twice, once at 2.5 times the recorded speed. That makes 0.58 m/s instead of 0.33 | With the slow one, nobody who walks away at 0.5 m/s can be reached |
| In a sequence, every move begins with a turn of up to 30° to either side. It takes 0.4 s | A fighter has to turn towards the opponent, and the recordings all go straight on |
| Before and after a move, 0.1 s of the recording stay. As long as no joint is faster than 0.6 rad/s, the robot counts as waiting, and that is cut off | A fight has no long pauses |
| Between two moves there is a pause of up to 0.5 s | So the robot also learns to wait in its guard |
| Somebody hits the robot every 3 seconds on average, with 4 to 20 Ns for 40 to 100 ms | That is what landed kicks did in a simulation with two robots |
| Half of its own kicks land, and push the foot back as hard | Kicking at a target that isn't there is easier than hitting one |
| The normal score has no blows. `score.py --blows` adds them | So all results can be compared |

## `aim.py`

This is for the step after that, and no network has trained with it in the simulation yet.

| Rule | Why |
| --- | --- |
| The policy that knows the moves doesn't learn any more. A small network picks the next move, and how far to turn at its beginning: 13 choices from 30° to the right to 30° to the left | Learning both at once is much harder. And a rule or a person can pick the moves in the same way |
| It looks every 0.1 s, but it can only pick when the robot is back in its guard | The moves were only recorded from guard to guard |
| It sees the opponent from the guard: how far ahead and to the left, how far away, and how fast it walks | That is what a camera could give |
| The dummy has a G1's height: a trunk 32 cm wide, from 65 to 110 cm above the floor, and a head. It has no legs | A kick below the belt doesn't count in taekwondo either |
| A move lands if the ankle or the toes are in it and faster than 2 m/s, once for each move | Touching it slowly is no kick |
| It appears 1 to 2.5 m away, at most 60° to the side. Every 2 s on average it chooses anew: 3 of 10 times it stands still, and otherwise it walks somewhere at up to 0.5 m/s | From far away the robot has to step closer first |
| It never comes closer than 0.6 m, so a robot that walks into it pushes it along. It never goes further away than 3 m | Nobody walks through the robot, and a match has a ring |
| When a move lands, the foot gets pushed back, and a new dummy appears once the robot is back in its guard | Landing a kick is harder than kicking the air |
| +1 for a move that lands and -1 for a fall. A point 10 s later counts half | Without the -1, a fall would only cost the points that could have come after it |
| `aim_score.py` gives a rule written by hand the same task: kick if the dummy will be where a kick lands best, and otherwise take the step after which that will be soonest | A trained network is only worth it if it beats a simple rule |
| That rule kicks if it misses the best place by less than 14 cm, and counts on 0.4 m/s for the way that is left | The trunk reaches 16 cm to each side, and the steps make 0.2 to 0.6 m/s |
| The score: 1,000 robots get 20 s each against dummies that stand still, that walk about as in training, and that walk straight away at 0.25 m/s until the first kick lands. With one shove after 10 to 15 s, the noise of the training and its rules for a fall. The median only counts robots that landed a kick | So the network and the rule get the same test |
