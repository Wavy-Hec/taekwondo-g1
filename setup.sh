#!/usr/bin/env bash
# Get this computer ready to train: the G1's 3D model, Isaac Lab, and the spin kick recording.
#
#     bash setup.sh
#
# It takes about 10 GB and can be run again if something goes wrong: what is already there is kept.
# Isaac Lab goes to ~/isaaclab-g1. To put it somewhere else, set ISAACLAB to that folder, here and for train.py.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
isaaclab="${ISAACLAB:-$HOME/isaaclab-g1}"
commit=d1ee50a27686bce95ea839a707b01f7ea5e7dbf2 # the exact version these scripts were tested with
driver_needed=595.58.03                         # for this version's PyTorch and CUDA 13

say() { printf '\n== %s\n' "$*"; }
stop() { printf '\nStopped: %s\n' "$*" >&2 && exit 1; }

say "Checking the computer"
command -v git >/dev/null || stop "git is missing. Install it with: sudo apt install git"
command -v curl >/dev/null || stop "curl is missing. Install it with: sudo apt install curl"
command -v uv >/dev/null ||
    stop "uv is missing. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh
Then open a new terminal, which knows where uv is, and run this again"
command -v nvidia-smi >/dev/null || stop "nvidia-smi is missing, so there is no NVIDIA driver"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
oldest="$(printf '%s\n%s\n' "$driver" "$driver_needed" | sort -V | head -n 1)"
[ "$oldest" = "$driver_needed" ] || stop "the driver is $driver, and Isaac Lab needs $driver_needed or newer.
Ubuntu's Additional Drivers app installs newer ones"

say "The G1's 3D model"
cd "$here"
if [ ! -f mujoco_menagerie/unitree_g1/g1.xml ]; then
    rm -rf mujoco_menagerie # in case an earlier download was cut short
    git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
    git -C mujoco_menagerie sparse-checkout set unitree_g1
fi

say "The spin kick recording"
clips=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/Motions/G1/v1
if [ ! -f g1_spinkick.npz ]; then
    curl --fail --location --output g1_spinkick.npz.part "$clips/g1_spinkick.npz"
    mv g1_spinkick.npz.part g1_spinkick.npz
fi

say "Isaac Lab, in $isaaclab"
if [ ! -d "$isaaclab/.git" ]; then
    git init --quiet "$isaaclab"
    git -C "$isaaclab" remote add origin https://github.com/isaac-sim/IsaacLab
fi
cd "$isaaclab"
if [ "$(git rev-parse --verify --quiet HEAD || true)" != "$commit" ]; then
    git fetch --depth 1 origin "$commit"
    git checkout --quiet "$commit"
fi
uv sync --extra rsl-rl --extra video

say "Testing the scripts"
cd "$here"
uv run test_motion.py
uv run test_training.py

say "Scoring the jump that comes already trained. The first time takes a few minutes, to compile the physics"
cd "$isaaclab"
uv run python "$here/score.py" --checkpoint pretrained

say "Drawing a GIF of the same jump, the way train.py does"
CUDA_VISIBLE_DEVICES="" uv run python "$here/replay.py" --checkpoint pretrained --device cpu --save "$here/results/jump"
cd "$here"
uv run render.py results/jump/pretrained.npz

say "Ready. If nearly all 1,000 tries finished, everything works. Next: uv run bench.py"
