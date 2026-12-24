#!/usr/bin/env bash
# Get the G1's 3D model, the spin kick and Isaac Lab. If something goes wrong, run it again.
# Isaac Lab goes to ~/isaaclab-g1, or to $ISAACLAB if that is set, here and for train.py.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
isaaclab="${ISAACLAB:-$HOME/isaaclab-g1}"
commit=d1ee50a27686bce95ea839a707b01f7ea5e7dbf2 # the version these scripts were tested with
driver_needed=595.58.03                         # for its PyTorch and CUDA 13

say() { printf '\n== %s\n' "$*"; }
stop() { printf '\nStopped: %s\n' "$*" >&2 && exit 1; }

say "Checking the computer"
command -v git >/dev/null || stop "git is missing. Install it with: sudo apt install git"
command -v curl >/dev/null || stop "curl is missing. Install it with: sudo apt install curl"
command -v uv >/dev/null ||
    stop "uv is missing. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh
Then open a new terminal and run this again"
command -v nvidia-smi >/dev/null || stop "nvidia-smi is missing, so there is no NVIDIA driver"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)"
printf '%s\n' "$driver_needed" "$driver" | sort --version-sort --check=quiet ||
    stop "the driver is $driver, and Isaac Lab needs $driver_needed or newer.
Ubuntu's Additional Drivers app installs newer ones"

say "The G1's 3D model"
cd "$here"
if [ ! -f mujoco_menagerie/unitree_g1/g1.xml ]; then
    rm -rf mujoco_menagerie # in case an earlier download was cut short
    git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie
    git -C mujoco_menagerie sparse-checkout set unitree_g1
fi

say "The spin kick"
clips=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/Motions/G1/v1
if [ ! -f g1_spinkick.npz ]; then
    curl --fail --location --output g1_spinkick.npz.part "$clips/g1_spinkick.npz"
    mv g1_spinkick.npz.part g1_spinkick.npz
fi

say "Isaac Lab, in $isaaclab"
git init --quiet "$isaaclab"
cd "$isaaclab"
if [ "$(git rev-parse --verify --quiet HEAD)" != "$commit" ]; then
    git fetch --depth 1 https://github.com/isaac-sim/IsaacLab "$commit" # without its history
    GIT_LFS_SKIP_SMUDGE=1 git checkout --quiet "$commit" # only its tests and docs need Git LFS
fi
uv sync --extra rsl-rl --extra video

say "Testing the scripts"
cd "$here"
uv run test_motion.py
uv run test_training.py

say "Drawing the jump that comes already trained"
cd "$isaaclab"
jump="$here/results/jump/pretrained.npz"
CUDA_VISIBLE_DEVICES="" uv run python "$here/replay.py" --checkpoint pretrained --device cpu --save "$jump"
uv run --directory "$here" render.py "$jump"

say "Scoring the same jump. The first time takes a few minutes"
uv run python "$here/score.py" --checkpoint pretrained

say "Ready. If nearly all 1,000 tries finished, everything works. Next: uv run bench.py"
