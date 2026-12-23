#!/usr/bin/env bash
# Builds the Python environments for run.sh. Run it in this directory (<repository>/timings):
#
#   bash prepare.sh cpu     # on a machine with the architecture of the CPU node
#   bash prepare.sh gpu     # on a machine with the architecture of the GPU node
#
# Needs network access. The environments contain compiled packages, so each must be built on the
# architecture it is run on (x86_64 / aarch64); they are kept apart in env/cpu and env/gpu, and
# run.sh refuses to use one that was built on another architecture. The MACE-MP-0 model is
# downloaded to ~/.cache/mace, which the compute node must see as well.
#
# Settings (environment variables):
#   PYTHON           Python 3.10-3.12 interpreter (3.12 recommended)                [python3]
#   TORCH_SPEC       torch requirement     [torch==2.5.1; gpu on aarch64: torch==2.6.0]
#   TORCH_INDEX_URL  wheel index of torch  [cpu: .../whl/cpu; gpu: .../whl/cu118 (x86_64), .../whl/cu126 (aarch64)]
#   USE_SITE_TORCH   1: use the torch of the loaded site module / PYTHON instead of installing one
#                    (the environment is then created with --system-site-packages)
#
# Notes on the GPU environment:
# * On x86_64 it has the torch version of the CPU timings (2.5.1), in the build for CUDA 11.8, which
#   also runs with old NVIDIA drivers; .../whl/cu121 and .../whl/cu124 have builds for newer CUDA.
# * torch 2.5.1 has no CUDA build for aarch64; there, 2.6.0 with CUDA 12.6 is used, the closest one
#   that has.
# * If the cluster provides its own torch, or these builds do not fit its driver, set TORCH_SPEC /
#   TORCH_INDEX_URL or USE_SITE_TORCH=1.
# * chgnet 0.4.2 has no aarch64 wheel and is compiled from source there (needs a C compiler). If
#   that fails, the preparation goes on without it and the timings are made for MACE-MP-0 only.

set -u -o pipefail

KIND=${1:-}
case "$KIND" in cpu|gpu) ;; *) echo "usage: $0 cpu|gpu" >&2; exit 2 ;; esac

die() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "[$(date +%H:%M:%S)] $*"; }

HERE=${SLURM_SUBMIT_DIR:-$PWD}
REPO=$(cd "$HERE/.." && pwd)
[ -f "$REPO/python/machine_learning/mlip_timing.py" ] || die "run this in the directory timings of the code repository"

PYTHON=${PYTHON:-python3}
USE_SITE_TORCH=${USE_SITE_TORCH:-0}
ARCH=$(uname -m)
if [ "$KIND" = cpu ]; then
    TORCH_SPEC=${TORCH_SPEC:-torch==2.5.1}
    TORCH_INDEX_URL=${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}
elif [ "$ARCH" = aarch64 ]; then
    TORCH_SPEC=${TORCH_SPEC:-torch==2.6.0}
    TORCH_INDEX_URL=${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}
else
    TORCH_SPEC=${TORCH_SPEC:-torch==2.5.1}
    TORCH_INDEX_URL=${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu118}
fi
# versions with which the timings of the manuscript were first made
MACE_PACKAGES="ase==3.30.0 mace-torch==0.3.17 toml==0.10.2"
CHGNET_PACKAGE="chgnet==0.4.2"

ENV_DIR=$HERE/env/$KIND

"$PYTHON" -c 'import sys; sys.exit(not ((3, 10) <= sys.version_info[:2] <= (3, 12)))' \
    || die "$PYTHON must be Python 3.10-3.12 (set PYTHON=..., e.g. after loading a Python module)"
if [ -f "$ENV_DIR/arch" ] && [ "$(cat "$ENV_DIR/arch")" != "$ARCH" ]; then
    die "$ENV_DIR was prepared on $(cat "$ENV_DIR/arch") and this machine is $ARCH: run this on a $(cat "$ENV_DIR/arch") machine, or remove $ENV_DIR"
fi
mkdir -p "$ENV_DIR" || die "cannot create $ENV_DIR"
echo "$ARCH" > "$ENV_DIR/arch"

new_venv() {   # new_venv <directory> [venv options]: 0 if it has to be filled, 1 if it is already complete
    local venv=$1; shift
    if [ -f "$venv/.ready" ]; then say "$venv is already complete"; return 1; fi
    rm -rf "$venv"
    "$PYTHON" -m venv "$@" "$venv" || die "cannot create $venv ($PYTHON -m venv)"
    "$venv/bin/python" -m pip install -q --upgrade pip || die "cannot update pip in $venv"
}

if [ "$KIND" = cpu ]; then
    VENV=$ENV_DIR/venv_models
    say "environment of the paper (for the predictions of the models) -> $VENV"
    if new_venv "$VENV"; then
        "$VENV/bin/python" -m pip install -q -r "$REPO/requirements.txt" threadpoolctl || die "cannot install the environment of the paper"
        touch "$VENV/.ready"
    fi
fi

VENV=$ENV_DIR/venv_mlip
say "environment with the MLIPs -> $VENV"
venv_options=()
if [ "$USE_SITE_TORCH" = 1 ]; then venv_options=(--system-site-packages); fi
if new_venv "$VENV" ${venv_options[@]+"${venv_options[@]}"}; then
    if [ "$USE_SITE_TORCH" = 1 ]; then
        "$VENV/bin/python" -c 'import torch; print("using the torch of the site:", torch.__version__)' \
            || die "USE_SITE_TORCH=1, but $PYTHON has no torch (load the module of the cluster first)"
    else
        say "installing $TORCH_SPEC from $TORCH_INDEX_URL (a large download)"
        "$VENV/bin/python" -m pip install -q "$TORCH_SPEC" --index-url "$TORCH_INDEX_URL" \
            || die "cannot install $TORCH_SPEC from $TORCH_INDEX_URL for $ARCH (see TORCH_SPEC, TORCH_INDEX_URL, USE_SITE_TORCH in the header of this script)"
    fi
    # shellcheck disable=SC2086
    "$VENV/bin/python" -m pip install -q $MACE_PACKAGES || die "cannot install $MACE_PACKAGES"
    echo mace > "$ENV_DIR/calculators"
    if "$VENV/bin/python" -m pip install -q "$CHGNET_PACKAGE"; then
        echo "chgnet mace" > "$ENV_DIR/calculators"
    else
        say "WARNING: cannot install $CHGNET_PACKAGE on $ARCH (it is compiled from source where there is no wheel): continuing with MACE-MP-0 only"
    fi
    touch "$VENV/.ready"
fi

say "loading the MLIPs: $(cat "$ENV_DIR/calculators")"
KIND=$KIND CALCULATORS=$(cat "$ENV_DIR/calculators") "$VENV/bin/python" -W ignore - <<'PYTHON_END' || die "the MLIP environment does not work"
import os, sys
import torch
print(f"torch {torch.__version__}, CUDA build: {torch.version.cuda}, CUDA device available here: {torch.cuda.is_available()}")
if os.environ["KIND"] == "gpu" and torch.version.cuda is None:
    sys.exit("this torch is a CPU-only build: set TORCH_SPEC / TORCH_INDEX_URL or USE_SITE_TORCH=1, and remove env/gpu")
if "chgnet" in os.environ["CALCULATORS"].split():
    from chgnet.model import CHGNet
    CHGNet.load(verbose=False)
from mace.calculators import mace_mp
mace_mp(model="medium", default_dtype="float64", device="cpu")   # downloads the model at the first call
PYTHON_END
if [ "$KIND" = gpu ]; then
    say "note: whether torch can use the GPU is only known on the GPU node (see 'CUDA device available here' above)"
fi
say "prepared for $KIND on $ARCH. Next, on the $KIND node, in this directory:  bash run.sh $KIND"
