#!/usr/bin/env bash
# The timings, on a dedicated node. Run it in this directory (<repository>/timings), after
# prepare.sh; it needs no network.
#
#   bash run.sh cpu    # time per prediction of the four best models (one thread), and relaxations of example
#                      # defects in the 576-atom 4H-SiC supercell with CHGNet and MACE-MP-0
#   bash run.sh gpu    # the same relaxations on the GPU
#
# Result: timings_<cpu|gpu>.json in this directory.
#
# Settings (environment variables):
#   THREADS      CPU threads of the relaxations                               [1]
#   RELAX_ARGS   more arguments to "mlip_timing.py relax", e.g. "--max_steps 1" for a quick test
#
# Rough run times on an idle node: cpu 2-6 h (MACE-MP-0 on one thread dominates), gpu a few minutes.

set -u -o pipefail

KIND=${1:-}
case "$KIND" in cpu) DEVICE=cpu ;; gpu) DEVICE=cuda ;; *) echo "usage: $0 cpu|gpu" >&2; exit 2 ;; esac

die() { echo "ERROR: $*" >&2; exit 1; }
HERE=${SLURM_SUBMIT_DIR:-$PWD}
ENV_DIR=$HERE/env/$KIND
RESULTS=$ENV_DIR/results
THREADS=${THREADS:-1}

[ -f "$ENV_DIR/venv_mlip/.ready" ] || die "$ENV_DIR is not prepared: run 'bash prepare.sh $KIND' in the directory timings first"
[ "$(cat "$ENV_DIR/arch")" = "$(uname -m)" ] || die "$ENV_DIR was prepared on $(cat "$ENV_DIR/arch"), this node is $(uname -m)"
cd "$HERE/../python/machine_learning" || die "run this in the directory timings of the code repository"
mkdir -p "$RESULTS" && rm -f "$RESULTS"/*.toml   # nothing of an earlier run may end up in the output

export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
status=0

if [ "$KIND" = cpu ]; then
    "$ENV_DIR/venv_models/bin/python" -u mlip_timing.py --out_dir "$RESULTS" models --repeats 10 || status=1
fi
for calculator in $(cat "$ENV_DIR/calculators"); do
    # shellcheck disable=SC2086
    "$ENV_DIR/venv_mlip/bin/python" -u -W ignore mlip_timing.py --out_dir "$RESULTS" relax \
        --calculator "$calculator" --device "$DEVICE" --threads "$THREADS" ${RELAX_ARGS:-} || status=1
done

"$ENV_DIR/venv_mlip/bin/python" mlip_timing.py --out_dir "$RESULTS" collect --kind "$KIND" \
    --output "$HERE/timings_$KIND.json" || status=1
[ $status = 0 ] || die "a step failed; what was finished is in $HERE/timings_$KIND.json"
