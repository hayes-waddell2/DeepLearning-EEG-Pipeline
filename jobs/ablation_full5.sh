#!/bin/bash -l
#SBATCH --job-name=eeg-abl5
#SBATCH --account=eeg-cnn-lstm
#SBATCH --partition=sporc-gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --output=/shared/rc/eeg-cnn-lstm/runs/slurm_%x_%j.out
#SBATCH --error=/shared/rc/eeg-cnn-lstm/runs/slurm_%x_%j.err
#SBATCH --time=0-06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=9
#SBATCH --mem=64g
#
# Parameter-efficiency ablation at five seeds for every point.
#
# The shape and coverage sweeps ran three seeds; the decision sweep added two
# more for four points only. That unequal budget is the problem this job
# fixes. When only the leading points are re-measured, their inflated scores
# come down while everything else keeps its optimism, so a selection rule
# anchored to the best score rewards whichever configurations were measured
# least carefully. Running the same five seeds across all twenty points makes
# every comparison a like-for-like one.
#
# What this does and does not buy. It gives an equally measured band rule and
# puts the pooled standard deviation on roughly 80 degrees of freedom instead
# of 37, so the noise floor itself becomes a firm number. It does NOT make the
# two one-sided tests usable at a 0.01 margin: at five seeds the standard
# error of a paired difference is about 0.0065, and certifying equivalence
# against that margin needs six seeds for identical means and realistically
# eight to ten for a small nonzero difference. The band rule stays
# descriptive.
#
# Generate the point set first, from the merged shape and coverage lists:
#   python - <<'EOF'
#   import json
#   merged = json.load(open('configs/ablation_merged.json'))
#   json.dump({
#       "study": "ablation-full5",
#       "objective": "recording_pauc_sens",
#       "seeds": [42, 1337, 2024, 7, 101],
#       "center": "trial_0061",
#       "note": "Every ablation point at five seeds, so the capacity "
#               "comparison and the cost-aware selection rest on an equal "
#               "measurement budget. Points carrying axis=combination move "
#               "several axes at once and stay excluded from the per-axis "
#               "curves.",
#       "configs": merged["configs"],
#   }, open('configs/ablation_full5.json', 'w'), indent=2)
#   EOF
#
# Budget. Twenty points at five seeds is 100 runs, which at the ~8.5 min per
# run the shape sweep averaged is over 14 hours -- far past the wall. So this
# runs one seed per job, 20 runs at roughly 3 hours, and the seeds are merged
# afterwards. Seeds 42, 1337 and 2024 already exist in the shape and coverage
# sweeps; only 7 and 101 need launching, plus 2024 for mid_gap, whose third
# seed is missing.
#
# Each invocation must write to its own output directory, or the second job
# overwrites the first job's runs.json.
#
# Usage:
#   sbatch --export=ALL,SEEDS=7,OUT=/shared/rc/eeg-cnn-lstm/runs/abl5-s7 \
#          jobs/ablation_full5.sh
#   sbatch --export=ALL,SEEDS=101,OUT=/shared/rc/eeg-cnn-lstm/runs/abl5-s101 \
#          jobs/ablation_full5.sh

set -euo pipefail

REPO_DIR=/shared/rc/eeg-cnn-lstm/waddell-capstone-project
SRC_DATA=/shared/rc/eeg-cnn-lstm/data/processed-datasets/tuab_f16uv/train/train

CONFIG="${CONFIG:-configs/ablation_base.yaml}"
CONFIGS_JSON="${CONFIGS_JSON:-configs/ablation_full5.json}"
OUT="${OUT:-/shared/rc/eeg-cnn-lstm/runs/ablation-full5}"
TIMEOUT_H="${TIMEOUT_H:-5.0}"
SEEDS="${SEEDS:-}"
SKIP_VERIFY="${SKIP_VERIFY:-0}"

LOCAL="/tmp/${USER}/${SLURM_JOB_ID}"
GPU_LOG_PID=""

cleanup() {
    [[ -n "${GPU_LOG_PID}" ]] && kill "${GPU_LOG_PID}" 2>/dev/null || true
    rm -rf "${LOCAL}"
}
trap cleanup EXIT

mkdir -p "${OUT}" "${LOCAL}"
cd "${REPO_DIR}"
source .venv/bin/activate

echo "========================================================================"
echo "Job:      ${SLURM_JOB_ID} on $(hostname)"
echo "Config:   ${CONFIG}"
echo "Points:   ${CONFIGS_JSON}"
echo "Seeds:    ${SEEDS:-<all in config>}"
echo "Out:      ${OUT}"
echo "Timeout:  ${TIMEOUT_H} h (SLURM wall 6 h)"
echo "Started:  $(date)"
echo "========================================================================"

# ---- Protocol guard --------------------------------------------------------
# The LR scheduler has silently come back once already, through a cleanup
# commit. It fires on validation noise and cost 0.023 pAUC when measured. The
# whole point of this job is that its runs are comparable with the existing
# three-seed runs, and a scheduler on here would break that comparison for
# every point at once.
if grep -A2 '^lr_schedule:\|^  lr_schedule:' "${CONFIG}" | grep -q 'enabled: true'; then
    echo "ABORT: ${CONFIG} has lr_schedule enabled." >&2
    exit 1
fi
echo "Protocol guard: LR scheduler off. OK."

# ---- Seed guard ------------------------------------------------------------
# Running without SEEDS would attempt all five seeds for all twenty points in
# one job, which does not fit the wall and would be killed partway through,
# leaving a partial runs.json that looks complete.
if [[ -z "${SEEDS}" ]]; then
    echo "ABORT: SEEDS is empty. This job runs one seed at a time; all five" >&2
    echo "       seeds for twenty points does not fit the 6 h wall. Pass" >&2
    echo "       --export=ALL,SEEDS=7,OUT=... and launch once per seed." >&2
    exit 1
fi
echo "Seed guard: running seed(s) ${SEEDS}. OK."

# ---- Stage data node-local -------------------------------------------------
echo "Staging training data to ${LOCAL}/train ..."
mkdir -p "${LOCAL}/train"
cp -r "${SRC_DATA}/." "${LOCAL}/train/"
echo "Staged $(find "${LOCAL}/train" -name '*.npy' | wc -l) files."

# ---- Pre-flight ------------------------------------------------------------
# Every override tree is built and checked before a GPU-minute is spent. Here
# it would catch a conv_channels/pool_sizes length mismatch in the depth arm,
# which is the one thing hand-written overrides get wrong.
if [[ "${SKIP_VERIFY}" != "1" ]]; then
    echo ""
    echo "---- Pre-flight: building every override tree ----"
    python -m scripts.seed_validate \
        --config "${CONFIG}" \
        --configs-json "${CONFIGS_JSON}" \
        --out-dir "${OUT}" \
        --train-data-dir "${LOCAL}/train" \
        --dry-run || {
        echo "PRE-FLIGHT FAILED - not starting the sweep." >&2
        exit 1
    }
    echo "---- Pre-flight passed ----"
fi

# ---- GPU utilization log ---------------------------------------------------
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used \
    --format=csv -l 60 > "${OUT}/gpu_util.csv" &
GPU_LOG_PID=$!

# ---- Run -------------------------------------------------------------------
echo ""
python -m scripts.seed_validate \
    --config "${CONFIG}" \
    --configs-json "${CONFIGS_JSON}" \
    --out-dir "${OUT}" \
    --train-data-dir "${LOCAL}/train" \
    --timeout-hours "${TIMEOUT_H}" \
    --seeds "${SEEDS}"

echo ""
echo "========================================================================"
echo "Finished: $(date)"
echo "Raw:      ${OUT}/runs.json"
echo ""
echo "Once every seed job has finished, merge and re-analyse:"
echo "  R=/shared/rc/eeg-cnn-lstm/runs"
echo "  python -m scripts.cost_aware_select \\"
echo "      --runs \$R/ablation-shape/runs.json \\"
echo "             \$R/ablation-small/runs_merged.json \\"
echo "             \$R/ablation-decision/merged5.json \\"
echo "             \$R/abl5-s7/runs.json \$R/abl5-s101/runs.json \\"
echo "      --latency \$R/ablation-shape/latency_100_node.json \\"
echo "      --center center --margin 0.01 --rule band \\"
echo "      --out-dir \$R/cost_aware_full5"
echo "========================================================================"
