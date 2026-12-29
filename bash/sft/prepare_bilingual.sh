#!/usr/bin/env bash
# Run on h100 after persona generation finishes.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=/mnt/data/users/truongnp5
output=${OUTPUT:-$root/sft_bilingual_v1}
# Respect an explicit CLI path as well as OUTPUT.
argv=("$@")
for i in "${!argv[@]}"; do
    case "${argv[i]}" in
        --output) output=${argv[i+1]:?Missing output directory} ;;
        --output=*) output=${argv[i]#*=} ;;
    esac
done
workers=${WORKERS:-12}
log=${LOG_FILE:-$PWD/.cache/sft-prepare/$(date +%Y%m%d-%H%M%S)-$$.log}
mkdir -p "$(dirname "$log")"
echo "[prepare] log=$log"
exec > >(tee -a "$log") 2>&1
trap 'rc=$?; echo "[prepare] exit=$rc elapsed=${SECONDS}s log=$log"' EXIT
echo "[prepare] $(date -Is) host=$(hostname) output=$output"
if [[ -e $output ]]; then
    echo "[prepare] Output already exists. Check mix.json and pretokenize_metadata.json or choose a fresh OUTPUT."
    exit 1
fi
launch=()
if [[ -n ${SLURM_JOB_ID:-} && ( -n ${SLURMD_NODENAME:-} || -n ${SLURM_STEP_ID:-} || $(hostname -s) == worker-* ) ]]; then
    # An interactive srun shell can already occupy all step resources.
    workers=${WORKERS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}
    if [[ -z ${WORKERS:-} && $workers -gt 12 ]]; then workers=12; fi
    echo "[prepare] Using current Slurm allocation $SLURM_JOB_ID ($workers workers)."
else
    echo "[prepare] Requesting $workers CPUs and 64 GiB from Slurm. Waiting for sft-prepare to start."
    echo "[prepare] Check queue with: squeue -u $USER -n sft-prepare"
    launch=(srun -n 1 --job-name=sft-prepare --unbuffered -c "$workers" --mem=64G -t 04:00:00)
fi
"${launch[@]}" "$root/uv_env/general/bin/python" -u scripts/prepare_sft.py \
    --workers "$workers" --output "$output" "$@"
